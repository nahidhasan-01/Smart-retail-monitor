// Private asynchronous upload/inference API. Video bytes are always streamed.
export const MAX_BYTES = 1_000_000_000;
const MAX_SINGLE_BYTES = 100_000_000;
const PART_BYTES = 8 * 1024 * 1024;
export const MAX_SECONDS = 300;
const RETENTION = 7 * 86400;
const FILES = new Set(['source.mp4', 'annotated.mp4', 'detections.json', 'summary.json']);
const EVENT_CLIP = /^event-\d{4}\.mp4$/;
const VERDICTS = new Set(['observed_bag_placement','observed_pocket_placement','basket_placement','shelf_return','empty_hand','occlusion','uncertain']);
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const now = () => Math.floor(Date.now() / 1000);
const json = (data, status = 200) => Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
class ApiError extends Error { constructor(status, message) { super(message); this.status = status; } }
const fail = (status, message) => { throw new ApiError(status, message); };

function workerAuth(request, env) {
  const expected = env.INFERENCE_WORKER_KEY || '';
  const actual = request.headers.get('X-Sigmoix-Worker-Key') || '';
  if (expected.length < 32 || expected.length !== actual.length) return false;
  let difference = 0;
  for (let i = 0; i < expected.length; i++) difference |= expected.charCodeAt(i) ^ actual.charCodeAt(i);
  return difference === 0;
}
function identity(request, env) {
  const id = request.headers.get('oai-authenticated-user-id');
  if (id) return id;
  if (workerAuth(request, env)) return 'service-verification';
  const host = new URL(request.url).hostname;
  if (env.LOCAL_ANALYSIS_PREVIEW === '1' && ['localhost', '127.0.0.1', '[::1]'].includes(host)) return 'local-preview';
  fail(401, 'Sign in to use video analysis.');
}
function mutation(request, env) {
  if (workerAuth(request, env)) return;
  const allowedOrigin = env.SITE_PUBLIC_ORIGIN || new URL(request.url).origin;
  if (request.headers.get('Origin') !== allowedOrigin) fail(403, 'This action must be made from this website.');
}
async function body(request, maximum = 65536) {
  const reader = request.body?.getReader();
  if (!reader) fail(400, 'A JSON body is required.');
  let length = 0; const chunks = [];
  while (true) {
    const { done, value } = await reader.read(); if (done) break;
    length += value.length; if (length > maximum) { await reader.cancel(); fail(413, 'Request is too large.'); }
    chunks.push(value);
  }
  const bytes = new Uint8Array(length); let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  try { return JSON.parse(new TextDecoder().decode(bytes)); } catch { fail(400, 'Invalid JSON.'); }
}
function limitedStream(request, maximum, expected = null) {
  if (!request.body) fail(400, 'A file is required.');
  const declared = Number(request.headers.get('Content-Length'));
  if (declared && declared > maximum) fail(413, 'The file exceeds the upload limit.');
  if (expected && declared && declared !== expected) fail(400, 'The upload is incomplete. Please try again.');
  const length = expected || declared;
  // R2 requires a stream with a runtime-known byte length. The fixed stream
  // also rejects truncation/overflow without buffering the upload in memory.
  if (typeof FixedLengthStream !== 'undefined') {
    if (!Number.isSafeInteger(length) || length <= 0) fail(411, 'The file length is required.');
    const fixed = new FixedLengthStream(length);
    request.body.pipeTo(fixed.writable).catch(() => {});
    return fixed.readable;
  }
  let bytes = 0;
  return request.body.pipeThrough(new TransformStream({ transform(chunk, controller) {
    bytes += chunk.byteLength;
    if (bytes > maximum) fail(413, 'The file exceeds the upload limit.');
    controller.enqueue(chunk);
  } }));
}
async function job(env, id) {
  if (!UUID.test(id)) fail(404, 'Analysis not found.');
  const row = await env.DB.prepare('SELECT * FROM analysis_jobs WHERE id = ?').bind(id).first();
  if (!row) fail(404, 'Analysis not found.');
  if (row.expires_at < now()) fail(410, 'This analysis has expired. Select the video and analyze it again.');
  return row;
}
function owned(row, owner) { if (row.owner_id !== owner) fail(404, 'Analysis not found.'); }
function leased(row, request) {
  if (!row.lease_token || row.lease_token !== request.headers.get('X-Job-Lease') || row.lease_until < now()) fail(409, 'Processing lease is no longer active.');
  if (!['processing', 'encoding', 'cancel_requested'].includes(row.status)) fail(409, 'This job is no longer processing.');
}
function publicJob(row) {
  const result = row.result_json ? JSON.parse(row.result_json) : null;
  const files = [...FILES];
  if (result?.event_schema_version === 1) files.push('events.json',...(result.event_files || []).map(file=>file.name));
  return { id: row.id, file_name: row.file_name, file_size: row.file_size, status: row.status,
    stage: row.stage, progress: row.progress, frames_done: row.frames_done, frames_total: row.frames_total,
    created_at: row.created_at, expires_at: row.expires_at, error: row.error_message, result,
    files: row.status === 'completed' ? Object.fromEntries(files.map(name => [name, `/api/analysis/jobs/${row.id}/files/${name}`])) : null };
}

function resultFiles(summary) {
  const files=[...FILES];
  if (summary.event_schema_version===1) {
    if(!/^[a-f0-9]{64}$/.test(summary.events_sha256||'') || !Array.isArray(summary.event_files) || summary.event_files.length>20)fail(400,'Invalid event result manifest.');
    files.push('events.json');
    for(const file of summary.event_files){if(!EVENT_CLIP.test(file.name||'')||!/^[a-f0-9]{64}$/.test(file.sha256||''))fail(400,'Invalid event clip manifest.');files.push(file.name);}
  }
  if(new Set(files).size!==files.length)fail(400,'Duplicate result filename.');
  return files;
}

async function savedEvents(env,row) {
  const summary=JSON.parse(row.result_json||'{}');
  if(summary.event_schema_version!==1)fail(409,'Run analysis again to generate event review data.');
  const object=await env.BUCKET.get(row.result_prefix+'events.json');
  if(!object||object.size>2000000)fail(409,'Event review data could not be loaded.');
  const data=JSON.parse(await new Response(object.body).text());
  if(data.source_sha256!==summary.source_sha256||data.model_signature!==summary.model_signature||!Array.isArray(data.events))fail(409,'Event data does not match this recording.');
  return data;
}
export function parseRange(value, size) {
  if (!value) return null;
  const match = /^bytes=(\d*)-(\d*)$/.exec(value);
  if (!match || (!match[1] && !match[2])) return false;
  let start, end;
  if (!match[1]) { const suffix = Number(match[2]); if (!suffix) return false; start = Math.max(0, size - suffix); end = size - 1; }
  else { start = Number(match[1]); end = match[2] ? Math.min(Number(match[2]), size - 1) : size - 1; }
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start >= size || end < start) return false;
  return { offset: start, length: end - start + 1 };
}
async function serveFile(request, env, key, filename) {
  const meta = await env.BUCKET.head(key); if (!meta) fail(404, 'Result file not found.');
  const range = parseRange(request.headers.get('Range'), meta.size);
  if (range === false) return new Response(null, { status: 416, headers: { 'Content-Range': `bytes */${meta.size}` } });
  const object = request.method === 'HEAD' ? meta : await env.BUCKET.get(key, range ? { range } : undefined);
  const headers = new Headers({ 'Cache-Control': 'private, no-store', 'Accept-Ranges': 'bytes', 'X-Content-Type-Options': 'nosniff' });
  object.writeHttpMetadata(headers); headers.set('ETag', object.httpEtag);
  headers.set('Content-Length', String(range ? range.length : meta.size));
  if (range) headers.set('Content-Range', `bytes ${range.offset}-${range.offset + range.length - 1}/${meta.size}`);
  if (new URL(request.url).searchParams.get('download') === '1') headers.set('Content-Disposition', `attachment; filename="${filename}"`);
  return new Response(request.method === 'HEAD' ? null : object.body, { status: range ? 206 : 200, headers });
}

async function browserApi(request, env, parts) {
  const owner = identity(request, env);
  if (!['GET', 'HEAD'].includes(request.method)) mutation(request, env);
  if (parts[0] === 'health' && request.method === 'GET') {
    const online = await env.DB.prepare('SELECT COUNT(*) AS count FROM analysis_workers WHERE last_seen > ?').bind(now() - 30).first();
    return json({ online: online.count > 0, max_bytes: MAX_BYTES, max_seconds: MAX_SECONDS, retention_days: 7, experimental: true });
  }
  if (parts[0] !== 'jobs') fail(404, 'Not found.');
  if (parts.length === 1 && request.method === 'GET') {
    const rows = await env.DB.prepare('SELECT * FROM analysis_jobs WHERE owner_id = ? AND expires_at >= ? ORDER BY created_at DESC LIMIT 15').bind(owner, now()).all();
    return json({ jobs: rows.results.map(publicJob) });
  }
  if (parts.length === 1 && request.method === 'POST') {
    const input = await body(request, 8192);
    if (!Number.isSafeInteger(input.size) || input.size <= 0 || input.size > MAX_BYTES) fail(413, 'Choose a video up to 1 GB.');
    const fileName = String(input.name || 'recording.mp4').replace(/[\x00-\x1f/\\]/g, '_').slice(0, 180);
    const count = await env.DB.prepare("SELECT COUNT(*) AS count FROM analysis_jobs WHERE owner_id = ? AND expires_at > ? AND status IN ('uploading','queued','processing','encoding','cancel_requested')").bind(owner, now()).first();
    if (count.count >= 3) fail(429, 'Finish or cancel an existing analysis before starting another.');
    const id = crypto.randomUUID(), time = now();
    await env.DB.prepare('INSERT INTO analysis_jobs (id,owner_id,file_name,file_size,content_type,created_at,updated_at,expires_at) VALUES (?,?,?,?,?,?,?,?)').bind(id, owner, fileName, input.size, String(input.type || 'application/octet-stream').slice(0,100), time, time, time + RETENTION).run();
    if (input.size > MAX_SINGLE_BYTES) {
      try {
        const upload = await env.BUCKET.createMultipartUpload(`sources/${id}`, { httpMetadata: { contentType: String(input.type || 'application/octet-stream').slice(0,100) } });
        await env.DB.prepare('UPDATE analysis_jobs SET upload_id=? WHERE id=?').bind(upload.uploadId,id).run();
      } catch (error) { await env.DB.prepare('DELETE FROM analysis_jobs WHERE id=?').bind(id).run(); throw error; }
      return json({ id, multipart: true, part_size: PART_BYTES, part_count: Math.ceil(input.size / PART_BYTES) }, 201);
    }
    return json({ id, multipart: false, upload_url: `/api/analysis/jobs/${id}/input` }, 201);
  }
  const row = await job(env, parts[1]); owned(row, owner);
  if (parts.length === 2 && request.method === 'GET') return json(publicJob(row));
  if(parts[2]==='reviews'&&parts.length===3){
    if(row.status!=='completed')fail(409,'Finish analysis before reviewing an event.');
    if(request.method==='GET'){
      const reviews=await env.DB.prepare('SELECT id,event_id,start_seconds,end_seconds,verdict,reviewer_name,notes,created_at,updated_at FROM analysis_event_reviews WHERE job_id=? AND owner_id=? ORDER BY start_seconds,id').bind(row.id,owner).all();
      return json({reviews:reviews.results,source_sha256:JSON.parse(row.result_json).source_sha256,annotation_origin:'human_entered',independently_verified:false});
    }
    if(request.method==='POST'){
      const input=await body(request,8192),summary=JSON.parse(row.result_json);
      const start=input.start_seconds,end=input.end_seconds,duration=summary.video.duration_seconds||summary.video.frames/(summary.video.fps||24);
      if(typeof start!=='number'||typeof end!=='number'||![start,end].every(Number.isFinite)||start<0||end<=start||end>duration+.01)fail(400,'Choose a valid start and end within this recording.');
      if(!VERDICTS.has(input.verdict))fail(400,'Choose an event review label.');
      const name=String(input.reviewer_name||'').trim();if(name.length<2||name.length>80)fail(400,'Enter the reviewer name (2–80 characters).');
      const notes=String(input.notes||'').trim();if(notes.length>1000)fail(400,'Keep review notes within 1000 characters.');
      const eventId=input.event_id??null;
      if(eventId!==null){const events=await savedEvents(env,row);if(!events.events.some(event=>event.id===eventId))fail(400,'This event does not belong to this recording.');}
      const id=input.id||crypto.randomUUID();if(!UUID.test(id))fail(400,'Invalid review ID.');
      const existing=await env.DB.prepare('SELECT job_id,owner_id FROM analysis_event_reviews WHERE id=?').bind(id).first();
      if(existing&&(existing.job_id!==row.id||existing.owner_id!==owner))fail(404,'Review not found.');
      if(!existing){const count=await env.DB.prepare('SELECT COUNT(*) AS count FROM analysis_event_reviews WHERE job_id=? AND owner_id=?').bind(row.id,owner).first();if(count.count>=200)fail(429,'This recording already has 200 review annotations.');}
      await env.DB.prepare('INSERT INTO analysis_event_reviews (id,job_id,owner_id,event_id,start_seconds,end_seconds,verdict,reviewer_name,notes,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET event_id=excluded.event_id,start_seconds=excluded.start_seconds,end_seconds=excluded.end_seconds,verdict=excluded.verdict,reviewer_name=excluded.reviewer_name,notes=excluded.notes,updated_at=excluded.updated_at WHERE job_id=excluded.job_id AND owner_id=excluded.owner_id').bind(id,row.id,owner,eventId,start,end,input.verdict,name,notes,now(),now()).run();
      return json({id,saved:true,annotation_origin:'human_entered',independently_verified:false},201);
    }
  }
  if (parts[2] === 'input' && parts.length === 3 && request.method === 'PUT') {
    if (row.status !== 'uploading' || row.upload_id) fail(409, 'This upload requires its active chunked upload path.');
    const object = await env.BUCKET.put(`sources/${row.id}`, limitedStream(request, row.file_size, row.file_size), { httpMetadata: { contentType: row.content_type } });
    if (object.size !== row.file_size) { await env.BUCKET.delete(`sources/${row.id}`); fail(400, 'The upload is incomplete. Please try again.'); }
    return json({ uploaded: true, size: object.size });
  }
  if (parts[2] === 'parts' && parts.length === 4 && request.method === 'PUT') {
    if (row.status !== 'uploading' || !row.upload_id) fail(409, 'This chunked upload is no longer active.');
    const number = Number(parts[3]), count = Math.ceil(row.file_size / PART_BYTES);
    if (!Number.isInteger(number) || number < 1 || number > count) fail(400, 'Invalid upload part.');
    const bytes = Math.min(PART_BYTES, row.file_size - (number - 1) * PART_BYTES);
    const upload = env.BUCKET.resumeMultipartUpload(`sources/${row.id}`,row.upload_id);
    const part = await upload.uploadPart(number,limitedStream(request,bytes,bytes));
    await env.DB.prepare('INSERT INTO analysis_upload_parts (job_id,part_number,etag,bytes) VALUES (?,?,?,?) ON CONFLICT(job_id,part_number) DO UPDATE SET etag=excluded.etag,bytes=excluded.bytes').bind(row.id,number,part.etag,bytes).run();
    return json({ part_number: number, received: bytes });
  }
  if (parts[2] === 'submit' && parts.length === 3 && request.method === 'POST') {
    if (row.status === 'queued') return json(publicJob(row));
    if (row.status !== 'uploading') fail(409, 'This job cannot be submitted.');
    if (row.upload_id) {
      const parts = await env.DB.prepare('SELECT part_number,etag,bytes FROM analysis_upload_parts WHERE job_id=? ORDER BY part_number').bind(row.id).all();
      if (parts.results.length !== Math.ceil(row.file_size / PART_BYTES) || parts.results.some((part,index) => part.part_number !== index + 1 || part.bytes !== Math.min(PART_BYTES,row.file_size-index*PART_BYTES))) fail(400, 'Upload all parts before starting analysis.');
      await env.BUCKET.resumeMultipartUpload(`sources/${row.id}`,row.upload_id).complete(parts.results.map(part => ({partNumber:part.part_number,etag:part.etag})));
      await env.DB.prepare('UPDATE analysis_jobs SET upload_id=NULL WHERE id=?').bind(row.id).run();
    }
    const object = await env.BUCKET.head(`sources/${row.id}`);
    if (!object || object.size !== row.file_size) fail(400, 'Upload the complete video first.');
    await env.DB.prepare("UPDATE analysis_jobs SET status='queued',stage='queued',updated_at=? WHERE id=? AND status='uploading'").bind(now(), row.id).run();
    return json(publicJob(await job(env, row.id)));
  }
  if (parts[2] === 'cancel' && parts.length === 3 && request.method === 'POST') {
    if (row.status === 'uploading' && row.upload_id) {
      try { await env.BUCKET.resumeMultipartUpload(`sources/${row.id}`,row.upload_id).abort(); } catch {}
    }
    if (['uploading','queued'].includes(row.status)) await env.DB.prepare("UPDATE analysis_jobs SET status='cancelled',stage='cancelled',updated_at=? WHERE id=? AND status IN ('uploading','queued')").bind(now(), row.id).run();
    if (['processing','encoding'].includes(row.status)) await env.DB.prepare("UPDATE analysis_jobs SET status='cancel_requested',updated_at=? WHERE id=? AND status IN ('processing','encoding')").bind(now(), row.id).run();
    return json(publicJob(await job(env, row.id)));
  }
  if (parts[2] === 'files' && parts.length === 4 && ['GET','HEAD'].includes(request.method)) {
    if (row.status !== 'completed' || !Object.hasOwn(publicJob(row).files,parts[3])) fail(404, 'Result is not ready.');
    const base = row.file_name.replace(/\.[^.]*$/, '').replace(/[^a-zA-Z0-9_-]/g, '_').slice(0,70) || 'recording';
    return serveFile(request, env, row.result_prefix + parts[3], `${base}-${parts[3]}`);
  }
  fail(404, 'Not found.');
}

async function processorApi(request, env, parts) {
  if (!workerAuth(request, env)) fail(403, 'Processor authentication required.');
  if (parts[0] === 'heartbeat' && request.method === 'POST') {
    const input = await body(request, 4096);
    if (!UUID.test(input.worker_id || '') || !/^[a-f0-9]{64}$/.test(input.model_signature || '')) fail(400, 'Invalid processor identity.');
    await env.DB.prepare('INSERT INTO analysis_workers (id,last_seen,model_signature) VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET last_seen=excluded.last_seen,model_signature=excluded.model_signature').bind(input.worker_id, now(), input.model_signature).run();
    return json({ online: true });
  }
  if (parts[0] === 'claim' && request.method === 'POST') {
    const input = await body(request, 4096); if (!UUID.test(input.worker_id || '')) fail(400, 'Invalid processor.');
    const time = now(), lease = crypto.randomUUID();
    await env.DB.prepare("UPDATE analysis_jobs SET status='cancelled',stage='cancelled',lease_token=NULL,lease_until=NULL,updated_at=? WHERE status='cancel_requested' AND lease_until<?").bind(time,time).run();
    const row = await env.DB.prepare("UPDATE analysis_jobs SET status='processing',stage='normalizing',progress=0,frames_done=0,frames_total=0,worker_id=?,lease_token=?,lease_until=?,updated_at=?,error_message=NULL WHERE id=(SELECT id FROM analysis_jobs WHERE expires_at>? AND (status='queued' OR (status IN ('processing','encoding') AND lease_until<?)) ORDER BY created_at ASC LIMIT 1) RETURNING *").bind(input.worker_id, lease, time + 90, time, time, time).first();
    return json({ job: row ? { id: row.id, file_name: row.file_name, file_size: row.file_size, lease_token: lease, max_seconds: MAX_SECONDS } : null });
  }
  if (parts[0] === 'cleanup' && request.method === 'POST') {
    const rows = await env.DB.prepare('SELECT id,upload_id FROM analysis_jobs WHERE expires_at < ? LIMIT 5').bind(now()).all();
    for (const row of rows.results) {
      if (row.upload_id) { try { await env.BUCKET.resumeMultipartUpload(`sources/${row.id}`,row.upload_id).abort(); } catch {} }
      const listed = await env.BUCKET.list({ prefix: `results/${row.id}/` });
      await env.BUCKET.delete([`sources/${row.id}`, ...listed.objects.map(object => object.key)]);
      if (listed.truncated) continue;
      await env.DB.prepare('DELETE FROM analysis_jobs WHERE id=? AND expires_at<?').bind(row.id, now()).run();
      await env.DB.prepare('DELETE FROM analysis_upload_parts WHERE job_id=?').bind(row.id).run();
      await env.DB.prepare('DELETE FROM analysis_event_reviews WHERE job_id=?').bind(row.id).run();
    }
    return json({ removed: rows.results.length });
  }
  if (parts[0] !== 'jobs' || parts.length < 3) fail(404, 'Not found.');
  const row = await job(env, parts[1]); leased(row, request);
  const action = parts[2];
  if (action === 'input' && request.method === 'GET') return serveFile(request, env, `sources/${row.id}`, 'input-video');
  if (action === 'progress' && request.method === 'POST') {
    const input = await body(request, 4096);
    if (row.status === 'cancel_requested') return json({ cancelled: true });
    const stages = ['normalizing','detecting','encoding','events','uploading_results'];
    if (!stages.includes(input.stage)) fail(400, 'Invalid processing stage.');
    const progress = Number(input.progress), done = Number(input.frames_done || 0), total = Number(input.frames_total || 0);
    if (![progress,done,total].every(Number.isFinite) || progress < 0 || progress > 99 || done < 0 || total < done) fail(400, 'Invalid progress.');
    const updated = await env.DB.prepare("UPDATE analysis_jobs SET status=?,stage=?,progress=?,frames_done=?,frames_total=?,lease_until=?,updated_at=? WHERE id=? AND lease_token=? AND lease_until>=? AND status IN ('processing','encoding') RETURNING id").bind(['encoding','uploading_results'].includes(input.stage) ? 'encoding' : 'processing', input.stage, progress, done, total, now()+90, now(), row.id, row.lease_token, now()).first();
    if (!updated) {
      const current = await job(env,row.id); leased(current,request);
      if (current.status === 'cancel_requested') return json({ cancelled: true });
      fail(409,'Processing lease is no longer active.');
    }
    return json({ cancelled: false });
  }
  if (action === 'files' && parts.length === 4 && request.method === 'PUT') {
    if (row.status === 'cancel_requested') fail(409, 'Analysis was cancelled.');
    if (!FILES.has(parts[3]) && parts[3]!=='events.json' && !EVENT_CLIP.test(parts[3])) fail(400, 'Invalid result filename.');
    const name = parts[3];
    await env.BUCKET.put(`results/${row.id}/${row.lease_token}/${name}`, limitedStream(request, MAX_SINGLE_BYTES), { httpMetadata: { contentType: name.endsWith('.mp4') ? 'video/mp4' : 'application/json' } });
    return json({ stored: true });
  }
  if (action === 'complete' && request.method === 'POST') {
    if (row.status === 'cancel_requested') fail(409, 'Analysis was cancelled.');
    const summary = await body(request);
    if (!Number.isInteger(summary.video?.frames) || summary.video.frames <= 0 || !/^[a-f0-9]{64}$/.test(summary.source_sha256 || '')) fail(400, 'Invalid result summary.');
    const prefix = `results/${row.id}/${row.lease_token}/`;
    for (const name of resultFiles(summary)) if (!await env.BUCKET.head(prefix + name)) fail(400, 'One or more result files are missing.');
    const completed = await env.DB.prepare("UPDATE analysis_jobs SET status='completed',stage='completed',progress=100,result_prefix=?,result_json=?,frames_done=?,frames_total=?,lease_token=NULL,lease_until=NULL,updated_at=? WHERE id=? AND lease_token=? AND lease_until>=? AND status IN ('processing','encoding') RETURNING id").bind(prefix, JSON.stringify(summary), summary.video.frames, summary.video.frames, now(), row.id, row.lease_token, now()).first();
    if (!completed) fail(409,'Analysis was cancelled or its processing lease expired.');
    return json({ completed: true });
  }
  if (action === 'fail' && request.method === 'POST') {
    const input = await body(request, 4096), cancelled = row.status === 'cancel_requested' || input.code === 'cancelled';
    const message = String(input.message || 'Video analysis failed. Please try another recording.').slice(0,400);
    await env.DB.prepare('UPDATE analysis_jobs SET status=?,stage=?,error_message=?,lease_token=NULL,lease_until=NULL,updated_at=? WHERE id=? AND lease_token=?').bind(cancelled?'cancelled':'failed', cancelled?'cancelled':'failed', cancelled?null:message, now(), row.id, row.lease_token).run();
    return json({ saved: true });
  }
  if (action === 'release' && request.method === 'POST') {
    const status = row.status === 'cancel_requested' ? 'cancelled' : 'queued';
    await env.DB.prepare('UPDATE analysis_jobs SET status=?,stage=?,progress=0,lease_token=NULL,lease_until=NULL,updated_at=? WHERE id=? AND lease_token=?').bind(status,status,now(),row.id,row.lease_token).run();
    return json({ released: true });
  }
  fail(404, 'Not found.');
}

export async function handleAnalysisApi(request, env) {
  try {
    if (!env.DB || !env.BUCKET) fail(503, 'Analysis storage is not configured yet.');
    const path = new URL(request.url).pathname.split('/').filter(Boolean);
    if (path[1] === 'analysis') return await browserApi(request, env, path.slice(2));
    if (path[1] === 'processor') return await processorApi(request, env, path.slice(2));
    fail(404, 'Not found.');
  } catch (error) {
    if (!(error instanceof ApiError)) console.error('Analysis API error', error?.message || 'Unknown error');
    return json({ error: error instanceof ApiError ? error.message : 'The analysis service could not complete this request. Please try again.' }, error.status || 500);
  }
}
