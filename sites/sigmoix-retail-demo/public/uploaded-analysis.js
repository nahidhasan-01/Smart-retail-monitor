(() => {
  'use strict';
  const video=document.querySelector('#review-video');
  const runButton=document.querySelector('#run-analysis');
  const cancelButton=document.querySelector('#cancel-analysis');
  const availability=document.querySelector('#processor-availability');
  const panel=document.querySelector('#analysis-progress-panel');
  const stage=document.querySelector('#analysis-stage');
  const progress=document.querySelector('#analysis-progress');
  const progressText=document.querySelector('#analysis-progress-text');
  const message=document.querySelector('#analysis-job-message');
  const results=document.querySelector('#analysis-results');
  const recentList=document.querySelector('#recent-analyses-list');
  const recentMessage=document.querySelector('#recent-analyses-message');
  const activeStatuses=new Set(['uploading','queued','processing','encoding','cancel_requested']);
  const names={uploading:'Uploading video',queued:'Waiting for the processor',normalizing:'Preparing video',detecting:'Detecting objects',encoding:'Encoding annotated video',events:'Preparing interaction review',uploading_results:'Saving results',completed:'Analysis complete',cancel_requested:'Cancelling analysis',cancelled:'Analysis cancelled',failed:'Analysis failed'};
  let file=null,duration=null,generation=0,currentJob=null,xhr=null,busy=false,online=false;
  let maxBytes=1000000000,maxSeconds=300;

  async function api(path,options={}) {
    const response=await fetch(path,{credentials:'same-origin',signal:AbortSignal.timeout(20000),...options,headers:{...(options.body?{'Content-Type':'application/json'}:{}),...options.headers}});
    let data;try{data=await response.json();}catch{throw Error('The analysis service is unavailable. Reload the page and try again.');}
    if(!response.ok)throw Error(data.error||'The request could not be completed. Please try again.');
    return data;
  }
  const post=(path,value={})=>api(path,{method:'POST',body:JSON.stringify(value)});
  const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  function updateAvailability() {
    const tooLarge=file&&file.size>maxBytes,tooLong=duration&&duration>maxSeconds+.05;
    runButton.disabled=busy||!file||!online||tooLarge||tooLong;
    if(tooLarge)availability.textContent='Analysis supports files up to 1 GB. Local preview is still available.';
    else if(tooLong)availability.textContent='Analysis supports recordings up to five minutes. Local preview is still available.';
    else if(!online)availability.textContent='The analysis processor is offline. You can preview videos and open saved results.';
    else availability.textContent=file?'Processor online · ready to analyze your recording':'Processor online · select a recording to analyze';
    availability.classList.toggle('processor-online',online);
  }
  function display(state,percent,text) {
    panel.hidden=false;stage.textContent=names[state]||state;
    const number=Math.min(100,Math.max(0,Number(percent)||0));progress.value=number;progressText.textContent=`${Math.round(number)}%`;
    message.textContent=text||'';
  }
  function invalidate(cancelPrevious=true) {
    const old=currentJob;generation+=1;
    if(xhr){xhr.abort();xhr=null;}
    currentJob=null;busy=false;cancelButton.hidden=true;
    if(cancelPrevious&&old&&activeStatuses.has(old.status))post(`/api/analysis/jobs/${old.id}/cancel`).then(refreshRecent).catch(()=>{});
    return generation;
  }
  async function health() {
    try{const data=await api('/api/analysis/health');online=data.online;maxBytes=data.max_bytes;maxSeconds=data.max_seconds;}
    catch{online=false;}
    updateAvailability();
  }
  function sendFile(url,selected,token,offset=0,totalSize=selected.size) {
    return new Promise((resolve,reject)=>{
      const request=new XMLHttpRequest();xhr=request;request.open('PUT',url);request.timeout=180000;
      request.setRequestHeader('Content-Type',selected.type||'application/octet-stream');
      request.upload.onprogress=event=>{if(token===generation&&event.lengthComputable)display('uploading',(offset+event.loaded)/totalSize*100,`${((offset+event.loaded)/1000000).toFixed(1)} / ${(totalSize/1000000).toFixed(1)} MB uploaded`);};
      request.onload=()=>{if(xhr===request)xhr=null;if(request.status>=200&&request.status<300)resolve();else{let error;try{error=JSON.parse(request.responseText).error;}catch{}reject(Error(error||'The upload failed. Please retry.'));}};
      request.onerror=()=>{if(xhr===request)xhr=null;reject(Error('The upload connection failed. Please retry.'));};
      request.ontimeout=()=>{if(xhr===request)xhr=null;reject(Error('The upload timed out. Please retry with a shorter recording.'));};
      request.onabort=()=>reject(Error('Upload cancelled.'));
      request.send(selected);
    });
  }
  async function loadResult(job,token) {
    const path=job.files?.['detections.json'];
    if(!path?.startsWith(`/api/analysis/jobs/${job.id}/files/`))throw Error('Invalid analysis result.');
    const response=await fetch(path,{credentials:'same-origin',signal:AbortSignal.timeout(60000)});
    if(!response.ok)throw Error('The saved detections could not load. Refresh and open the result again.');
    const data=await response.json();if(token!==generation)return;
    if(data.source_sha256!==job.result?.source_sha256||data.model_signature!==job.result?.model_signature||data.total_frames!==job.result?.video?.frames)throw Error('The result does not match this recording. Please retry.');
    video.dispatchEvent(new CustomEvent('sigmoix:analysis-ready',{detail:{job,data}}));
    results.hidden=false;
    const counts=job.result.counts;
    document.querySelector('#analysis-summary').textContent=`${data.total_frames.toLocaleString()} frames analyzed · ${counts.person.toLocaleString()} person boxes · ${counts.held_product.toLocaleString()} product boxes · ${counts.shopping_basket.toLocaleString()} basket boxes`;
    document.querySelector('#download-analysis-video').href=job.files['annotated.mp4']+'?download=1';
    document.querySelector('#download-analysis-data').href=path+'?download=1';
    display('completed',100,'Your video is ready. Explore its detections or download the annotated result.');
  }
  async function watch(job,token,cancelOnly=false) {
    let failures=0;
    while(token===generation) {
      currentJob=job;
      const label=job.status==='cancel_requested'?'cancel_requested':job.stage;
      display(label,job.progress,job.status==='queued'?'Your recording is queued for private analysis.':job.frames_total?`${job.frames_done.toLocaleString()} / ${job.frames_total.toLocaleString()} frames processed`:job.error||'');
      if(job.status==='completed'){
        busy=false;cancelButton.hidden=true;updateAvailability();
        if(!cancelOnly)await loadResult(job,token);else display('completed',100,'The analysis had already completed. Open it from Recent analyses.');
        refreshRecent();return;
      }
      if(job.status==='failed'||job.status==='cancelled'){
        busy=false;cancelButton.hidden=true;updateAvailability();
        message.textContent=job.error||(job.status==='cancelled'?'Your preview is available. You can run analysis again.':'Analysis failed. Please retry with a different recording.');
        refreshRecent();return;
      }
      cancelButton.hidden=false;cancelButton.disabled=job.status==='cancel_requested';
      await wait(1100);if(token!==generation)return;
      try{job=await api(`/api/analysis/jobs/${job.id}`);failures=0;}
      catch(error){failures++;message.textContent='Connection interrupted. Reconnecting to your analysis…';if(failures>=8)throw Error('The connection was interrupted. Use Refresh under Recent analyses to reopen this job.');await wait(1500);}
    }
  }
  async function runAnalysis() {
    if(!file||busy||runButton.disabled)return;
    const selected=file,token=invalidate();busy=true;results.hidden=true;updateAvailability();
    display('uploading',0,'Creating your private analysis job…');
    try{
      const created=await post('/api/analysis/jobs',{name:selected.name,size:selected.size,type:selected.type});
      if(token!==generation){post(`/api/analysis/jobs/${created.id}/cancel`).catch(()=>{});return;}
      currentJob={id:created.id,status:'uploading'};cancelButton.hidden=false;cancelButton.disabled=false;
      if(created.multipart){
        for(let part=1;part<=created.part_count;part++){
          if(token!==generation)return;
          const offset=(part-1)*created.part_size;
          await sendFile(`/api/analysis/jobs/${created.id}/parts/${part}`,selected.slice(offset,offset+created.part_size),token,offset,selected.size);
        }
      }else await sendFile(created.upload_url,selected,token);
      if(token!==generation)return;
      const job=await post(`/api/analysis/jobs/${created.id}/submit`);if(token!==generation)return;
      currentJob=job;await watch(job,token);
    }catch(error){
      if(token!==generation)return;
      const old=currentJob;if(old?.status==='uploading')post(`/api/analysis/jobs/${old.id}/cancel`).catch(()=>{});
      busy=false;cancelButton.hidden=true;display('failed',0,error.message);updateAvailability();refreshRecent();
    }
  }
  async function cancelAnalysis() {
    const job=currentJob;if(!job)return;
    const token=++generation;
    if(xhr){xhr.abort();xhr=null;}
    busy=true;cancelButton.disabled=true;display('cancel_requested',progress.value,'Waiting for the processor to stop…');updateAvailability();
    try{const cancelled=await post(`/api/analysis/jobs/${job.id}/cancel`);if(token!==generation)return;await watch(cancelled,token,true);}
    catch(error){if(token!==generation)return;busy=false;cancelButton.hidden=true;message.textContent=error.message;updateAvailability();}
  }
  async function openSaved(id) {
    const token=invalidate(false);file=null;duration=null;busy=true;results.hidden=true;updateAvailability();
    try{const job=await api(`/api/analysis/jobs/${id}`);if(token!==generation)return;await watch(job,token);}
    catch(error){if(token!==generation)return;busy=false;cancelButton.hidden=true;display('failed',0,error.message);updateAvailability();}
  }
  async function refreshRecent() {
    try{
      const data=await api('/api/analysis/jobs');recentList.replaceChildren();
      recentMessage.textContent=data.jobs.length?'Your private analyses are available for seven days.':'Your analyzed recordings will appear here.';
      data.jobs.forEach(job=>{
        const row=document.createElement('div');row.className='recent-analysis-row';
        const info=document.createElement('div');const name=document.createElement('strong');name.textContent=job.file_name;
        const description=document.createElement('span');description.textContent=`${names[job.status]||job.status} · ${new Date(job.created_at*1000).toLocaleString()}`;info.append(name,description);row.append(info);
        if(job.status==='completed'||activeStatuses.has(job.status)){
          const button=document.createElement('button');button.type='button';button.className='camera-stop';button.textContent=job.status==='completed'?'View result':'View progress';button.addEventListener('click',()=>openSaved(job.id));row.append(button);
        }
        recentList.append(row);
      });
    }catch(error){recentMessage.textContent=error.message;}
  }
  video.addEventListener('sigmoix:recording-selected',event=>{
    invalidate();file=event.detail.file;duration=event.detail.duration??null;panel.hidden=true;results.hidden=true;updateAvailability();
  });
  video.addEventListener('sigmoix:recording-cleared',()=>{
    invalidate();file=null;duration=null;panel.hidden=true;results.hidden=true;updateAvailability();
  });
  runButton.addEventListener('click',runAnalysis);cancelButton.addEventListener('click',cancelAnalysis);
  document.querySelector('#refresh-analyses').addEventListener('click',()=>{health();refreshRecent();});
  health();refreshRecent();setInterval(health,10000);
})();
