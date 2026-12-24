"""Run an actual upload job and verify downloaded output against its source."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2,requests
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base-url',default='http://127.0.0.1:8790');p.add_argument('--source',type=Path,default=ROOT/'data/raw/Test.mp4');p.add_argument('--config',type=Path);p.add_argument('--job-id',help='Verify an existing job instead of creating another upload');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 base=args.base_url.rstrip('/');session=requests.Session();session.headers['Origin']=base
 if args.config:
  credentials=json.loads(args.config.read_text());session.headers['X-Sigmoix-Worker-Key']=credentials['worker_key'];session.headers['OAI-Sites-Authorization']='Bearer '+credentials['site_token']
 def request(method,path,**kwargs):
  if not path.startswith('/api/'):raise ValueError('Unexpected API path')
  r=session.request(method,base+path,allow_redirects=False,timeout=90,**kwargs);r.raise_for_status();return r
 source=args.source;source_hash=hashlib.sha256(source.read_bytes()).hexdigest();args.output.mkdir(parents=True,exist_ok=False)
 if args.job_id:
  import uuid
  job={'id':str(uuid.UUID(args.job_id))};print('Verifying existing job',job['id'],flush=True)
 else:
  job=request('POST','/api/analysis/jobs',json={'name':'verified-'+source.name,'size':source.stat().st_size,'type':'video/mp4'}).json();print('Created job',job['id'],flush=True)
  with source.open('rb') as f:
   if job.get('multipart'):
    for part in range(1,job['part_count']+1):request('PUT',f"/api/analysis/jobs/{job['id']}/parts/{part}",data=f.read(job['part_size']))
   else:request('PUT',job['upload_url'],data=f)
  request('POST',f"/api/analysis/jobs/{job['id']}/submit",json={})
 stages=[];data=None
 for _ in range(600):
  data=request('GET',f"/api/analysis/jobs/{job['id']}").json()
  if not stages or stages[-1]!=data['stage']:stages.append(data['stage']);print(data['status'],data['stage'],data['progress'],flush=True)
  if data['status'] in ('completed','failed','cancelled'):break
  time.sleep(1)
 assert data['status']=='completed',data.get('error')
 summary=data['result'];assert summary['source_sha256']==source_hash
 response=request('GET',data['files']['detections.json']);det=response.json();assert det['source_sha256']==source_hash and det['model_signature']==summary['model_signature']
 assert det['total_frames']==len(det['frames'])==summary['video']['frames']
 counts={key:0 for key in summary['counts']}
 for i,frame in enumerate(det['frames']):
  assert frame['frame']==i
  for d in frame['detections']:
   a,b,c,e=d['box'];assert 0<=a<c<=det['width'] and 0<=b<e<=det['height'] and 0<=d['confidence']<=1
   counts[d['class']]+=1
 assert counts==summary['counts']
 (args.output/'detections.json').write_bytes(response.content)
 assert hashlib.sha256(response.content).hexdigest()==summary['detections_sha256']
 response=request('GET',data['files']['annotated.mp4'],stream=True);path=args.output/'annotated.mp4'
 with response,path.open('wb') as f:
  for chunk in response.iter_content(1024*1024):f.write(chunk)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['annotated_sha256']
 cap=cv2.VideoCapture(str(path));decoded=0
 while True:
  ok,im=cap.read()
  if not ok:break
  assert im.shape[:2]==(det['height'],det['width']);decoded+=1
 cap.release();assert decoded==det['total_frames']
 partial=request('GET',data['files']['source.mp4'],headers={'Range':'bytes=0-1023'});assert partial.status_code==206 and len(partial.content)==1024
 event_count=None
 if summary.get('event_schema_version')==1:
  event_response=request('GET',data['files']['events.json']);event_data=event_response.json()
  assert hashlib.sha256(event_response.content).hexdigest()==summary['events_sha256']
  assert event_data['source_sha256']==source_hash and event_data['model_signature']==summary['model_signature']
  assert event_data['accuracy_evaluated'] is False and event_data['assessment']['operational_alerts_validated'] is False
  event_count=len(event_data['events']);assert event_count==len(summary['event_files'])
  (args.output/'events.json').write_bytes(event_response.content)
  for entry in summary['event_files']:
   clip_response=request('GET',data['files'][entry['name']]);assert hashlib.sha256(clip_response.content).hexdigest()==entry['sha256']
   clip_path=args.output/entry['name'];clip_path.write_bytes(clip_response.content);capture=cv2.VideoCapture(str(clip_path));clip_frames=0
   while True:
    ok,_=capture.read()
    if not ok:break
    clip_frames+=1
   capture.release();assert clip_frames>0
 (args.output/'verification.json').write_text(json.dumps({'job_id':job['id'],'stages_observed':stages,'source_sha256':source_hash,'result':summary,'decoded_frames':decoded,'range_download_verified':True,'event_count':event_count,'event_files_verified':event_count is not None,'actual_inference':True,'independent_accuracy':False},indent=2))
 print('VERIFIED',decoded,'frames',counts,flush=True)

if __name__=='__main__':main()
