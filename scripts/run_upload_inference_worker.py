"""Outbound private job worker for the hosted Sigmoix upload API."""
import argparse,json,logging,shutil,signal,threading,time,uuid
from pathlib import Path
from urllib.parse import urlparse
import requests
from upload_video_inference import UploadInference,AnalysisFailure,AnalysisCancelled,ROOT,artifact_names

logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')

def prune_local_jobs(root,now=None):
    """Expire only generated UUID job attempts; never follow directory symlinks."""
    cutoff=(time.time() if now is None else now)-7*86400
    if not root.exists() or root.is_symlink():return
    for job in root.iterdir():
        try:uuid.UUID(job.name)
        except ValueError:continue
        if job.is_symlink() or not job.is_dir():continue
        for attempt in job.iterdir():
            try:uuid.UUID(attempt.name)
            except ValueError:continue
            if not attempt.is_symlink() and attempt.is_dir() and attempt.stat().st_mtime<cutoff:shutil.rmtree(attempt)
        if not any(job.iterdir()):job.rmdir()

class Worker:
    def __init__(self,config,base_url=None):
        self.config=config;self.base=(base_url or config['site_url']).rstrip('/')
        parsed=urlparse(self.base)
        if parsed.scheme!='https' and not(parsed.scheme=='http' and parsed.hostname in ['localhost','127.0.0.1']):raise ValueError('Worker requires HTTPS or a loopback preview')
        self.engine=UploadInference();self.stop=threading.Event();self.job_stop=threading.Event();self.lock=threading.Lock();self.active=None
        self.progress_state=dict(stage='normalizing',progress=0,frames_done=0,frames_total=0)

    def request(self,method,path,lease=None,**kwargs):
        if not path.startswith('/api/') or '://' in path:raise ValueError('Invalid service path')
        headers={'X-Sigmoix-Worker-Key':self.config['worker_key']}
        if self.base.startswith('https://'):headers['OAI-Sites-Authorization']='Bearer '+self.config['site_token']
        if lease:headers['X-Job-Lease']=lease
        headers.update(kwargs.pop('headers',{}))
        response=requests.request(method,self.base+path,headers=headers,timeout=kwargs.pop('timeout',(10,90)),allow_redirects=False,**kwargs)
        if 300<=response.status_code<400 or response.status_code in (401,403):response.close();raise RuntimeError('The private Site denied processor access; service credentials may need renewal')
        response.raise_for_status();return response

    def heartbeat(self):
        while not self.stop.is_set():
            active=None
            try:
                self.request('POST','/api/processor/heartbeat',json={'worker_id':self.config['worker_id'],'model_signature':self.engine.signature}).close()
                with self.lock:active=dict(self.active) if self.active else None;progress=dict(self.progress_state)
                if active:
                    result=self.request('POST',f"/api/processor/jobs/{active['id']}/progress",lease=active['lease_token'],json=progress).json()
                    if result.get('cancelled'):self.cancel_if_current(active)
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code in (404,409,410):self.cancel_if_current(active)
                logging.warning('Processor heartbeat could not be completed; retrying')
            except Exception:logging.warning('Processor connection unavailable; retrying')
            self.stop.wait(5)

    def cancel_if_current(self,snapshot):
        with self.lock:
            if snapshot and self.active and snapshot['id']==self.active['id'] and snapshot['lease_token']==self.active['lease_token']:self.job_stop.set()

    def progress(self,stage,percent,done,total):
        with self.lock:self.progress_state=dict(stage=stage,progress=round(percent,2),frames_done=done,frames_total=total)

    def process(self,job):
        identifier=str(uuid.UUID(job['id']));lease=str(uuid.UUID(job['lease_token']))
        folder=ROOT/'outputs/upload_analysis_jobs'/identifier/lease;folder.mkdir(parents=True,exist_ok=False)
        self.job_stop.clear()
        with self.lock:self.active=job;self.progress_state=dict(stage='normalizing',progress=0,frames_done=0,frames_total=0)
        logging.info('Processing recording job %s',identifier)
        try:
            response=self.request('GET',f'/api/processor/jobs/{identifier}/input',lease=lease,stream=True)
            received=0
            with response, (folder/'input.bin').open('wb') as output:
                for chunk in response.iter_content(1024*1024):
                    if self.job_stop.is_set() or self.stop.is_set():raise AnalysisCancelled()
                    received+=len(chunk)
                    if received>self.engine.config['max_bytes']:raise AnalysisFailure('The uploaded video exceeds 1 GB.')
                    output.write(chunk)
            if received!=job['file_size']:raise AnalysisFailure('The uploaded video is incomplete. Please upload it again.')
            summary=self.engine.process(folder/'input.bin',folder,self.progress,self.job_stop)
            files=artifact_names(summary)
            for index,name in enumerate(files):
                if self.job_stop.is_set() or self.stop.is_set():raise AnalysisCancelled()
                self.progress('uploading_results',93+index*5/max(1,len(files)),summary['video']['frames'],summary['video']['frames'])
                with (folder/name).open('rb') as file:
                    self.request('PUT',f'/api/processor/jobs/{identifier}/files/{name}',lease=lease,data=file,headers={'Content-Type':'video/mp4' if name.endswith('.mp4') else 'application/json'}).close()
            self.request('POST',f'/api/processor/jobs/{identifier}/complete',lease=lease,json=summary).close()
            (folder/'complete.json').write_text(json.dumps({'completed':True,'source_sha256':summary['source_sha256'],'frames':summary['video']['frames']}))
            logging.info('Completed recording job %s (%s frames)',identifier,summary['video']['frames'])
        except AnalysisCancelled:
            if self.stop.is_set():
                try:self.request('POST',f'/api/processor/jobs/{identifier}/release',lease=lease,json={},timeout=(3,8)).close()
                except Exception:pass
            else:
                try:self.request('POST',f'/api/processor/jobs/{identifier}/fail',lease=lease,json={'code':'cancelled','message':'Analysis cancelled.'}).close()
                except Exception:pass
            logging.info('Stopped recording job %s',identifier)
        except Exception as error:
            message=str(error) if isinstance(error,AnalysisFailure) else 'Video analysis could not complete. Please try again or use a different recording.'
            logging.warning('Recording job %s failed (%s)',identifier,type(error).__name__)
            (folder/'failure.json').write_text(json.dumps({'error_type':type(error).__name__,'message':message}))
            try:self.request('POST',f'/api/processor/jobs/{identifier}/fail',lease=lease,json={'code':'processing_failed','message':message}).close()
            except Exception:pass
        finally:
            with self.lock:self.active=None
            for name in ['input.bin','annotated-intermediate.mp4']:
                (folder/name).unlink(missing_ok=True)

    def run(self,once=False):
        thread=threading.Thread(target=self.heartbeat,daemon=True);thread.start()
        logging.info('Sigmoix processor started; frozen models verified')
        cleaned=0
        try:
            while not self.stop.is_set():
                try:
                    if time.monotonic()-cleaned>3600:
                        self.request('POST','/api/processor/cleanup',json={}).close()
                        prune_local_jobs(ROOT/'outputs/upload_analysis_jobs');cleaned=time.monotonic()
                    claim=self.request('POST','/api/processor/claim',json={'worker_id':self.config['worker_id']}).json()['job']
                    if claim:self.process(claim)
                    elif once:return
                    if once:return
                except Exception:logging.warning('Processor queue is unavailable; retrying')
                self.stop.wait(2)
        finally:self.stop.set();self.job_stop.set();thread.join(timeout=6)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'.secrets/analysis-worker.json');parser.add_argument('--base-url');parser.add_argument('--once',action='store_true');args=parser.parse_args()
    config=json.loads(args.config.read_text());worker=Worker(config,args.base_url)
    def stop(*_):worker.stop.set();worker.job_stop.set()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    worker.run(args.once)

if __name__=='__main__':main()
