"""Receive processor credentials on hidden stdin; write private local files only."""
import base64,json,os,sys,termios,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.stdin.isatty():
 settings=termios.tcgetattr(sys.stdin.fileno());settings[3]&=~termios.ECHO;termios.tcsetattr(sys.stdin.fileno(),termios.TCSANOW,settings)
print('Ready for processor configuration JSON on stdin (input is hidden).',flush=True)
data=json.loads(sys.stdin.readline())
assert len(data['worker_key'])==64 and data['site_url'].startswith('https://sigmoix-retail-demo.')
folder=ROOT/'.secrets';folder.mkdir(exist_ok=True,mode=0o700);os.chmod(folder,0o700)
config=folder/'analysis-worker.json'
old=json.loads(config.read_text()) if config.exists() else {}
data['worker_id']=old.get('worker_id',str(uuid.uuid4()))
config.write_text(json.dumps(data,indent=2));os.chmod(config,0o600)
dev=ROOT/'sites/sigmoix-retail-demo/.dev.vars'
lines=dev.read_text().splitlines() if dev.exists() else []
lines=[line for line in lines if not line.startswith(('INFERENCE_WORKER_KEY=','LOCAL_ANALYSIS_PREVIEW='))]
lines += ['INFERENCE_WORKER_KEY='+data['worker_key'],'LOCAL_ANALYSIS_PREVIEW=1']
dev.write_text('\n'.join(lines)+'\n');os.chmod(dev,0o600)
expiry=None
try:
 part=data['site_token'].split('.')[1];payload=json.loads(base64.urlsafe_b64decode(part+'='*(-len(part)%4)));expiry=payload.get('exp')
except (IndexError,ValueError,TypeError):pass
print(json.dumps({'configured':True,'credentials_private':True,'service_token_expiry_unix':expiry}),flush=True)
