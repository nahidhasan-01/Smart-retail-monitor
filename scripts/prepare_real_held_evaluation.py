"""Audit reserved real sessions and prepare prediction-free evaluation frames."""
import argparse,csv,json,math
from pathlib import Path
import cv2
from run_real_store_videos import sha
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/real_held_independent_evaluation'
FIELDS=('recording_session_id','performer_id','camera_id','recorded_at')

def validate_sessions(rows,root,known):
 results=[];seen={};ids=set()
 for row in rows:
  sid=row['session_id']
  if not sid or sid in ids:raise ValueError('Duplicate/empty session ID')
  ids.add(sid)
  if row['split']!='evaluation':raise ValueError('Reserved sessions must stay evaluation')
  path=(root/row['video_path']).resolve()
  if not path.is_relative_to((root/'data/raw').resolve()):raise ValueError('Video must be inside data/raw')
  result=dict(session_id=sid,video_path=row['video_path'],status='missing')
  if path.is_file():
   digest=sha(path);result['sha256']=digest
   if digest in known:result.update(status='rejected',reason='Byte-identical to development footage')
   elif digest in seen:result.update(status='rejected',reason='Duplicate reserved recording: '+seen[digest])
   else:
    absent=[f for f in FIELDS if not row.get(f,'').strip()]
    confirmed=row.get('independent_of_development','').lower()=='yes'
    result.update(status='eligible' if not absent and confirmed else 'needs_session_metadata',missing_metadata=absent,independence_confirmed=confirmed)
   seen[digest]=sid
  results.append(result)
 return results

def prepare(row,out,samples):
 path=ROOT/row['video_path'];cap=cv2.VideoCapture(str(path));count=0;shape=None
 fps=cap.get(cv2.CAP_PROP_FPS);declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
 try:
  while True:
   ok,im=cap.read()
   if not ok:break
   if shape and shape!=im.shape[:2]:raise ValueError('Changing video dimensions')
   shape=im.shape[:2];count+=1
 finally:cap.release()
 if not count or not math.isfinite(fps) or fps<=0:raise ValueError('Empty video or invalid FPS')
 wanted={round((count-1)*i/(samples-1)) for i in range(samples)};folder=out/row['session_id'];folder.mkdir();cap=cv2.VideoCapture(str(path));frames=[]
 try:
  for i in range(count):
   ok,im=cap.read()
   if not ok:raise ValueError('Sequential decoding changed')
   if i not in wanted:continue
   image=folder/f'frame_{i:06}.jpg'
   if not cv2.imwrite(str(image),im):raise ValueError('Image write failed')
   frames.append(dict(frame=i,image=str(image.relative_to(out)),image_sha256=sha(image),width=shape[1],height=shape[0],status='pending',held_products_xyxy=None,people_xyxy=None,scenario=None,reviewer=None,reviewer_kind=None,uncertain_reason=None))
 finally:cap.release()
 if sha(path)!=row['sha256']:raise ValueError('Source changed during extraction')
 return dict(**row,frames_decoded=count,declared_frames=declared,declared_minus_decoded=declared-count,nominal_fps=fps,timing='Sequential decoded-frame indices; nominal FPS times are approximate',frames=frames)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');args=p.parse_args()
 plan=json.loads((BASE/'plan.json').read_text())
 for filename,digest in plan['frozen_artifacts'].items():
  if sha(ROOT/filename)!=digest:raise ValueError('Frozen model/code changed: '+filename)
 rows=list(csv.DictReader(open(ROOT/plan['session_manifest'])))
 results=validate_sessions(rows,ROOT,set(plan['development_sha256']))
 report=dict(status='awaiting_new_recordings',sessions=results,independent_evaluation_completed=False,note='Hashes detect identical files only. Metadata confirmation is required; renamed/transcoded clips and different takes from old sessions remain development footage.')
 if args.prepare:
  if any(r['status']!='eligible' for r in results):raise ValueError('All reserved recordings must pass intake before preparing evaluation')
  out=BASE/'prepared'
  if out.exists():raise ValueError('Refusing to overwrite prepared evaluation')
  out.mkdir();prepared=[prepare(r,out,plan['frames_per_session']) for r in results]
  for r,original in zip(prepared,rows):r['session_metadata']={f:original[f] for f in FIELDS}
  (out/'annotations.json').write_text(json.dumps(dict(scope='Reserved real held-product evaluation; raw frames only, labels pending',sessions=prepared),indent=2)+'\n')
  report['status']='awaiting_annotations';report['prepared']='outputs/real_held_independent_evaluation/prepared/annotations.json'
 (BASE/'status.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
