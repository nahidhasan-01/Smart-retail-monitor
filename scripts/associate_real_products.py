"""Experimental geometric/temporal links; proximity is not verified ownership."""
import argparse,csv,json,math
from collections import Counter,defaultdict
from pathlib import Path
import cv2
from run_real_store_videos import sha
ROOT=Path(__file__).resolve().parents[1]
CONFIG=dict(min_score=.35,min_margin=.15,confirmation_observations=3,max_observation_gap=2,expiry_frames=30)


def candidate_score(product,person):
 x,y,z,t=product; a,b,c,d=person;w=c-a;h=d-b
 if min(w,h)<=0:return None
 cx=(x+z)/2;cy=(y+t)/2;rx=(cx-a)/w;ry=(cy-b)/h
 # Body-side/hand-height proxy only: no hand pose or ownership model.
 if not -.35<=rx<=1.35 or not .30<=ry<=.95:return None
 distance=min(math.hypot((rx-.05)/.7,(ry-.62)/.5),math.hypot((rx-.95)/.7,(ry-.62)/.5))
 return max(0.,1-distance/1.5)


class Associator:
 def __init__(self,config=None):self.config=dict(CONFIG if config is None else config);self.state={};self.last_frame=-1
 def step(self,frame,products,people):
  if frame<=self.last_frame:raise ValueError('Frames must increase strictly')
  self.last_frame=frame;c=self.config
  self.state={k:v for k,v in self.state.items() if frame-v['frame']<=c['expiry_frames']}
  result=[]
  for index,p in enumerate(products):
   pid=p['track_id'];ranked=[]
   for person in people:
    if person['track_id'] is None:continue
    value=candidate_score(p['box'],person['box'])
    if value is not None:ranked.append((value,person['track_id']))
   ranked.sort(reverse=True);best=ranked[0] if ranked else (0.,None);margin=best[0]-(ranked[1][0] if len(ranked)>1 else 0.)
   status='unassigned';reason='no_current_person_in_hand_height_region';candidate=None;streak=0
   if best[1] is not None and best[0]>=c['min_score']:
    if margin<c['min_margin']:status='uncertain';reason='multiple_similar_person_candidates'
    else:
     candidate=best[1];old=self.state.get(pid) if pid is not None else None
     streak=(old['streak']+1 if old and old['person']==candidate and frame-old['frame']<=c['max_observation_gap'] else 1)
     status='linked' if streak>=c['confirmation_observations'] else 'tentative';reason='geometric_temporal_candidate' if status=='linked' else 'awaiting_temporal_confirmation'
     if pid is None:status='uncertain';reason='product_track_unconfirmed';candidate=None;streak=0
   elif best[1] is not None:reason='weak_geometric_support'
   if pid is not None:
    if candidate is None:self.state.pop(pid,None)
    else:self.state[pid]=dict(person=candidate,frame=frame,streak=streak)
   result.append(dict(product_index=index,product_track_id=pid,candidate_person_id=candidate,linked_person_id=candidate if status=='linked' else None,status=status,reason=reason,geometric_score=round(best[0],6),score_margin=round(margin,6),confirmation_observations=streak))
  return result


def read_detections(path,count,width,height):
 frames=defaultdict(lambda:dict(person=[],held_product=[]))
 for number,r in enumerate(csv.DictReader(open(path,newline=''))):
  frame=int(r['frame']);kind=r['class'];box=[float(r[k]) for k in ('x1','y1','x2','y2')]
  a,b,c,d=box
  if not (0<=frame<count and kind in ('person','held_product') and all(math.isfinite(x) for x in box) and 0<=a<c<=width and 0<=b<d<=height):raise ValueError('Invalid detection CSV row')
  frames[frame][kind].append(dict(track_id=int(r['track_id']) if r['track_id'] else None,box=box,confidence=float(r['confidence']),detection_row=number))
 return frames


def run_video(run,out,summary,render):
 stem=Path(summary['source']).stem;source=run/stem;folder=out/stem;folder.mkdir();count=summary['frames_processed'];width=summary['width'];height=summary['height'];fps=summary['fps']
 frames=read_detections(source/'detections.csv',count,width,height);engine=Associator();counts=Counter();links=[];samples=set(summary['samples']);cap=writer=None
 if render:
  cap=cv2.VideoCapture(str(source/'annotated.mp4'));writer=cv2.VideoWriter(str(folder/'associated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
  if not cap.isOpened() or not writer.isOpened():raise ValueError('Cannot open render input/output')
 try:
  for frame in range(count):
   current=frames[frame];associations=engine.step(frame,current['held_product'],current['person']);people={p['track_id']:p for p in current['person']}
   im=None
   if render:
    ok,im=cap.read()
    if not ok:raise ValueError('Annotated input ended early')
   for link,p in zip(associations,current['held_product']):
    counts[link['status']]+=1;links.append(dict(frame=frame,time_seconds_approx=frame/fps,detection_row=p['detection_row'],**link))
    if im is None:continue
    x,y,z,t=p['box'];mid=(round((x+z)/2),round((y+t)/2));owner=link['linked_person_id'];color=(40,220,255) if owner is not None else (60,160,255)
    label=f"P{owner} proximity link" if owner is not None else link['status']
    cv2.putText(im,label,(round(x),min(height-10,round(t)+20)),0,.48,color,1)
    if owner is not None:
     a,b,c,d=people[owner]['box'];cv2.line(im,mid,(round((a+c)/2),round(b+.6*(d-b))),color,2)
   if im is not None:
    cv2.rectangle(im,(0,54),(width,82),(20,20,20),-1);cv2.putText(im,'EXPERIMENTAL ASSOCIATION | proximity links, not verified ownership or actions',(12,74),0,.55,(40,220,255),1);writer.write(im)
    name=f'frame_{frame:06}.jpg'
    if name in samples:cv2.imwrite(str(folder/name),im)
 finally:
  if cap:cap.release()
  if writer:writer.release()
 fields=['frame','time_seconds_approx','detection_row','product_index','product_track_id','candidate_person_id','linked_person_id','status','reason','geometric_score','score_margin','confirmation_observations']
 with (folder/'associations.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(links)
 expected=summary['detections_by_class'].get('held_product',0)
 if len(links)!=expected:raise ValueError('Association rows lost product detections')
 verified=0
 if render:
  cap=cv2.VideoCapture(str(folder/'associated.mp4'))
  while True:
   ok,im=cap.read()
   if not ok:break
   if im.shape[:2]!=(height,width):raise ValueError('Render dimensions changed')
   verified+=1
  cap.release()
  if verified!=count:raise ValueError('Rendered frame count mismatch')
 result=dict(video=stem,frames=count,product_detection_rows=len(links),status_counts=dict(counts),verified_output_frames=verified,association_accuracy=None,source_detection_sha256=sha(source/'detections.csv'),association_csv_sha256=sha(folder/'associations.csv'))
 (folder/'summary.json').write_text(json.dumps(result,indent=2));return result


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=ROOT/'outputs/real_store_video_runs/run_10d0c16e');p.add_argument('--out',type=Path,default=ROOT/'outputs/real_product_association_v1');p.add_argument('--no-render',action='store_true');args=p.parse_args()
 run=args.run.resolve();out=args.out.resolve()
 if out.exists():raise ValueError('Refusing to overwrite association run')
 summary=json.loads((run/'summary.json').read_text());out.mkdir(parents=True)
 plan=dict(source_run=str(run.relative_to(ROOT)),source_summary_sha256=sha(run/'summary.json'),source_detection_hashes={Path(s['source']).stem:sha(run/Path(s['source']).stem/'detections.csv') for s in summary['summaries']},script_sha256=sha(Path(__file__)),settings=CONFIG,scope='Experimental geometric temporal associations on development videos. No identity stitching, hand pose, ownership truth or actions. Independent evaluation skipped at user request; no accuracy claim.')
 (out/'plan.json').write_text(json.dumps(plan,indent=2));results=[]
 for s in summary['summaries']:
  result=run_video(run,out,s,not args.no_render);results.append(result);print(json.dumps(result),flush=True)
 report=dict(status='complete',frames=sum(r['frames'] for r in results),verified_output_frames=sum(r['verified_output_frames'] for r in results),videos=results,independent_evaluation=False,association_accuracy=None,scope=plan['scope'])
 (out/'report.json').write_text(json.dumps(report,indent=2))
 cards=[]
 for r,s in zip(results,summary['summaries']):
  stem=r['video'];cards.append(f'<section><h2>{stem}</h2><p>{r["status_counts"]}</p><a href="{stem}/associated.mp4">Annotated association video</a> · <a href="{stem}/associations.csv">Every product detection and association status</a><div>'+''.join(f'<img src="{stem}/{name}" width="480">' for name in s['samples'])+'</div></section>')
 (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Experimental product association</title><style>body{font:16px system-ui;margin:24px;background:#18212b;color:#eee}a{color:#9ce}img{max-width:48%;margin:4px}</style><h1>Person–product association: development prototype</h1><p>Yellow links connect current person and product tracks after three supported observations. Orange statuses are tentative, uncertain or unassigned. Geometry is not proof of holding or ownership. Shelf false detections may still receive links. Person/product ID switches reset or corrupt links. No actions or alerts.</p>'+''.join(cards))
 print('Complete:',out,flush=True)
if __name__=='__main__':main()
