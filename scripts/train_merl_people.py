"""Frozen small overhead-person experiment; provisional AI labels, same camera."""
import csv,json,shutil,math
from pathlib import Path
import cv2,torch,yaml
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from report_real_store_video_run import score,total_scores
PANEL=ROOT/'outputs/merl_person_review_v1'
DATA=ROOT/'data/retail/merl_people_v1'
OUT=ROOT/'outputs/experiments/merl_people_v1'

def validate_rows(rows):
 train={r['subject'] for r in rows if r['split']=='train'};checks={r['subject'] for r in rows if r['split']=='check'}
 if train & checks:raise ValueError('Subject leakage between training and checks')
 seen=set();digests=set()
 for r in rows:
  if r['split'] not in ('train','check') or not r['ai_reviewed'] or r['human_verified']:raise ValueError('Invalid split/review')
  key=(r['source'],r['frame'])
  if key in seen or r['image_sha256'] in digests:raise ValueError('Duplicate sample')
  seen.add(key);digests.add(r['image_sha256'])
  for a,b,c,d in r['boxes_xyxy']:
   if not all(math.isfinite(v) for v in (a,b,c,d)) or not 0<=a<c<=920 or not 0<=b<d<=680:raise ValueError('Invalid person box')

def assess(path,rows,name):
 model=YOLO(str(path));folder=OUT/name;folder.mkdir();results=[]
 for r in rows:
  im=cv2.imread(str(PANEL/r['image']));p=model.predict(im,classes=[0],conf=.25,iou=.7,imgsz=640,device='cpu',verbose=False)[0];pred=[(v[:4],v[4]) for v in p.boxes.data.tolist()];counts=score(r['boxes_xyxy'],pred);results.append(dict(index=r['index'],subject=r['subject'],counts=counts,predictions=pred))
  pic=p.plot()
  for a,b,c,d in r['boxes_xyxy']:cv2.rectangle(pic,(a,b),(c,d),(0,220,255),2)
  cv2.imwrite(str(folder/f"{r['index']:02}.jpg"),pic)
 return dict(summary=total_scores(results,'counts'),by_subject={g:total_scores([x for x in results if x['subject']==g],'counts') for g in sorted({r['subject'] for r in rows})},rows=results)

def main():
 if DATA.exists() or OUT.exists():raise ValueError('Refusing to overwrite dataset/experiment')
 candidates=json.loads((PANEL/'candidates.json').read_text());annotations=json.loads((ROOT/'scripts/annotations/merl_people_v1.json').read_text());rows=[]
 if [r['index'] for r in annotations['rows']]!=list(range(len(candidates))):raise ValueError('Incomplete review')
 for r,a in zip(candidates,annotations['rows']):
  if a['excluded']:continue
  if sha(PANEL/r['image'])!=r['image_sha256']:raise ValueError('Changed raw image')
  rows.append(dict(**r,boxes_xyxy=a['boxes'],annotation_note=a['note'],ai_reviewed=True,human_verified=False,reviewer='Codex'))
 validate_rows(rows);DATA.mkdir(parents=True);OUT.mkdir(parents=True);torch.set_num_threads(4)
 for r in rows:
  split=r['split'];(DATA/'images'/split).mkdir(parents=True,exist_ok=True);(DATA/'labels'/split).mkdir(parents=True,exist_ok=True);shutil.copy2(PANEL/r['image'],DATA/'images'/split/r['image'])
  lines=[]
  for a,b,c,d in r['boxes_xyxy']:lines.append(f'0 {(a+c)/1840:.10f} {(b+d)/1360:.10f} {(c-a)/920:.10f} {(d-b)/680:.10f}\n')
  (DATA/'labels'/split/Path(r['image']).with_suffix('.txt')).write_text(''.join(lines))
 (DATA/'frames.json').write_text(json.dumps(rows,indent=2));(DATA/'review.json').write_text(json.dumps(annotations,indent=2))
 frozen={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()};baseline=ROOT/'yolo11n.pt';checks=[r for r in rows if r['split']=='check']
 plan=dict(baseline_sha256=sha(baseline),input_hashes=frozen,epochs=30,checkpoint='last.pt after fixed 30 epochs; no check-set checkpoint selection',training_subjects=sorted({r['subject'] for r in rows if r['split']=='train'}),check_subjects=sorted({r['subject'] for r in checks}),confidence=.25,nms_iou=.7,imgsz=640,match_iou=.5,criteria='Check TP must not decrease; FP must not increase; each subject TP must not decrease; at least pooled TP or FP must improve. Otherwise do not use candidate for association.',scope='Small same-camera subject-separated development checks; AI annotations, no independent human verification or final-test claim.',annotation_sha256=sha(ROOT/'scripts/annotations/merl_people_v1.json'),script_sha256=sha(Path(__file__)))
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));before=assess(baseline,checks,'baseline');print('Baseline',before['summary'],flush=True)
 config=OUT/'fit_only.yaml';config.write_text('# Validation path aliases training; no check images passed to trainer.\n'+yaml.safe_dump(dict(path=str(DATA),train='images/train',val='images/train',names={0:'person'})))
 model=YOLO(str(baseline));model.train(data=str(config),epochs=30,patience=0,imgsz=640,batch=4,workers=0,device='cpu',seed=42,deterministic=True,optimizer='AdamW',lr0=.001,mosaic=.25,close_mosaic=5,degrees=20,translate=.08,scale=.15,fliplr=.5,flipud=.5,cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training')
 candidate=OUT/'training/weights/last.pt';after=assess(candidate,checks,'candidate');b=before['summary'];c=after['summary'];passed=c['tp']>=b['tp'] and c['fp']<=b['fp'] and (c['tp']>b['tp'] or c['fp']<b['fp']) and all(after['by_subject'][g]['tp']>=before['by_subject'][g]['tp'] for g in before['by_subject'])
 for p,digest in frozen.items():
  if sha(ROOT/p)!=digest:raise ValueError('Frozen data changed')
 if sha(baseline)!=plan['baseline_sha256']:raise ValueError('Baseline weights changed')
 result=dict(status='complete',candidate=str(candidate.relative_to(ROOT)),candidate_sha256=sha(candidate),baseline=before,candidate_checks=after,passes_criteria=passed,training_images=sum(r['split']=='train' for r in rows),check_images=len(checks),excluded=len(candidates)-len(rows),human_verified=False,independent_evaluation=False,default_changed=False)
 (OUT/'report.json').write_text(json.dumps(result,indent=2));cards=''.join(f'<article><h2>Subject {r["subject"]}, frame {r["frame"]}</h2><img src="baseline/{r["index"]:02}.jpg"><img src="candidate/{r["index"]:02}.jpg"></article>' for r in checks)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL person detector comparison</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}img{max-width:48%}article{margin:25px 0}</style><h1>Overhead person development comparison</h1><p>Baseline left, candidate right; yellow provisional AI person labels. Different subjects, same camera. Not independent human-verified accuracy.</p><pre>'+json.dumps(dict(baseline=b,candidate=c,passes=passed),indent=2)+'</pre>'+cards)
 print(json.dumps(dict(baseline=b,candidate=c,passes=passed)),flush=True)
if __name__=='__main__':main()
