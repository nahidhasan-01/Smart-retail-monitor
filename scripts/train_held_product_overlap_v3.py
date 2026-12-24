"""Fixed overlap correction experiment on related phone development footage only."""
import json,shutil,csv,html
from pathlib import Path
from collections import defaultdict
import cv2,torch,yaml
from ultralytics import YOLO
from run_real_store_videos import sha
from run_real_product_runtime_v4 import runtime_original,evaluate
from report_real_store_video_run import total_scores
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/experiments/held_product_overlap_v3'; DATA=ROOT/'data/retail/held_product_overlap_v3'
REVIEW=ROOT/'outputs/held_product_overlap_v3_review'; BASEDATA=ROOT/'data/retail/held_product_overlap_v2'
WEIGHT=ROOT/'outputs/experiments/real_product_runtime_v4/training/weights/last.pt'
ANNOTATIONS={
 '54_-15':[[131,123,212,174],[144,160,193,219]],
 '75_-15':[[181,179,246,230],[170,218,234,255]],
 '75_+15':[[157,193,231,244],[164,244,227,285]],
 '119_-15':[[266,247,345,299]],
}

def main():
 if OUT.exists() or DATA.exists():raise ValueError('Refusing overwrite')
 OUT.mkdir(parents=True);shutil.copytree(BASEDATA/'images',DATA/'images');shutil.copytree(BASEDATA/'labels',DATA/'labels')
 training=json.loads((BASEDATA/'frames.json').read_text());original=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text());neighbors=json.loads((REVIEW/'frames.json').read_text())
 decisions=dict(human_verified=False,reviewer_kind='AI visual review of raw center and +/-15 frames',corrected_original_index9=dict(boxes=[[207,232,261,272]],reason='Orange packet is on shelf; only brown held packet is target'),excluded_original_indices={'27':'Held status of blue/white lower package against stocked shelf unresolved.','60':'Lower overlapping package extent not reliably separable.'},neighbor_training_boxes=ANNOTATIONS,scope='V2 label corrections inherited; four new reviewed neighboring crops rebalance prior misses. Centers 54/75/119 not added. New exclusions:54+15 shelf-contact jar;119+15 pickup extent uncertain. Original labels preserved; no independent evaluation.')
 (OUT/'annotation_decisions.json').write_text(json.dumps(decisions,indent=2))
 def normalized(boxes):return [[(a+c)/960,(b+d)/960,(c-a)/480,(d-b)/480] for a,b,c,d in boxes]
 revised=[]
 for r in original:
  if r['index'] in (27,60):continue
  r=dict(r)
  if r['index']==9:r['boxes']=normalized(decisions['corrected_original_index9']['boxes'])
  revised.append(r)
 filtered=[]
 excluded={(r['source'],r['frame']) for r in original if r['index'] in (27,60)}
 for r in training:
  if (r['source'],r['frame']) in excluded:
   (DATA/r['image']).unlink();(DATA/Path(r['image'].replace('images/','labels/')).with_suffix('.txt')).unlink();continue
  r=dict(r)
  if r.get('index')==9 and r['source']=='data/raw/IMG_1468.MOV' and r['frame']==346:r['boxes']=normalized(decisions['corrected_original_index9']['boxes'])
  filtered.append(r)
 for name,boxes in ANNOTATIONS.items():
  rec=next(r for r in neighbors if r['image']==name+'.jpg');image='images/development/overlap_'+name+'.jpg';shutil.copy2(REVIEW/rec['image'],DATA/image)
  filtered.append(dict(rec,index='overlap_'+name,image=image,boxes=normalized(boxes),human_verified=False,group='unconfirmed_recording_session'))
 for r in filtered:
  label=DATA/Path(r['image'].replace('images/','labels/')).with_suffix('.txt');label.write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in box)+'\n' for box in r['boxes']))
 (DATA/'frames.json').write_text(json.dumps(filtered,indent=2));(OUT/'revised_development_references.json').write_text(json.dumps(revised,indent=2))
 runtime=[r for r in json.loads((ROOT/'data/retail/real_held_products_development_v4/runtime_review.json').read_text()) if r['role']=='check']
 oldpath=ROOT/'data/retail/real_held_products_development_v3';old=json.loads((oldpath/'regression/frames.json').read_text())
 regression=[dict(index=r['index'],project_image=str(oldpath.relative_to(ROOT))+'/'+r['image'],pixel_boxes=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]) for r in old]
 assert not {(r['source'],r['frame']) for r in filtered}&{(r['source'],r['frame']) for r in runtime+old}
 config=OUT/'fit_only.yaml';config.write_text(yaml.safe_dump(dict(path=str(DATA),train='images/development',val='images/development',names={0:'held_product'})))
 inputs={str(p.relative_to(ROOT)):sha(p) for folder in (DATA,REVIEW) for p in folder.rglob('*') if p.is_file() and p.suffix != '.cache'}
 for p in [ROOT/'data/retail/real_held_products_development_v4/runtime_review.json',oldpath/'regression/frames.json',Path(__file__).resolve(),OUT/'annotation_decisions.json',OUT/'revised_development_references.json']:inputs[str(p.relative_to(ROOT))]=sha(p)
 plan=dict(epochs=20,checkpoint='last.pt',seed=42,imgsz=480,confidence=.25,nms_iou=.5,match_iou=.5,baseline_sha256=sha(WEIGHT),input_hashes=inputs,training_images=len(filtered),added_images=4,excluded_original_indices=[27,60],corrected_original_indices=[9],gate='Revised development moments: TP nondecreasing, FP nonincreasing, multiple-product TP strictly increases. Both existing runtime and regression panels: TP nondecreasing and FP nonincreasing. All required.',scope='Consumed related AI-reviewed development panels; revised original moments include training data. No independent accuracy or tracking/ownership claim. Baskets deferred. No threshold/checkpoint sweep.')
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));torch.set_num_threads(4)
 raw={};wanted=defaultdict(set);windows=defaultdict(list)
 for r in original:wanted[r['source']].add(r['frame'])
 for src,frames in wanted.items():
  for row in csv.DictReader(open(ROOT/'outputs/real_store_video_runs/run_10d0c16e'/Path(src).stem/'crop_proposals.csv')):
   if int(row['frame']) in frames:windows[(src,int(row['frame']))].append([int(row[k]) for k in ('x1','y1','x2','y2')])
  cap=cv2.VideoCapture(str(ROOT/src));i=0
  while i<=max(frames):
   ok,im=cap.read();assert ok
   if i in frames:raw[(src,i)]=im
   i+=1
  cap.release()
 def check(model,name):
  overall=runtime_original(model,revised,raw,windows);multi_ids={r['index'] for r in revised if len(r['boxes'])>1};multi=total_scores([r for r in overall['rows'] if r['index'] in multi_ids],'counts')
  return dict(revised=overall,multiple=multi,historical_original50=runtime_original(model,original,raw,windows),runtime=evaluate(model,runtime,OUT/(name+'_runtime')),regression=evaluate(model,regression,OUT/(name+'_regression')))
 model=YOLO(str(WEIGHT));results={'baseline':check(model,'baseline')};print('Baseline complete',flush=True)
 model.train(data=str(config),epochs=20,patience=0,device='cpu',imgsz=480,batch=4,workers=0,seed=42,deterministic=True,optimizer='AdamW',lr0=.00015,mosaic=.25,close_mosaic=5,degrees=5,translate=.05,scale=.15,fliplr=.5,flipud=0.,cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training')
 weight=OUT/'training/weights/last.pt';(OUT/'checkpoint.json').write_text(json.dumps(dict(path=str(weight.relative_to(ROOT)),sha256=sha(weight)),indent=2));results['candidate']=check(YOLO(str(weight)),'candidate')
 b,c=results['baseline'],results['candidate'];passes=all(c[k]['summary']['tp']>=b[k]['summary']['tp'] and c[k]['summary']['fp']<=b[k]['summary']['fp'] for k in ('revised','runtime','regression')) and c['multiple']['tp']>b['multiple']['tp']
 for p,h in inputs.items():assert sha(ROOT/p)==h,p
 assert sha(WEIGHT)==plan['baseline_sha256']
 report=dict(status='complete',passes_gate=passes,default_changed=False,baskets_enabled=False,independent_evaluation=False,human_verified=False,results=results)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));summary={n:{k:(v if k=='multiple' else v['summary']) for k,v in r.items()} for n,r in results.items()};print(json.dumps(summary,indent=2),flush=True);print('Gate:',passes,flush=True)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Overlap correction experiment</title><style>body{font:17px system-ui;margin:30px}img{max-width:45%}</style><h1>Overlap correction experiment</h1><p>Related AI-reviewed development only; includes training fit. Basket inference disabled. Defaults unchanged.</p><p>Fixed gate passed: '+str(passes)+'</p><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre><p><a href="annotation_decisions.json">Label corrections and exclusions</a> · <a href="report.json">Full results</a></p>'+''.join('<h2>Neighbor '+n+'</h2><img src="../../../held_product_overlap_v3_review/'+n+'.jpg">' for n in ANNOTATIONS))
if __name__=='__main__':main()
