"""One frozen reserved MERL evaluation and separate related-phone development checks."""
import json,sys,csv,cv2,torch,html
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from report_real_store_video_run import score,total_scores
from finalize_merl_fullframe_v1 import matched_indices
from product_domain_inference_v1 import predict_products,development_gate
from train_product_domains_v1 import EXP,DATA,SOURCE,BASELINES
from run_real_product_runtime_v4 import evaluate as phone_evaluate,runtime_original
OUT=ROOT/'outputs/product_domains_v1'

def phone_rows():
 runtime=[r for r in json.loads((ROOT/'data/retail/real_held_products_development_v4/runtime_review.json').read_text()) if r['role']=='check'];old=json.loads((ROOT/'data/retail/real_held_products_development_v3/regression/frames.json').read_text());regression=[]
 for r in old:
  regression.append(dict(index=r['index'],source=r['source'],frame=r['frame'],project_image='data/retail/real_held_products_development_v3/'+r['image'],pixel_boxes=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]))
 return runtime,regression

def freeze():
 path=EXP/'evaluation_plan.json'
 if path.exists():raise ValueError('Refuse refreeze')
 manifest=json.loads((SOURCE/'manifest.json').read_text());runtime,regression=phone_rows();train={(r['source'],r['frame']) for r in manifest['rows'] if r['domain']=='phone' and r['split']=='train'};assert not train&{(r['source'],r['frame']) for r in runtime+regression}
 paths=[Path(__file__),ROOT/'scripts/product_domain_inference_v1.py',SOURCE/'manifest.json',ROOT/'data/retail/real_held_products_development_v4/runtime_review.json',ROOT/'data/retail/real_held_products_development_v3/regression/frames.json',ROOT/'data/retail/real_held_products_development_v2/frames.json']
 paths += [ROOT/r['project_image'] for r in runtime+regression]
 paths += [ROOT/r['image'] for r in manifest['rows'] if r['split']=='reserved_check']
 weights={d:json.loads((EXP/d/'checkpoint.json').read_text()) for d in ('merl','phone')}
 for d,r in weights.items():assert sha(ROOT/r['weight'])==r['sha256']
 plan=dict(input_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},weights=weights,training_plan_sha256=sha(EXP/'plan.json'),merl_check_subjects=['4','13','17','19'],class_mapping=dict(merl_baseline=1,merl_candidate=0,phone_baseline=0,phone_candidate=0),match_iou=.5,thresholds='From pretraining plan, unchanged. No checkpoint/threshold selection on checks.',phone_scope='Related development, original50 are training fit only. Runtime and regression exact frames excluded from all89phone training images.',new_merl_scope='Previously reserved same-camera provisional AI labels,25complete images25targets19small appearances. Not human-verified final accuracy.',default_changed=False)
 path.write_text(json.dumps(plan,indent=2));print('Final checkpoints and evaluation inputs frozen',flush=True)

def draw(im,pred,title):
 pic=im.copy()
 for r in pred:
  a,b,c,d=map(round,r['box']);cv2.rectangle(pic,(a,b),(c,d),(50,235,70),2);cv2.putText(pic,f'product {r["confidence"]:.2f}',(a,max(90,b-4)),0,.4,(50,235,70),1)
 cv2.rectangle(pic,(0,0),(pic.shape[1]-1,57),(20,20,20),-1);cv2.putText(pic,title,(8,22),0,.46,(255,255,255),1);cv2.putText(pic,'Product candidates only | no hands, ownership or action inference',(8,44),0,.41,(255,255,255),1)
 return pic

def merl_assess(model,rows,product_class,mode):
 results=[];(OUT/mode).mkdir(parents=True,exist_ok=True)
 for r in rows:
  im=cv2.imread(str(ROOT/r['image']));detail=predict_products(model,im,product_class);pred=[(p['box'],p['confidence']) for p in detail['candidate']];counts=score(r['products'],pred);matches=matched_indices(r['products'],pred);small={i for i,(a,b,c,d) in enumerate(r['products']) if (c-a)*(d-b)<=1600}
  results.append(dict(subject=r['subject'],source=r['source'],frame=r['frame'],image=r['image'],targets=r['products'],counts=counts,full_counts=score(r['products'],[(p['box'],p['confidence']) for p in detail['full']]),small=dict(targets=len(small),matched=len(small&matches)),negative_fp=counts['fp'] if not r['products'] else 0,details=detail))
  pic=draw(im,detail['candidate'],f'{mode} product-only comparison | S{r["subject"]} f{r["frame"]}')
  for a,b,c,d in r['products']:cv2.rectangle(pic,(a,b),(c,d),(0,220,255),1)
  cv2.imwrite(str(OUT/mode/f'{r["subject"]}_{r["frame"]}.jpg'),pic)
 def summary(subset):return dict(**total_scores(subset,'counts'),negative_fp=sum(r['negative_fp'] for r in subset),small_targets=sum(r['small']['targets'] for r in subset),small_matched=sum(r['small']['matched'] for r in subset))
 return dict(summary=summary(results),full_summary=total_scores(results,'full_counts'),by_subject={s:summary([r for r in results if r['subject']==s]) for s in sorted({r['subject'] for r in results})},rows=results)

def phone_raw(labels):
 wanted=defaultdict(set);windows=defaultdict(list);raw={}
 for r in labels:wanted[r['source']].add(r['frame'])
 for source,frames in wanted.items():
  for r in csv.DictReader(open(ROOT/'outputs/real_store_video_runs/run_f6dc8e98'/Path(source).stem/'crop_proposals.csv')):
   f=int(r['frame'])
   if f in frames:windows[source,f].append([int(r[k]) for k in ('x1','y1','x2','y2')])
  cap=cv2.VideoCapture(str(ROOT/source));f=0
  while f<=max(frames):
   ok,im=cap.read();assert ok
   if f in frames:raw[source,f]=im
   f+=1
  cap.release()
 return raw,windows

def evaluate():
 if (EXP/'evaluation_started.json').exists():raise ValueError('Reserved check evaluation already started; do not silently rescore/tune')
 plan=json.loads((EXP/'evaluation_plan.json').read_text());assert sha(EXP/'plan.json')==plan['training_plan_sha256']
 for p,digest in plan['input_hashes'].items():assert sha(ROOT/p)==digest
 for d,r in plan['weights'].items():assert sha(ROOT/r['weight'])==r['sha256']
 (EXP/'evaluation_started.json').write_text(json.dumps(dict(status='started',evaluation_plan_sha256=sha(EXP/'evaluation_plan.json'))));OUT.mkdir();torch.set_num_threads(4)
 rows=[r for r in json.loads((SOURCE/'manifest.json').read_text())['rows'] if r['domain']=='merl' and r['split']=='reserved_check'];models={d:{'baseline':YOLO(str(BASELINES[d])),'candidate':YOLO(str(ROOT/plan['weights'][d]['weight']))} for d in ('merl','phone')}
 assert models['merl']['baseline'].names[1]=='handled_product';assert all(models[d]['candidate'].names=={0:'handled_product'} for d in models)
 merl={mode:merl_assess(model,rows,1 if mode=='baseline' else 0,mode) for mode,model in models['merl'].items()}
 b=merl['baseline'];c=merl['candidate'];merl_pass=development_gate(b['summary'],c['summary']) and c['summary']['small_matched']>=b['summary']['small_matched'] and c['summary']['negative_fp']<=b['summary']['negative_fp'] and all(development_gate(v,c['by_subject'][s],strict=False) for s,v in b['by_subject'].items())
 (EXP/'merl_report.json').write_text(json.dumps(dict(results=merl,passes_gate=merl_pass,default_changed=False,human_verified=False),indent=2));print('MERL',json.dumps({m:r['summary'] for m,r in merl.items()}),'gate',merl_pass,flush=True)
 runtime,regression=phone_rows();labels=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text());raw,windows=phone_raw(labels);phone={}
 for mode,model in models['phone'].items():
  phone[mode]=dict(runtime=phone_evaluate(model,runtime,OUT/f'phone_{mode}_runtime'),regression=phone_evaluate(model,regression,OUT/f'phone_{mode}_regression'),original50_fit=runtime_original(model,labels,raw,windows))
 expected={'runtime':(4,1,0),'regression':(5,0,0),'original50_fit':(64,1,5)}
 for panel,counts in expected.items():assert tuple(phone['baseline'][panel]['summary'][k] for k in ('tp','fp','fn'))==counts,'Unchanged phone baseline failed historical replay'
 b=phone['baseline'];c=phone['candidate'];phone_pass=all(development_gate(b[k]['summary'],c[k]['summary'],strict=False) for k in b) and any(development_gate(b[k]['summary'],c[k]['summary']) for k in ('runtime','regression'))
 report=dict(status='complete',merl=dict(results=merl,passes_gate=merl_pass),phone=dict(results=phone,passes_gate=phone_pass,scope='Related development only. Original50 fit is training evidence, not accuracy.'),default_changed=False,human_verified=False,independent_final_evaluation=False,class_scope='Product-only candidates; no hand/contact/action outputs')
 (EXP/'report.json').write_text(json.dumps(report,indent=2));print('PHONE',json.dumps({m:{k:v['summary'] for k,v in d.items()} for m,d in phone.items()}),'gate',phone_pass,flush=True)
 (EXP/'evaluation_complete.json').write_text(json.dumps(dict(status='complete',report_sha256=sha(EXP/'report.json'),new_merl_check_status='consumed_once_for_this_frozen_experiment'),indent=2))
if __name__=='__main__':freeze() if sys.argv[1]=='freeze' else evaluate()
