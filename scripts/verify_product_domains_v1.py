"""Replay frozen training labels, split lineage, scores, gates and complete videos."""
import json,cv2,math,re,csv
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from report_real_store_video_run import score,total_scores
from finalize_merl_fullframe_v1 import matched_indices
from train_product_domains_v1 import EXP,DATA,SOURCE,BASELINES
from merl_crop_training_v1 import crop_labels
from product_domain_inference_v1 import development_gate
from evaluate_product_domains_v1 import OUT,phone_rows

def main():
 plan=json.loads((EXP/'plan.json').read_text());ep=json.loads((EXP/'evaluation_plan.json').read_text());report=json.loads((EXP/'report.json').read_text());manifest=json.loads((DATA/'manifest.json').read_text())['rows'];parents=json.loads((SOURCE/'manifest.json').read_text())['rows'];lookup={r['image']:r for r in parents};reservation=json.loads((ROOT/'outputs/detector_data_expansion_v1/reservation.json').read_text())
 for p,digest in {**plan['input_hashes'],**plan['code_hashes'],**ep['input_hashes']}.items():assert sha(ROOT/p)==digest,p
 assert sha(EXP/'plan.json')==ep['training_plan_sha256'];assert sha(SOURCE/'manifest.json')==plan['source_manifest_sha256'];assert sha(ROOT/'outputs/detector_data_expansion_v1/reservation.json')==plan['reservation_sha256']
 for p,digest in reservation['input_hashes'].items():assert sha(ROOT/p)==digest,p
 for p,digest in reservation['source_hashes'].items():assert sha(ROOT/p)==digest,p
 train_subjects=set();phone_frames=set();counts=defaultdict(int)
 for r in manifest:
  parent=lookup[r['parent']];assert parent['split']=='train';assert sha(ROOT/r['parent'])==r['parent_sha256'];im=cv2.imread(str(ROOT/r['parent']));h,w=im.shape[:2];labels=crop_labels(dict(hands=[],products=parent['products']),r['window']);assert labels is not None;assert [box for _,box in labels]==r['products']
  x,y,z,t=r['window'];pic=cv2.imread(str(ROOT/r['image']));assert pic.shape[:2]==(t-y,z-x)
  if r['domain']=='merl':
   train_subjects.add(r['subject']);ok,encoded=cv2.imencode('.jpg',im[y:t,x:z]);assert ok and encoded.tobytes()==(ROOT/r['image']).read_bytes()
  else:phone_frames.add((r['source'],r['frame']));assert (ROOT/r['image']).read_bytes()==(ROOT/r['parent']).read_bytes()
  lines=(ROOT/r['label']).read_text().splitlines();assert len(lines)==len(r['products'])
  for line,(a,b,c,d) in zip(lines,r['products']):
   v=list(map(float,line.split()));expected=[0,(a+c)/2/(z-x),(b+d)/2/(t-y),(c-a)/(z-x),(d-b)/(t-y)];assert len(v)==5 and all(math.isfinite(q) for q in v) and max(abs(a-b) for a,b in zip(v,expected))<1e-8
  counts[r['domain']]+=1
 checks=[r for r in parents if r['domain']=='merl' and r['split']=='reserved_check'];assert not train_subjects&{r['subject'] for r in checks};assert not train_subjects&{str(s) for s in range(35,42)}
 for domain in ('merl','phone'):
  checkpoint=ep['weights'][domain];assert sha(ROOT/checkpoint['weight'])==checkpoint['sha256'];assert sha(BASELINES[domain])==plan['baselines'][domain]['sha256'];model=YOLO(str(ROOT/checkpoint['weight']));assert model.names=={0:'handled_product'}
  with (EXP/domain/'training/results.csv').open() as f:epochs=list(csv.DictReader(f))
  assert len(epochs)==20;assert [int(float(next(v for k,v in row.items() if k.strip()=='epoch'))) for row in epochs]==list(range(1,21))
  yaml=(DATA/domain/'fit_only.yaml').read_text();assert 'val: images/train' in yaml and 'reserved_check' not in yaml
 audit=json.loads((EXP/'class_transfer_audit.json').read_text());assert audit['status']=='verified' and len(audit['classification_tensors_verified'])==6
 for p,digest in audit['library_source_hashes'].items():assert sha(Path(p))==digest
 replay=json.loads((EXP/'adapter_replay.json').read_text());assert replay['status']=='passed' and (replay['summary']['tp'],replay['summary']['fp'],replay['summary']['fn'])==(5,5,2)
 # Recompute complete product matching and every subgroup without new model calls.
 gt={(r['subject'],r['frame']):r for r in checks};merl=report['merl']['results']
 for mode,results in merl.items():
  seen=set()
  for r in results['rows']:
   key=(r['subject'],r['frame']);assert key not in seen;seen.add(key);truth=gt[key]['products'];pred=[(p['box'],p['confidence']) for p in r['details']['candidate']];assert r['targets']==truth and score(truth,pred)==r['counts'];assert score(truth,[(p['box'],p['confidence']) for p in r['details']['full']])==r['full_counts'];small={i for i,(a,b,c,d) in enumerate(truth) if (c-a)*(d-b)<=1600};assert r['small']==dict(targets=len(small),matched=len(small&matched_indices(truth,pred)))
   assert r['negative_fp']==(r['counts']['fp'] if not truth else 0)
  assert seen==set(gt);total=total_scores(results['rows'],'counts');assert all(total[k]==results['summary'][k] for k in total);assert results['summary']['small_matched']==sum(r['small']['matched'] for r in results['rows']);assert results['summary']['small_targets']==19;assert results['summary']['negative_fp']==sum(r['negative_fp'] for r in results['rows'])
  for s,metrics in results['by_subject'].items():
   subset=[r for r in results['rows'] if r['subject']==s];v=total_scores(subset,'counts');assert all(v[k]==metrics[k] for k in v)
 b=merl['baseline'];c=merl['candidate'];gate=development_gate(b['summary'],c['summary']) and c['summary']['small_matched']>=b['summary']['small_matched'] and c['summary']['negative_fp']<=b['summary']['negative_fp'] and all(development_gate(v,c['by_subject'][s],strict=False) for s,v in b['by_subject'].items());assert gate==report['merl']['passes_gate']
 runtime,regression=phone_rows();assert not phone_frames&{(r['source'],r['frame']) for r in runtime+regression};phone=report['phone']['results']
 for mode,panels in phone.items():
  for name,rows in [('runtime',runtime),('regression',regression)]:
   refs={r['index']:r['pixel_boxes'] for r in rows}
   for r in panels[name]['rows']:assert score(refs[r['index']],r['predictions'])==r['counts']
  for name,result in panels.items():assert total_scores(result['rows'],'counts')==result['summary']
 b=phone['baseline'];c=phone['candidate'];gate=all(development_gate(b[k]['summary'],c[k]['summary'],strict=False) for k in b) and any(development_gate(b[k]['summary'],c[k]['summary']) for k in ('runtime','regression'));assert gate==report['phone']['passes_gate']
 # Completely decode every side-by-side video and validate exported frame coverage and bounds.
 render=json.loads((EXP/'render_report.json').read_text());rp=json.loads((EXP/'render_plan.json').read_text());assert sha(ROOT/'scripts/render_product_domains_v1.py')==rp['runner_sha256'];assert sha(ROOT/'scripts/product_domain_inference_v1.py')==rp['inference_sha256'];assert sha(EXP/'evaluation_plan.json')==rp['evaluation_plan_sha256'];frames=0
 assert rp['requested_windows']==plan['clip_windows']
 first=json.loads((EXP/'render_attempt_1_plan.json').read_text());assert sha(EXP/'render_attempt_1_source.py')==first['runner_sha256']
 assert rp['window_adjustments']==[dict(source='IMG_1471',requested_last=1625,actual_last=1596,reason='Requested diagnostic window exceeds previously verified decoded source end')]
 for p,digest in rp['source_hashes'].items():assert sha(ROOT/p)==digest
 for clip in render['clips']:
  p=OUT/clip['file'];assert sha(p)==clip['sha256'];cap=cv2.VideoCapture(str(p));n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   assert im.shape[:2]==(clip['height'],clip['width']);n+=1
  cap.release();assert n==clip['frames']==clip['last_frame']-clip['first_frame']+1;frames+=n
  stem=Path(clip['source']).stem.split('_')[0] if clip['domain']=='merl' else Path(clip['source']).stem;rows=json.loads((OUT/f'{clip["domain"]}_{stem}_detections.json').read_text());assert {(r['frame'],r['mode']) for r in rows}=={(f,m) for f in range(clip['first_frame'],clip['last_frame']+1) for m in ('baseline','candidate')};assert len(rows)==2*n
  for r in rows:
   for p in r['predictions']:
    a,b,c,d=p['box'];assert all(math.isfinite(v) for v in [a,b,c,d,p['confidence']]);assert 0<=a<c<=clip['width']/2 and 0<=b<d<=clip['height'];assert p['class_id']==1 and 0<=p['confidence']<=1
 assert frames==render['frames']==sum(hi-lo+1 for domain in rp['windows'].values() for lo,hi in domain.values())
 assert 'Ran 135 tests' in (EXP/'tests.log').read_text() and 'OK' in (EXP/'tests.log').read_text()
 assert json.loads((EXP/'evaluation_complete.json').read_text())['report_sha256']==sha(EXP/'report.json')
 result=dict(status='passed',training_images=dict(counts),reserved_merl_images=len(gt),reserved_merl_status='consumed_once_for_frozen_experiment',verified_video_frames=frames,tests_passed=135,single_product_class_verified=True,baseline_weights_preserved=True,default_changed=False,human_verified=False,scope='Data/model/output integrity and score/gate replay, not independent human accuracy.')
 (EXP/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
