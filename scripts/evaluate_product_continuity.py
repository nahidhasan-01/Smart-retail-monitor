"""Frozen target-continuity and association regression comparison; no new detections."""
import json
from pathlib import Path
from collections import defaultdict
from run_real_store_videos import ROOT,sha
from associate_real_products import read_detections
from merl_association_hybrid import HybridAssociator
from product_continuity import ProductContinuity,SETTINGS
from review_merl_association_followup import relationship_match,relationship_counts
from evaluate_merl_association_v3 import summarize
REVIEW=ROOT/'outputs/merl_product_continuity_review_v1'
OUT=ROOT/'outputs/merl_product_continuity_v1'
SOURCE=ROOT/'outputs/merl_person_association_v2'

def summarize_tracking(rows):
 total=dict(reviewed_target_frames=len(rows),matched_detection_frames=sum(r['detected'] for r in rows),confirmed_identity_frames=sum(r['identity'] is not None for r in rows),correct_association_frames=sum(r['correct_link'] for r in rows),fragments=0,extra_fragments=0,identity_changes=0)
 by_sequence=defaultdict(list)
 for r in rows:by_sequence[r['sequence']].append(r)
 for records in by_sequence.values():
  fragments=0;last=None;last_frame=-2;last_confirmed=None
  for r in sorted(records,key=lambda x:x['frame']):
   identifier=r['identity']
   if identifier is not None:
    if identifier!=last or r['frame']!=last_frame+1:fragments+=1
    if last_confirmed is not None and identifier!=last_confirmed:total['identity_changes']+=1
    last_confirmed=identifier
   last=identifier;last_frame=r['frame']
  total['fragments']+=fragments;total['extra_fragments']+=max(0,fragments-1)
 total['unidentified_matched_frames']=total['matched_detection_frames']-total['confirmed_identity_frames'];total['false_merge_rate']=None
 return total

def main():
 if OUT.exists():raise ValueError('Refusing to overwrite continuity experiment')
 OUT.mkdir();dense_labels=json.loads((ROOT/'scripts/annotations/merl_product_continuity_v1.json').read_text());prior=json.loads((ROOT/'scripts/annotations/merl_association_v3.json').read_text());infos=json.loads((SOURCE/'detections/summary.json').read_text())['summaries'];dense_by_source=defaultdict(dict);prior_by_source=defaultdict(dict)
 for r in dense_labels['rows']:
  if sha(REVIEW/r['image'])!=r['image_sha256']:raise ValueError('Raw image changed')
  if r['status']=='reviewed':dense_by_source[r['source']][r['frame']]=r
 for r in prior['rows']:
  if r['status']=='reviewed':prior_by_source[r['source']][r['frame']]=r
 plan=dict(settings=SETTINGS,dense_annotation_sha256=sha(ROOT/'scripts/annotations/merl_product_continuity_v1.json'),keyframe_sha256=sha(ROOT/'scripts/annotations/merl_continuity_keyframes_v1.json'),prior_annotation_sha256=sha(ROOT/'scripts/annotations/merl_association_v3.json'),matching_code_sha256=sha(ROOT/'scripts/review_merl_association_followup.py'),continuity_code_sha256=sha(ROOT/'scripts/product_continuity.py'),association_code_sha256=sha(ROOT/'scripts/merl_association_hybrid.py'),input_hashes={Path(s['source']).stem:sha(SOURCE/'detections'/Path(s['source']).stem/'detections.csv') for s in infos},criteria='In development and check partitions, confirmed identity coverage and correct associations must not decrease, extra fragments and identity changes must not increase; at least one of those measures improves in each partition. Each dense window identity coverage must not decrease. On prior reviewed relationship frames, correct links must not decrease and wrong/unresolved/unmatched-product links must not increase.',scope='Failure-focused AI-reviewed single-target continuity windows. Subject32 development;33/34 checks, all previously seen same-camera development subjects. Dense labels target one item per window, not exhaustive scene boxes; unlabelled other items cannot be counted as false products. No independent/human accuracy or multi-item crossing claim.',matching='Unchanged prior relationship matcher: IoU0.5 first, then unique partial box with center inside GT and >=60% prediction coverage. No matching/label changes after candidate evaluation.',identity_namespaces='Original raw track IDs unchanged. New confirmed continuity IDs are local per video; separate from raw IDs and person IDs. No predicted detections through gaps or occlusion. No long-gap re-identification.')
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));results={};all_dense={};all_tracks={}
 stored=json.loads((ROOT/'outputs/merl_association_review_v3/followup/dense_links.json').read_text())['hybrid']
 for mode in ['baseline','candidate']:
  tracking=[];regression=[];all_dense[mode]={};all_tracks[mode]={}
  for s in infos:
   stem=Path(s['source']).stem;frames=read_detections(SOURCE/'detections'/stem/'detections.csv',s['frames_processed'],920,680);engine=HybridAssociator();continuity=ProductContinuity();export=[];track_rows=[]
   for frame in range(s['frames_processed']):
    current=frames[frame];products=current['held_product']
    if mode=='candidate':
     identities=continuity.step(frame,products)
     for key in continuity.reset_ids:engine.state.pop(key,None)
     adapted=[dict(p,track_id=r['continuity_id']) for p,r in zip(products,identities)]
    else:identities=[dict(product_index=i,raw_product_track_id=p['track_id'],continuity_id=p['track_id'],continuity_status='source_raw_id' if p['track_id'] is not None else 'unconfirmed_source_id') for i,p in enumerate(products)];adapted=products
    links=engine.step(frame,adapted,current['person']);export.extend(dict(frame=frame,**r) for r in links);track_rows.extend(dict(frame=frame,detection_row=p['detection_row'],**r) for p,r in zip(products,identities))
    if frame in dense_by_source[s['source']]:
     label=dense_by_source[s['source']][frame];matched=relationship_match(products,label['products']);index=next((i for i,j in matched.items() if j==0),None);counts=relationship_counts(label,current,links);tracking.append(dict(sequence=label['sequence'],role=label['role'],frame=frame,detected=index is not None,identity=identities[index]['continuity_id'] if index is not None else None,raw_id=products[index]['track_id'] if index is not None else None,correct_link=counts['correct_links']==1))
    if frame in prior_by_source[s['source']]:
     label=prior_by_source[s['source']][frame];regression.append(dict(index=label['index'],role=label['role'],sequence=label['sequence'],counts=relationship_counts(label,current,links)))
   if mode=='baseline':
    old=stored[stem]
    if len(old)!=len(export) or any((r['frame'],r['linked_person_id'],r['status'])!=(v['frame'],v['linked_person_id'],v['status']) for r,v in zip(export,old)):raise ValueError('Baseline replay differs')
   all_dense[mode][stem]=export;all_tracks[mode][stem]=track_rows
  results[mode]=dict(tracking={role:summarize_tracking([r for r in tracking if r['role']==role]) for role in ['development','check']},by_window={key:summarize_tracking([r for r in tracking if r['sequence']==key]) for key in sorted({r['sequence'] for r in tracking})},prior_relationship={role:summarize([r for r in regression if r['role']==role]) for role in ['development','check']},tracking_rows=tracking,regression_rows=regression)
 passed=True
 for role in ['development','check']:
  b=results['baseline']['tracking'][role];c=results['candidate']['tracking'][role];passed &= c['confirmed_identity_frames']>=b['confirmed_identity_frames'] and c['correct_association_frames']>=b['correct_association_frames'] and c['extra_fragments']<=b['extra_fragments'] and c['identity_changes']<=b['identity_changes'] and (c['confirmed_identity_frames']>b['confirmed_identity_frames'] or c['correct_association_frames']>b['correct_association_frames'] or c['extra_fragments']<b['extra_fragments'] or c['identity_changes']<b['identity_changes'])
  b=results['baseline']['prior_relationship'][role];c=results['candidate']['prior_relationship'][role];passed &= c['correct_links']>=b['correct_links'] and all(c[k]<=b[k] for k in ['wrong_actor_links','unresolved_actor_links','unmatched_product_links'])
 for key in results['baseline']['by_window']:passed &= results['candidate']['by_window'][key]['confirmed_identity_frames']>=results['baseline']['by_window'][key]['confirmed_identity_frames']
 report=dict(status='complete',results=results,passes_development_gate=bool(passed),reviewed_dense_frames=115,uncertain_dense_frames=8,independent_evaluation=False,human_verified=False,default_changed=False)
 (OUT/'evaluation.json').write_text(json.dumps(report,indent=2));(OUT/'dense_links.json').write_text(json.dumps(all_dense));(OUT/'continuity_rows.json').write_text(json.dumps(all_tracks))
 print(json.dumps({mode:dict(tracking=v['tracking'],prior_relationship=v['prior_relationship']) for mode,v in results.items()},indent=2));print('Gate:',passed,flush=True)
if __name__=='__main__':main()
