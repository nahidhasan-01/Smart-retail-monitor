"""Score review proposals only against a separately supplied, complete human reference."""
import argparse,json,math
from pathlib import Path


def evaluate(prediction,reference):
    if prediction.get('source_sha256')!=reference.get('source_sha256'):raise ValueError('Source hashes differ')
    if reference.get('annotation_origin')!='human_entered' or not reference.get('complete_recording_reviewed') or not reference.get('reviewer_names'):
        return {'ready':False,'metrics':None,'reason':'A named human must review the complete recording and label missed events as well as proposals.','operational_alerts_validated':False}
    duration=reference.get('duration_seconds')
    if not isinstance(duration,(float,int)) or not math.isfinite(duration) or duration<=0:raise ValueError('Invalid reference duration')
    refs=reference.get('reviews',[])
    for row in refs:
        start,end=row.get('start_seconds'),row.get('end_seconds')
        if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in [start,end]) or not 0<=start<end<=duration:raise ValueError('Invalid reference interval')
    if any(r.get('verdict') in ('uncertain','occlusion') for r in refs):
        return {'ready':False,'metrics':None,'reason':'Uncertain/occluded intervals require adjudication before complete-event scoring.','operational_alerts_validated':False}
    truth=[r for r in refs if r.get('verdict')=='observed_bag_placement']
    proposals=[e for e in prediction.get('events',[]) if e.get('kind')=='possible_bag_placement']
    candidates=[]
    for i,p in enumerate(proposals):
        time=p['time_seconds']
        if not isinstance(time,(int,float)) or not math.isfinite(time) or not 0<=time<=duration:raise ValueError('Invalid proposal time')
        for j,r in enumerate(truth):
            if r['start_seconds']-2<=time<=r['end_seconds']+2:candidates.append((abs(time-(r['start_seconds']+r['end_seconds'])/2),i,j))
    used_predictions=set();used_references=set();matches=[]
    for distance,i,j in sorted(candidates):
        if i not in used_predictions and j not in used_references:
            used_predictions.add(i);used_references.add(j);matches.append({'prediction_id':proposals[i]['id'],'reference_index':j})
    tp=len(matches);fp=len(proposals)-tp;fn=len(truth)-tp
    return dict(ready=True,source_sha256=prediction['source_sha256'],matches=matches,timestamp_tolerance_seconds=2,
                metrics=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,false_review_proposals_per_hour=fp*3600/duration),
                independently_reviewed=reference.get('independently_reviewed',False),reserved_session=reference.get('reserved_session',False),
                operational_alerts_validated=False,note='Bag review proposals only. A valid reference file does not authenticate its reviewer or certify deployment performance. Pocket-region proposals are not pocket-placement alerts.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('predictions',type=Path);parser.add_argument('reference',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=evaluate(json.loads(args.predictions.read_text()),json.loads(args.reference.read_text()));args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
