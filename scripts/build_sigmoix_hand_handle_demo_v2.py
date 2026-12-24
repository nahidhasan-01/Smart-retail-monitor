"""Build corrected presentation assets in staging only, after all gates pass."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

import build_sigmoix_test_demo_v1 as inference
import evaluate_sigmoix_test_demo_v1 as evaluation
import render_sigmoix_presentation_v1 as presentation
from product_nested_duplicates_v1 import suppress_nested_duplicates
from report_real_store_video_run import score
from run_real_store_videos import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/sigmoix_hand_handle_demo_v2'
STAGE=OUT/'site_assets'
EXPERIMENT=ROOT/'outputs/experiments/hand_handle_correction_v2'
TRAINED=ROOT/'outputs/experiments/hand_handle_correction_v1'


class CorrectedProductModel:
    def __init__(self,path):
        self.model=YOLO(str(path))
        self.names=self.model.names

    def predict(self,*args,**kwargs):
        results=self.model.predict(*args,**kwargs)
        for result in results:
            original=result.boxes.data
            raw=result.boxes.data.cpu().numpy()
            filtered=np.asarray(suppress_nested_duplicates(raw),dtype=np.float32).reshape(-1,6)
            tensor=torch.as_tensor(filtered,dtype=original.dtype,device=original.device)
            result.boxes=Boxes(tensor,result.orig_shape)
        return results


def main():
    if OUT.exists():
        raise ValueError('Refusing to overwrite a presentation run')
    report=json.loads((EXPERIMENT/'report.json').read_text())
    if not report['passes_gate']:
        raise ValueError('Cannot prepare replacement assets: correction gate failed')
    checkpoint=json.loads((TRAINED/'checkpoint.json').read_text())
    weight=ROOT/checkpoint['path']
    if sha(weight)!=checkpoint['sha256']:
        raise ValueError('Candidate checkpoint differs')
    original_refs=ROOT/'outputs/sigmoix_test_demo_v1/review/annotations.json'
    OUT.mkdir(parents=True)
    (OUT/'review').mkdir()
    (STAGE/'assets').mkdir(parents=True)
    (STAGE/'data').mkdir()
    shutil.copy2(original_refs,OUT/'review/annotations.json')
    shutil.copy2(ROOT/'outputs/sigmoix_test_demo_v1/review/0072.jpg',OUT/'review/0072.jpg')
    source=ROOT/'data/raw/Test.mp4'
    shutil.copy2(source,STAGE/'assets/test.mp4')
    inference.OUT=OUT
    inference.SITE=STAGE
    inference.WEIGHTS=dict(inference.WEIGHTS,held_product=weight)
    inference.YOLO=lambda path:CorrectedProductModel(path) if Path(path)==weight else YOLO(path)
    inference.main()
    run_plan=json.loads((OUT/'plan.json').read_text())
    run_plan.update(presentation_runner=str(Path(__file__).relative_to(ROOT)),
        presentation_runner_sha256=sha(Path(__file__)),
        postprocessing_module_sha256=sha(ROOT/'scripts/product_nested_duplicates_v1.py'),
        correction_report=str((EXPERIMENT/'report.json').relative_to(ROOT)),
        correction_report_sha256=sha(EXPERIMENT/'report.json'),
        scope='Corrected related-clip development presentation. Experimental basket; no independent accuracy, ownership, event or alert recognition.')
    (OUT/'plan.json').write_text(json.dumps(run_plan,indent=2))
    evaluation.OUT=OUT
    evaluation.SITE=STAGE
    evaluation.main()
    metrics=json.loads((OUT/'metrics.json').read_text())
    data=json.loads((OUT/'detections.json').read_text())
    refs=json.loads(original_refs.read_text())
    extra=json.loads((ROOT/'data/retail/hand_handle_correction_v1/correction_review.json').read_text())
    for r in extra['frames']:
        if r['role']=='development_check':
            refs['frames'].append(dict(frame=r['frame'],held_product=r['boxes'],
                held_product_review=r['status'],note=r['note'],
                person_review='not reviewed',shopping_basket_review='not reviewed'))
    refs['scope']='Person/basket: original ten frames. Held products: original ten plus four additional reviewed frames. Same-clip training was used; provisional development references, not independent or human verified.'
    scored=[]
    for r in refs['frames']:
        if r['held_product_review']!='accepted':
            continue
        pred=[(d['box'],d['confidence']) for d in data['frames'][r['frame']]['detections'] if d['class']=='held_product']
        scored.append(dict(frame=r['frame'],counts=score(r['held_product'],pred)))
    totals={k:sum(r['counts'][k] for r in scored) for k in ('tp','fp','fn')}
    expected=report['gates']['Test_combined']['candidate']
    if any(totals[k]!=expected[k] for k in totals):
        raise ValueError('Full presentation predictions differ from frozen correction evaluation')
    totals.update(precision=totals['tp']/(totals['tp']+totals['fp']) if totals['tp']+totals['fp'] else None,
        recall=totals['tp']/(totals['tp']+totals['fn']) if totals['tp']+totals['fn'] else None,
        reviewed_frames=len(scored),reference_instances=totals['tp']+totals['fn'],
        excluded_frames=len(refs['frames'])-len(scored))
    metrics['evaluation']['classes']['held_product']=totals
    metrics['evaluation']['scope']=refs['scope']
    metrics['evaluation']['held_product_excluded_frames']=[r['frame'] for r in refs['frames'] if r['held_product_review']=='uncertain']
    metrics['evaluation']['notes']+=' Correction training includes other frames from the supplied clip and historical phone recordings; these checks are consumed development evidence.'
    metrics['models']['held_product']['name']='Hand/handle correction + duplicate filter'
    metrics['models']['held_product']['experimental']=True
    metrics['models']['held_product']['postprocessing_note']='A fixed duplicate-fragment filter suppresses a much smaller, lower-confidence box almost entirely inside a stronger box of the same class. A real small product projected inside another box can also be suppressed; overlapping-item reliability needs separate evaluation.'
    metrics['annotation_sha256']=sha(original_refs)
    metrics['correction_report_sha256']=sha(EXPERIMENT/'report.json')
    (OUT/'review/annotations.json').write_text(json.dumps(refs,indent=2))
    metrics['annotation_sha256']=sha(OUT/'review/annotations.json')
    for target in (OUT/'metrics.json',STAGE/'data/metrics.json'):
        target.write_text(json.dumps(metrics,indent=2))
    shutil.copy2(OUT/'review/annotations.json',STAGE/'data/review-annotations.json')
    (OUT/'held_product_evaluation_rows.json').write_text(json.dumps(scored,indent=2))
    cap=cv2.VideoCapture(str(source));ok,first=cap.read();cap.release()
    if not ok or not cv2.imwrite(str(STAGE/'assets/poster.jpg'),first,[cv2.IMWRITE_JPEG_QUALITY,95]):
        raise ValueError('Could not prepare aligned frame0 poster')
    presentation.OUT=OUT
    presentation.SITE=STAGE
    presentation.main()
    first_two_seconds=sum(sum(d['class']=='held_product' for d in r['detections']) for r in data['frames'][:48])
    verification=dict(frames=len(data['frames']),sample_product_counts=totals,
        original_empty_hand_product_boxes=sum(sum(d['class']=='held_product' for d in r['detections']) for r in json.loads((ROOT/'outputs/sigmoix_test_demo_v1/detections.json').read_text())['frames'][:48]),
        corrected_first_two_seconds_product_boxes=first_two_seconds,
        source_sha256=sha(source),candidate_sha256=sha(weight),correction_gate_passed=True,
        staged_only=True,independent_accuracy=False,human_verified=False,
        note='First two seconds box count is an output diagnostic, not exhaustive ground-truth accuracy.')
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps(verification,indent=2))


if __name__=='__main__':
    main()
