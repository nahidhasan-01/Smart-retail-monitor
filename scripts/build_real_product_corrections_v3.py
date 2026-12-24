"""Build reviewed correction data with a locked, related-footage regression panel."""
import json
from pathlib import Path
import shutil
import cv2
from build_real_product_development_v2 import ROOT, DEST as BASE, validate as validate_base, normalized
from finalize_real_product_ai_review import sha

DEST=ROOT/'data/retail/real_held_products_development_v3'
PANEL=ROOT/'outputs/real_product_corrections'
LABELS=ROOT/'scripts/annotations/real_product_corrections.json'


def main():
    validate_base()
    if DEST.exists():raise ValueError('Refusing to overwrite V3')
    candidates=json.loads((PANEL/'candidates.json').read_text());annotations=json.loads(LABELS.read_text())['rows']
    if len(candidates)!=47 or [r['index'] for r in annotations]!=list(range(47)):raise ValueError('Incomplete review')
    shutil.copytree(BASE/'images',DEST/'images');shutil.copytree(BASE/'labels',DEST/'labels')
    (DEST/'regression/images').mkdir(parents=True);(DEST/'regression/labels').mkdir()
    rows=json.loads((BASE/'frames.json').read_text());regression=[];decisions=[]
    for c,a in zip(candidates,annotations):
        im=PANEL/c['image'];original=PANEL/c['raw_image'];boxes=normalized(a['boxes'])
        x1,y1,x2,y2=c['crop_xyxy'];raw=cv2.imread(str(original))
        if raw is None or not 0<=x1<x2<=raw.shape[1] or not 0<=y1<y2<=raw.shape[0]:raise ValueError('Invalid source crop')
        image=cv2.imread(str(im))
        if image is None or image.shape[:2]!=(480,480):raise ValueError('Invalid saved crop')
        decision=dict(**c,boxes=boxes,excluded=a['excluded'],note=a['note'],image_sha256=sha(im),parent_image_sha256=sha(original));decisions.append(decision)
        overlay=image.copy()
        for b1,b2,b3,b4 in a['boxes']:cv2.rectangle(overlay,(b1,b2),(b3,b4),(0,255,0),2)
        cv2.imwrite(str(PANEL/f"overlays/{c['index']:02}.jpg"),overlay)
        if a['excluded']:continue
        name=f"{Path(c['source']).stem}_f{c['frame']:06d}_correction_{c['index']:02}.jpg"
        prefix='images/development' if c['role']=='correction' else 'regression/images'
        labelprefix='labels/development' if c['role']=='correction' else 'regression/labels'
        relative=prefix+'/'+name;shutil.copy2(im,DEST/relative)
        (DEST/labelprefix/(Path(name).stem+'.txt')).write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in b)+'\n' for b in boxes))
        r=dict(index=80+c['index'],batch='corrections_v3',image=relative,source=c['source'],frame=c['frame'],
            width=480,height=480,crop_xyxy=c['crop_xyxy'],original_crop_dimensions=[x2-x1,y2-y1],resize_to=[480,480],
            time_seconds=c['time_seconds_approx'],timestamp_basis='nominal_fps_approximation',
            group='unconfirmed_recording_session',split='development' if c['role']=='correction' else 'development_regression',
            parent_image_project_path=str(original.relative_to(ROOT)),parent_image_sha256=sha(original),image_sha256=sha(DEST/relative),
            boxes=boxes,ai_reviewed=True,human_verified=False,reviewer='Codex',annotation_note=a['note'])
        (rows if c['role']=='correction' else regression).append(r)
    # Regression images are not added to training; source recordings still overlap.
    train_keys={(r['source'],r['frame']) for r in rows};reg_keys={(r['source'],r['frame']) for r in regression}
    if train_keys&reg_keys:raise ValueError('Exact regression frames entered training')
    digests=[r['image_sha256'] for r in rows]
    if len(set(digests))!=len(digests):raise ValueError('Byte-identical training crop duplicated')
    if set(digests)&{r['image_sha256'] for r in regression}:raise ValueError('Duplicate regression image in training')
    (DEST/'frames.json').write_text(json.dumps(rows,indent=2)+'\n');(DEST/'regression/frames.json').write_text(json.dumps(regression,indent=2)+'\n')
    (DEST/'correction_review.json').write_text(json.dumps(dict(reviewer_kind='ai',human_verified=False,decisions=decisions,
        regression_scope='Related-footage development regression panel, not independent validation/test. Exact regression frames excluded from training, but nearby frames and same sessions are present.'),indent=2)+'\n')
    summary=dict(images=len(rows),boxes=sum(len(r['boxes']) for r in rows),negative_crops=sum(not r['boxes'] for r in rows),
        added_corrections=len(rows)-50,regression_crops=len(regression),regression_targets=sum(len(r['boxes']) for r in regression),
        excluded_correction_candidates=sum(r['excluded'] for r in decisions),groups=1,human_verified=False,independent_evaluation=False)
    (DEST/'status.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
