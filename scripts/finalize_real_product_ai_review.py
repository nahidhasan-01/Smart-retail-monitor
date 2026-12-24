"""Build an explicitly AI-reviewed development dataset, without synthetic holdouts."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
from products import check_box

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT/'outputs/real_annotation_review'
DEST = ROOT/'data/retail/real_held_products_development'
REPORT = ROOT/'outputs/real_annotation_adjudication'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def validate(root):
    review=json.loads((root/'ai_review.json').read_text())
    rows=json.loads((root/'frames.json').read_text())
    if review['reviewer_kind']!='ai' or review['human_verified'] is not False:
        raise ValueError('AI review must not be represented as human verification')
    if len(review['rows'])!=40 or {r['index'] for r in review['rows']}!=set(range(40)):
        raise ValueError('All 40 source images require a review decision')
    if sha(DRAFT/'annotations.json')!=review['draft_sha256']:
        raise ValueError('Frozen original draft changed')
    expected={r['index'] for r in review['rows'] if r['ai_status']=='accepted'}
    decisions={r['index']:r for r in review['rows']}
    if len(rows)!=len(expected) or {r['index'] for r in rows}!=expected:
        raise ValueError('Uncertain frame entered development labels or accepted frame missing')
    seen=set();boxes=negatives=0
    for r in rows:
        decision=decisions[r['index']]
        if (r['source'],r['frame'],r['crop_xyxy']) != (decision['source'],decision['source_frame'],decision['crop_xyxy']):
            raise ValueError('Dataset provenance differs from AI review')
        adjudicated=[[(a+c)/960,(b+d)/960,(c-a)/480,(d-b)/480]
                     for a,b,c,d in decision['boxes_xyxy']]
        if r['boxes']!=adjudicated:
            raise ValueError('Dataset boxes differ from AI review')
        p=Path(r['image']);label=root/'labels/development'/(p.stem+'.txt')
        if len(p.parts)!=3 or p.parts[:2]!=('images','development') or p.name in seen:
            raise ValueError('Invalid or duplicate development image path')
        seen.add(p.name)
        if r['split']!='development' or r['group']!='unconfirmed_recording_session' or not r['ai_reviewed'] or r['human_verified']:
            raise ValueError('Invalid review or grouping metadata')
        im=cv2.imread(str(root/p))
        if im is None or im.shape[:2]!=(480,480) or sha(root/p)!=r['image_sha256']:
            raise ValueError('Corrupt or changed crop')
        original=DRAFT/r['parent_image']
        if sha(original)!=r['parent_image_sha256']:raise ValueError('Original image changed')
        parent=cv2.imread(str(original));a,b,c,d=r['crop_xyxy']
        if not (0<=a<c<=parent.shape[1] and 0<=b<d<=parent.shape[0]) or not (c-a==d-b==480):
            raise ValueError('Invalid original-frame crop')
        parsed=[]
        for line in label.read_text().splitlines():
            f=line.split()
            if len(f)!=5 or f[0]!='0':raise ValueError('Invalid class or label')
            box=list(map(float,f[1:]));check_box(box);parsed.append(box)
        if len(parsed)!=len(r['boxes']) or any(abs(x-y)>1e-9 for u,v in zip(parsed,r['boxes']) for x,y in zip(u,v)):
            raise ValueError('Label differs from adjudicated boxes')
        boxes+=len(parsed);negatives+=not parsed
    if {p.name for p in (root/'images/development').glob('*.jpg')}!=seen:
        raise ValueError('Unexpected image')
    if {p.stem for p in (root/'labels/development').glob('*.txt')}!={Path(n).stem for n in seen}:
        raise ValueError('Unexpected label')
    if (root/'data.yaml').exists() or any((root/'images'/s).exists() for s in ('val','test')):
        raise ValueError('No independent validation/test data is established')
    for s in review['sources']:
        if sha(ROOT/s['source'])!=s['sha256']:raise ValueError('Original video changed')
    return dict(images=len(rows),boxes=boxes,negative_crops=negatives,
                excluded=len(review['rows'])-len(rows),groups=1,split='development',
                ai_reviewed=True,human_verified=False,training_started=False,
                independent_evaluation_ready=False)


def build():
    if DEST.exists():raise ValueError('Refusing to overwrite existing AI-reviewed dataset')
    baseline=json.loads((DRAFT/'annotations.json').read_text())
    offsets=json.loads((DRAFT/'crop_coordinates.json').read_text())
    sources=json.loads((ROOT/'data/retail/real_products_pilot/sources.json').read_text())
    excluded={r['index'] for r in baseline['rows'] if r['excluded']}
    excluded.remove(30) # Context confirms one gold/red packet; blue/white material is stocked on shelf.
    excluded.add(6) # Pink box held status at the sampled frame remains ambiguous.
    (DEST/'images/development').mkdir(parents=True)
    (DEST/'labels/development').mkdir(parents=True)
    (REPORT/'overlays').mkdir(exist_ok=True)
    review_rows=[];rows=[];cards=[]
    for r in baseline['rows']:
        i=r['index'];a,b,c,d=offsets[i];image=DRAFT/r['image']
        if sha(image)!=r['image_sha256']:raise ValueError('Source image changed')
        raw=cv2.imread(str(image));crop=raw[b:d,a:c].copy()
        if crop.shape[:2]!=(480,480):raise ValueError('Invalid crop')
        pixel_boxes=[[x1-a,y1-b,x2-a,y2-b] for x1,y1,x2,y2 in r['boxes_xyxy']]
        note=r['ai_review_note']
        if i==6:note='Context shows pink box at shelf then lifting; sampled-frame held status unresolved. Excluded rather than treating the pink box as confirmed held.'
        if i==30:note='Neighboring frames show one gold/red packet in hand; blue/white material belongs to shelf. Accepted with one box.'
        decision=dict(index=i,source=r['source'],source_frame=r['frame'],
            crop_xyxy=offsets[i],coordinate_system='480x480 crop xyxy',
            ai_status='uncertain' if i in excluded else 'accepted',
            boxes_xyxy=pixel_boxes,correction_note=note,
            context_frames=[r['frame']+d for d in (-30,-15,0,15,30)] if r['excluded'] or i==6 else [r['frame']])
        review_rows.append(decision)
        if i not in excluded:
            normalized=[]
            for x1,y1,x2,y2 in pixel_boxes:
                box=[(x1+x2)/960,(y1+y2)/960,(x2-x1)/480,(y2-y1)/480]
                check_box(box);normalized.append(box)
            name=Path(r['image']).stem+'_hands.jpg';relative='images/development/'+name
            if not cv2.imwrite(str(DEST/relative),crop,[cv2.IMWRITE_JPEG_QUALITY,95]):raise OSError('Cannot write crop')
            (DEST/'labels/development'/(Path(name).stem+'.txt')).write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in box)+'\n' for box in normalized))
            rows.append(dict(index=i,image=relative,source=r['source'],frame=r['frame'],
                time_seconds=r['time_seconds'],timestamp_basis='nominal_fps_approximation',
                group='unconfirmed_recording_session',split='development',width=480,height=480,
                crop_xyxy=offsets[i],parent_image=r['image'],parent_image_sha256=r['image_sha256'],
                image_sha256=sha(DEST/relative),boxes=normalized,ai_reviewed=True,
                human_verified=False,reviewer='Codex',annotation_note=note))
        preview=crop.copy()
        for x1,y1,x2,y2 in pixel_boxes:cv2.rectangle(preview,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.imwrite(str(REPORT/f'overlays/{i:02}.jpg'),preview)
        status='EXCLUDED — uncertain' if i in excluded else 'Included — AI reviewed'
        cards.append(f'<article><h2>{i}: {html.escape(Path(r["source"]).name)} · {r["time_seconds"]:.1f}s</h2><p>{status}</p><img src="overlays/{i:02}.jpg" width="480" height="480"><p>{html.escape(note)}</p></article>')
    review=dict(schema_version=1,benchmark='real_held_products_development',
        reviewer_name='Codex',reviewer_kind='ai',review_pass=2,human_verified=False,
        draft_sha256=sha(DRAFT/'annotations.json'),class_names={'0':'held_product'},
        label_scope='Visible individually distinguishable products grasped/carried within the reviewed hand-area crop. Stocked shelf items excluded. Not complete generic product labels for original frames.',
        sources=sources,rows=review_rows)
    (DEST/'ai_review.json').write_text(json.dumps(review,indent=2)+'\n')
    (DEST/'frames.json').write_text(json.dumps(rows,indent=2)+'\n')
    summary=validate(DEST)
    summary['reason_no_holdout']='All five videos conservatively grouped into one development session; no confirmed independent evaluation recordings.'
    (DEST/'status.json').write_text(json.dumps(summary,indent=2)+'\n')
    export=ROOT/'data/raw/real_product_ai_review.json'
    if export.exists():raise ValueError('Refusing to overwrite existing AI review export')
    export.write_text(json.dumps(review,indent=2)+'\n')
    (REPORT/'status.json').write_text(json.dumps(summary,indent=2)+'\n')
    (REPORT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Real-store AI annotation review</title><style>body{font:16px system-ui;background:#18212b;color:#eee;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:20px}article{background:#253240;padding:16px}img{max-width:100%;height:auto}</style><h1>Real-store AI-reviewed development annotations</h1><p>27 included crops, 38 boxes, 13 exclusions. AI review only; no independent human verification. All five source videos remain one development group. This is a held-product crop pilot; no independent test accuracy is established.</p><main>'+''.join(cards)+'</main>')
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validate',action='store_true');a=p.parse_args()
    if a.validate:print(json.dumps(validate(DEST),indent=2))
    else:build()


if __name__=='__main__':main()
