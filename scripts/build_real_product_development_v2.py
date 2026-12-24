"""Combine reviewed real-store development crops; preserve prior datasets."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil

import cv2
from products import check_box
from finalize_real_product_ai_review import validate as validate_first, sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/retail/real_held_products_development'
DEST=ROOT/'data/retail/real_held_products_development_v2'
EXPANSION=ROOT/'outputs/real_product_expansion'
ANNOTATIONS=ROOT/'scripts/annotations/real_product_expansion_labels.json'


def normalized(pixel):
    result=[]
    for a,b,c,d in pixel:
        if not 0<=a<c<=480 or not 0<=b<d<=480:raise ValueError('Invalid crop box')
        box=[(a+c)/960,(b+d)/960,(c-a)/480,(d-b)/480];check_box(box);result.append(box)
    return result


def validate():
    rows=json.loads((DEST/'frames.json').read_text());review=json.loads((DEST/'review.json').read_text())
    if review['reviewer_kind']!='ai' or review['human_verified'] is not False:raise ValueError('Review provenance invalid')
    for name,digest in review['input_hashes'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Changed annotation input: {name}')
    expected={r['index']:r for r in review['decisions'] if not r['excluded']}
    if len(review['decisions'])!=80 or {r['index'] for r in review['decisions']}!=set(range(80)):raise ValueError('Incomplete review decisions')
    if len(rows)!=len(expected) or {r['index'] for r in rows}!=set(expected):raise ValueError('Retained/excluded membership differs')
    names=set();provenance=set();digests=set();boxes=negatives=0
    for r in rows:
        e=expected[r['index']]
        if r['boxes']!=e['boxes'] or (r['source'],r['frame'])!=(e['source'],e['frame']):raise ValueError('Review/label provenance differs')
        if r['group']!='unconfirmed_recording_session' or r['split']!='development' or not r['ai_reviewed'] or r['human_verified']:raise ValueError('Grouping/review status invalid')
        p=Path(r['image']);key=(r['source'],r['frame'])
        if p.parts[:2]!=('images','development') or len(p.parts)!=3 or p.name in names or key in provenance:raise ValueError('Duplicate or invalid sample')
        names.add(p.name);provenance.add(key)
        image=DEST/p;digest=sha(image)
        if digest!=r['image_sha256'] or digest in digests:raise ValueError('Changed or byte-identical crop')
        digests.add(digest);im=cv2.imread(str(image))
        if im is None or im.shape[:2]!=(480,480):raise ValueError('Unreadable crop')
        if sha(ROOT/r['parent_image_project_path'])!=r['parent_image_sha256']:raise ValueError('Changed source frame')
        original=cv2.imread(str(ROOT/r['parent_image_project_path']));a,b,c,d=r['crop_xyxy']
        if not 0<=a<c<=original.shape[1] or not 0<=b<d<=original.shape[0] or c-a!=480 or d-b!=480:raise ValueError('Invalid source crop')
        parsed=[]
        for line in (DEST/'labels/development'/(p.stem+'.txt')).read_text().splitlines():
            f=line.split()
            if len(f)!=5 or f[0]!='0':raise ValueError('Invalid label class')
            box=list(map(float,f[1:]));check_box(box);parsed.append(box)
        if len(parsed)!=len(r['boxes']) or any(abs(a-b)>1e-9 for x,y in zip(parsed,r['boxes']) for a,b in zip(x,y)):raise ValueError('YOLO labels differ from reviewed boxes')
        boxes+=len(parsed);negatives+=not parsed
    if {p.name for p in (DEST/'images/development').glob('*.jpg')}!=names:raise ValueError('Unexpected image')
    if {p.stem for p in (DEST/'labels/development').glob('*.txt')}!={Path(n).stem for n in names}:raise ValueError('Unexpected label')
    for source in review['sources']:
        if sha(ROOT/source['source'])!=source['sha256']:raise ValueError('Original video changed')
    if (DEST/'data.yaml').exists() or any((DEST/'images'/s).exists() for s in ('train','val','test')):raise ValueError('No independent splits are established')
    return dict(images=len(rows),boxes=boxes,negative_crops=negatives,excluded_candidates=80-len(rows),
        total_candidates_reviewed=80,new_images=len(rows)-27,development_groups=1,
        class_names={'0':'held_product'},ai_reviewed=True,human_verified=False,
        training_started=False,independent_validation_test_ready=False)


def build():
    validate_first(BASE)
    if DEST.exists():raise ValueError('Refusing to overwrite v2 dataset')
    candidates=json.loads((EXPANSION/'candidates.json').read_text());coords=json.loads((EXPANSION/'crop_coordinates.json').read_text())
    labels=json.loads(ANNOTATIONS.read_text())['rows']
    if len(candidates)!=40 or [r['index'] for r in labels]!=list(range(40)):raise ValueError('Expansion review incomplete')
    (DEST/'images/development').mkdir(parents=True);(DEST/'labels/development').mkdir(parents=True)
    rows=[];decisions=[];cards=[]
    previous=json.loads((BASE/'ai_review.json').read_text())
    base_rows=json.loads((BASE/'frames.json').read_text());base_by_index={r['index']:r for r in base_rows}
    for old in previous['rows']:
        i=old['index'];included=i in base_by_index
        decisions.append(dict(index=i,batch='initial',source=old['source'],frame=old['source_frame'],excluded=not included,
            boxes=base_by_index[i]['boxes'] if included else [],note=old['correction_note']))
    for old in base_rows:
        r=dict(old);r['parent_image_project_path']='outputs/real_annotation_review/'+old['parent_image']
        r['batch']='initial';rows.append(r)
        shutil.copy2(BASE/r['image'],DEST/r['image'])
        name=Path(r['image']).stem+'.txt';shutil.copy2(BASE/'labels/development'/name,DEST/'labels/development'/name)
    for candidate,entry,offset in zip(candidates,labels,coords):
        i=entry['index'];boxes=normalized(entry['boxes']);decisions.append(dict(index=40+i,batch='expansion',source=candidate['source'],frame=candidate['frame'],excluded=entry['excluded'],boxes=boxes,note=entry['note']))
        im=cv2.imread(str(EXPANSION/f'details/{i:02}.jpg'));overlay=im.copy()
        for a,b,c,d in entry['boxes']:cv2.rectangle(overlay,(a,b),(c,d),(0,255,0),2)
        cv2.imwrite(str(EXPANSION/f'overlays/{i:02}.jpg'),overlay)
        status='Excluded: uncertain' if entry['excluded'] else 'Included: AI reviewed'
        cards.append(f'<article><h2>{i}: {html.escape(Path(candidate["source"]).name)} · {candidate["time_seconds"]:.1f}s</h2><p>{status}</p><img src="overlays/{i:02}.jpg" width="480" height="480"><p>{html.escape(entry["note"])}</p></article>')
        if entry['excluded']:continue
        name=Path(candidate['raw_image']).stem+'_hands.jpg';image='images/development/'+name
        shutil.copy2(EXPANSION/f'details/{i:02}.jpg',DEST/image)
        (DEST/'labels/development'/(Path(name).stem+'.txt')).write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in b)+'\n' for b in boxes))
        rows.append(dict(index=40+i,batch='expansion',image=image,source=candidate['source'],frame=candidate['frame'],
            time_seconds=candidate['time_seconds'],timestamp_basis=candidate['timestamp_basis'],decoder_time_seconds=candidate['decoder_time_seconds'],
            width=480,height=480,crop_xyxy=offset,group='unconfirmed_recording_session',split='development',
            parent_image_project_path='outputs/real_product_expansion/'+candidate['raw_image'],
            parent_image_sha256=sha(EXPANSION/candidate['raw_image']),image_sha256=sha(DEST/image),boxes=boxes,
            ai_reviewed=True,human_verified=False,reviewer='Codex',annotation_note=entry['note']))
    input_paths=[BASE/'frames.json',BASE/'ai_review.json',ANNOTATIONS,EXPANSION/'candidates.json',EXPANSION/'crop_coordinates.json']
    review=dict(schema_version=1,reviewer='Codex',reviewer_kind='ai',human_verified=False,
        class_names={'0':'held_product'},decisions=decisions,sources=previous['sources'],
        input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in input_paths},
        policy='Visible held/grasped products in manually reviewed 480x480 hand-area crops. Stocked shelf products excluded; ambiguous counts excluded. All recordings grouped together for development.')
    (DEST/'frames.json').write_text(json.dumps(rows,indent=2)+'\n');(DEST/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    summary=validate();(DEST/'status.json').write_text(json.dumps(summary,indent=2)+'\n');(EXPANSION/'status.json').write_text(json.dumps(summary,indent=2)+'\n')
    title=f"{summary['new_images']} added crops; {summary['images']} total development crops, {summary['boxes']} boxes"
    (EXPANSION/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Real-store annotation expansion</title><style>body{font:16px system-ui;background:#18212b;color:#eee;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:20px}article{background:#253240;padding:16px}img{max-width:100%;height:auto}</style><h1>'+title+'</h1><p>40 additional candidates visually reviewed. AI annotations, no independent human verification. Related footage stays in development; no evaluation accuracy established.</p><main>'+''.join(cards)+'</main>')
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validate',action='store_true');a=p.parse_args()
    if a.validate:print(json.dumps(validate(),indent=2))
    else:build()


if __name__=='__main__':main()
