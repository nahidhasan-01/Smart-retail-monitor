"""Package visually drafted held-item boxes for independent review, without training."""
import hashlib
import json
from pathlib import Path
import shutil
import cv2
from build_human_review import TEMPLATE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/real_annotation_review'


def main():
    source = ROOT / 'data/retail/real_products_pilot'
    frames = json.loads((source/'frames.json').read_text())
    entries = json.loads((ROOT/'scripts/annotations/real_held_products.json').read_text())['rows']
    offsets = json.loads((OUT/'crop_coordinates.json').read_text())
    if len(entries) != 40 or [e['index'] for e in entries] != list(range(40)):
        raise ValueError('All 40 images require an annotation entry')
    (OUT/'images').mkdir(exist_ok=True)
    rows=[]
    for r,e,offset in zip(frames, entries, offsets):
        boxes=[]
        for a,b,c,d in e['boxes']:
            if not 0<=a<c<=480 or not 0<=b<d<=480:
                raise ValueError('Invalid detail-crop box')
            boxes.append([a+offset[0], b+offset[1], c+offset[0], d+offset[1]])
        name=Path(r['image']).name
        shutil.copy2(source/r['image'],OUT/'images'/name)
        im=cv2.imread(str(OUT/'images'/name))
        if im is None or im.shape[:2]!=(1080,1920):
            raise ValueError('Unexpected source image')
        for a,b,c,d in boxes:
            cv2.rectangle(im,(a,b),(c,d),(0,255,0),3)
        cv2.putText(im,f"AI draft {e['index']} - {'UNCERTAIN' if e.get('exclude') else 'needs human review'}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)
        cv2.imwrite(str(OUT/f"overlay_{e['index']:02}.jpg"),im)
        rows.append(dict(index=e['index'],source=r['source'],frame=r['frame'],
            group=r['group'],split='pending',time_seconds=r['time_seconds'],
            image='images/'+name,width=1920,height=1080,
            image_sha256=hashlib.sha256((OUT/'images'/name).read_bytes()).hexdigest(),
            boxes_xyxy=boxes,excluded=e.get('exclude',False),
            ai_review_note=e['note'],human_status='pending',
            annotation_method='Codex visual drafting from raw image and detail crop; no model predictions'))
    data=dict(schema_version=1,benchmark='real_held_products_pilot',class_name='held_product',
        scope='Drafts focus on the main shopper. Human reviewer must inspect every person in each full frame. Stocked shelf products are outside held_product scope.',
        human_verified=False,training_ready=False,rows=rows)
    annotation=OUT/'annotations.json'
    content=json.dumps(data,indent=2)+'\n'
    if annotation.exists() and annotation.read_text()!=content:
        raise ValueError('Preserve the frozen draft; use a new output directory for revised annotations')
    annotation.write_text(content)
    digest=hashlib.sha256(annotation.read_bytes()).hexdigest()
    page=TEMPLATE.replace('920','1920').replace('350','1080')
    page=page.replace('Independent product annotation review','Real-store held-product annotation review')
    page=page.replace('Independent product review','Real-store held-product review')
    page=page.replace('aisle_multisession_review','real_held_products_pilot')
    page=page.replace('sigmoix-human-review-v1','sigmoix-real-held-review-'+digest[:12])
    page=page.replace('human_review_draft.json','real_product_human_review.json')
    page=page.replace('visible product extents','visible held-product extents')
    page=page.replace('product box','held-product box')
    page=page.replace('920 × 350 aisle crop','1920 × 1080 original image')
    page=page.replace('1920 × 1080 aisle crop','1920 × 1080 original image')
    page=page.replace('1920x1080 aisle crop xyxy','1920x1080 original frame xyxy')
    page=page.replace('Empty visible scenes should have zero boxes; ambiguous instance counts should be marked uncertain.',
        'Class: held_product. Label every visible product grasped or carried by any person, including partially occluded items. Exclude stocked shelf items, hands and bags. Do not infer completely hidden items. Shelf contact without a clearly grasped item is uncertain. Inspect every person before accepting an empty frame.')
    page=page.replace("schema_version:1,coordinate_system:","schema_version:1,annotation_sha256:'"+digest+"',coordinate_system:")
    page=page.replace("$('message').textContent='';picture.onload=paint;", "$('message').textContent='AI note: '+r.ai_review_note;picture.onload=paint;")
    page=page.replace('__ROWS__',json.dumps(rows).replace('</','<\\/'))
    (OUT/'human_review.html').write_text(page)
    summary=dict(images=len(rows),draft_boxes=sum(len(r['boxes_xyxy']) for r in rows),
        uncertain_frames=sum(r['excluded'] for r in rows),human_reviewed=0,
        training_ready=False,split='pending',annotation_sha256=digest,
        limitation='Held-product draft only. Generic shelf-product labels remain incomplete. Session independence unconfirmed.')
    (OUT/'status.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
