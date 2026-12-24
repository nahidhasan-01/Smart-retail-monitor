"""Preserve V1 and add fixed, class-balanced public bag replay and basket negatives."""
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from prepare_personal_bags_v1 import ROOT, sha, validate_manifest

DATA = ROOT/'data/retail/personal_bags_v2'
OUT = ROOT/'outputs/personal_bags_v2'


def main():
    if (DATA/'manifest.json').exists():raise ValueError('Refusing to overwrite V2')
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    original=ROOT/'data/retail/personal_bags_v1'
    inherited=json.loads((original/'manifest.json').read_text());rows=[]
    for old in inherited['rows']:
        row=dict(old,inherited_from='personal_bags_v1')
        for key in ['image','label']:
            destination=DATA/row[key];destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original/row[key],destination)
        rows.append(row)
    replay=ROOT/'data/external/coco_bag_replay'
    additions=json.loads((replay/'downloaded.json').read_text())['records']
    for original_row in additions:
        source=ROOT/original_row['image_path'];image=cv2.imread(str(source));h,w=image.shape[:2]
        role='train' if original_row['split']=='train2017' else 'regression'
        identifier='COCO_'+original_row['split']+'_'+original_row['id']
        target=Path('images')/role/(identifier+'.jpg');(DATA/target).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,DATA/target)
        boxes=[]
        for category,x,y,bw,bh in original_row['boxes_yolo']:
            boxes.append(dict(class_id=int(category),xyxy=[max(0,(x-bw/2)*w),max(0,(y-bh/2)*h),min(w,(x+bw/2)*w),min(h,(y+bh/2)*h)],instance='public_bag'))
        rows.append(dict(id=identifier,source=str(source.relative_to(ROOT)),source_sha256=sha(source),image=str(target),
                         width=w,height=h,role=role,group='COCO_image_'+original_row['id'],boxes=boxes,
                         annotation_origin='coco_public_annotation',status='public_annotation_retained',human_verified=False,
                         public_label_member=original_row['label_member'],public_image_url=original_row['image_url'],
                         prior_pretrained_exposure=True,note='COCO train/val data are development replay/regression; not independent accuracy.'))
    basket_root=ROOT/'data/retail/shopping_baskets_audit_v1'
    basket=json.loads((basket_root/'manifest.json').read_text())['rows']
    train_ids={11,18,19,21};regression_ids={1,3,6,7}
    for old in basket:
        if old['index'] not in train_ids|regression_ids:continue
        role='train' if old['index'] in train_ids else 'regression'
        if (role=='train')!=(old['split']=='train'):raise ValueError('Basket source groups crossed original split')
        identifier='BASKET_'+str(old['index']);target=Path('images')/role/(identifier+'.jpg')
        shutil.copy2(basket_root/old['image'],DATA/target);image=cv2.imread(str(DATA/target));h,w=image.shape[:2]
        rows.append(dict(id=identifier,source=str((basket_root/old['image']).relative_to(ROOT)),source_sha256=old['image_sha256'],
                         image=str(target),width=w,height=h,role=role,group='basket_source_'+old['group'],boxes=[],
                         annotation_origin='ai_visual_review',status='ai_reviewed',human_verified=False,
                         note='Visible cart/basket handling; no visible personal bag body. Manually selected from raw photo review, before bag candidate outputs.'))
    for row in rows:
        row['image_sha256']=sha(DATA/row['image']);label=Path(row['image'].replace('images/','labels/')).with_suffix('.txt')
        (DATA/label).parent.mkdir(parents=True,exist_ok=True);text=''
        for box in row['boxes']:
            a,b,c,d=box['xyxy'];values=[(a+c)/2/row['width'],(b+d)/2/row['height'],(c-a)/row['width'],(d-b)/row['height']]
            text+=str(box['class_id'])+' '+' '.join(f'{v:.10f}' for v in values)+'\n'
        (DATA/label).write_text(text);row.update(label=str(label),label_sha256=sha(DATA/label))
    groups=validate_manifest(rows)
    shutil.copy2(original/'fit_only.yaml',DATA/'fit_only.yaml')
    (DATA/'fit_only.yaml').write_text((DATA/'fit_only.yaml').read_text().replace(str(original),str(DATA)))
    manifest=dict(schema_version=2,rows=rows,groups=groups,human_verified=False,independent_evaluation=False,
                  v1_manifest_sha256=sha(original/'manifest.json'),selection_sha256=sha(replay/'selection.json'),
                  public_label_archive_sha256=sha(replay/'coco2017labels.zip'),
                  rationale='V1 forgot suitcase examples and confused baskets. Add all bag types plus reviewed basket negatives; training settings stay fixed. V1 evaluation is consumed development evidence.',
                  split='All five phone recordings remain training/development only. New public train2017 images provide replay; separate val2017 images provide additional regression, with declared pretrained exposure.',
                  no_event_labels=True)
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    new=[r for r in rows if 'inherited_from' not in r]
    for page in range((len(new)+7)//8):
        sheet=Image.new('RGB',(1200,1160),'#171a16');draw=ImageDraw.Draw(sheet)
        for slot,row in enumerate(new[page*8:(page+1)*8]):
            image=Image.open(DATA/row['image']);overlay=ImageDraw.Draw(image)
            for box in row['boxes']:overlay.rectangle(box['xyxy'],outline='#c8ff75',width=3)
            image.thumbnail((590,250));x,y=slot%2*600,slot//2*290;sheet.paste(image,(x,y+28));draw.text((x+5,y+5),row['id']+' '+row['role'],fill='white')
        sheet.save(OUT/f'new-labels-{page:02}.jpg',quality=95)
    print(json.dumps({role:dict(images=sum(r['role']==role for r in rows),class_counts=dict(Counter(b['class_id'] for r in rows if r['role']==role for b in r['boxes']))) for role in ('train','regression')},indent=2))


if __name__=='__main__':main()
