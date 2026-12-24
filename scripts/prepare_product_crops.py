"""Build held-item training crops from reviewed labels; preserve evaluation splits."""
import json
from pathlib import Path
import random
import shutil

import cv2
import yaml
from products import DEFAULT, ROOT, validate

DESTINATION=ROOT/'data/retail/products_held_focus'


def main():
    validate(DEFAULT)
    DESTINATION.mkdir(exist_ok=False)
    source_rows=json.loads((DEFAULT/'frames.json').read_text())
    source_audit=json.loads((DEFAULT/'annotation_audit.json').read_text())
    for split in ('train','val','test'):
        (DESTINATION/'images'/split).mkdir(parents=True)
        (DESTINATION/'labels'/split).mkdir(parents=True)
    rows=[];positive=[];negative=[]
    for i,(source,entry) in enumerate(zip(source_rows,source_audit)):
        if source['split']!='train' or i%8==0:
            row=dict(source);row['parent_image']=source['image']
            shutil.copy(DEFAULT/source['image'],DESTINATION/source['image'])
            label=Path('labels')/source['split']/(Path(source['image']).stem+'.txt')
            shutil.copy(DEFAULT/label,DESTINATION/label)
            rows.append(row)
        if source['split']!='train':continue
        image=cv2.imread(str(DEFAULT/source['image']))
        for top in (320,424):
            for left in (0,220,440,664):
                # These tiles exclude the stocked upper shelves and retain context
                # around hands. Labels are clipped visible extents, not new guesses.
                width,height=256,256
                boxes=[];held_count=0
                for j,(x,y,w,h) in enumerate(source['boxes']):
                    a,b=(x-w/2)*920,(y-h/2)*680
                    c,d=(x+w/2)*920,(y+h/2)*680
                    a,b,c,d=max(a,left),max(b,top),min(c,left+width),min(d,top+height)
                    visible=max(0,c-a)*max(0,d-b)
                    if c-a<4 or d-b<4 or visible/(w*920*h*680)<.5:continue
                    boxes.append([(a+c-2*left)/(2*width),(b+d-2*top)/(2*height),
                                  (c-a)/width,(d-b)/height])
                    held_count+=j>=entry['shelf_boxes']
                row=dict(source)
                name=f'{Path(source["image"]).stem}_x{left}_y{top}.jpg'
                row.update(image='images/train/'+name,width=width,height=height,boxes=boxes,
                           parent_image=source['image'],crop_xyxy=[left,top,left+width,top+height],
                           annotation_method='deterministic crops of AI-reviewed source labels',
                           held_boxes=held_count)
                (positive if held_count else negative).append((row,image[top:top+height,left:left+width]))
    random.Random(42).shuffle(negative)
    chosen=positive+negative[:min(80,len(positive))]
    for row,image in chosen:
        cv2.imwrite(str(DESTINATION/row['image']),image,[cv2.IMWRITE_JPEG_QUALITY,95])
        label=DESTINATION/'labels/train'/(Path(row['image']).stem+'.txt')
        label.write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in box)+'\n' for box in row['boxes']))
        rows.append(row)
    (DESTINATION/'frames.json').write_text(json.dumps(rows,indent=2)+'\n')
    config=dict(path=str(DESTINATION.resolve()),train='images/train',val='images/val',
                test='images/test',names={0:'product'})
    (DESTINATION/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    print(json.dumps(dict(positive_crops=len(positive),negative_crops=len(chosen)-len(positive),
                         stats=validate(DESTINATION)),indent=2))


if __name__=='__main__':main()
