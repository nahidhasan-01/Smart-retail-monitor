"""Reproduce the v2 training-label audit and extra-video annotations."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import yaml
from products import ROOT,check_box,validate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'data/retail/aisle_products_pilot')
    p.add_argument('--destination',type=Path,default=ROOT/'data/retail/aisle_products_v2')
    args=p.parse_args();validate(args.source);dest=args.destination.resolve()
    expected=json.loads((ROOT/'scripts/annotations/merl_aisle_sources.json').read_text())
    rows=json.loads((args.source/'frames.json').read_text())
    if [r['image'] for r in rows]!=expected:raise ValueError('Original pilot image ordering changed')
    shutil.copytree(args.source,dest)
    kept=[];audit=[]
    for i,r in enumerate(rows):
        if i in {14,15,29,30,60,61,62}:
            (dest/r['image']).unlink();(dest/'labels'/r['split']/(Path(r['image']).stem+'.txt')).unlink()
            audit.append(dict(image=r['image'],action='excluded from v2 training',reason='Ambiguous overlapping items or detached fragment: product instances not confidently distinguishable'))
            continue
        if i==7:
            x1,y1,x2,y2=330,59,389,109;r['boxes']=[[(x1+x2)/1840,(y1+y2)/700,(x2-x1)/920,(y2-y1)/350]]
            (dest/'labels/train'/(Path(r['image']).stem+'.txt')).write_text('0 '+' '.join(f'{v:.10f}' for v in r['boxes'][0])+'\n')
            audit.append(dict(image=r['image'],action='tightened visible-extent box',reason='Original box contained excess background above the bag'))
        kept.append(r)
    additions=json.loads((ROOT/'scripts/annotations/aisle_additions_sources.json').read_text())
    boxes=json.loads((ROOT/'scripts/annotations/aisle_additions_boxes.json').read_text())
    for i,r in enumerate(additions):
        source=ROOT/'data/MERL_Shopping_Dataset/videos'/Path(r['source']).name
        cap=cv2.VideoCapture(str(source))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES,r['frame']);ok,image=cap.read()
            if not ok or image.shape[:2]!=(680,920):raise ValueError(f'Unreadable source frame {source}:{r["frame"]}')
        finally:cap.release()
        r['source']=str(source.resolve());r['image']='images/train/'+Path(r['image']).name
        r.update(boxes=[[(a+c)/1840,(b+d)/700,(c-a)/920,(d-b)/350] for a,b,c,d in boxes[str(i)]],reviewed=True,reviewer='Codex native-resolution visual review; independent human audit pending')
        for box in r['boxes']:check_box(box)
        if not cv2.imwrite(str(dest/r['image']),image[330:680,:],[cv2.IMWRITE_JPEG_QUALITY,95]):raise OSError('Image write failed')
        (dest/'labels/train'/(Path(r['image']).stem+'.txt')).write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in box)+'\n' for box in r['boxes']))
        kept.append(r)
    for cache in (dest/'labels').glob('*.cache'):cache.unlink()
    (dest/'frames.json').write_text(json.dumps(kept,indent=2)+'\n')
    (dest/'data.yaml').write_text(yaml.safe_dump(dict(path=str(dest),train='images/train',val='images/val',test='images/test',names={0:'product'}),sort_keys=False))
    (dest/'v2_audit.json').write_text(json.dumps(dict(exclusions_and_corrections=audit,new_training_groups=['14','15'],new_images=len(additions),label_status='Provisional AI labels; independent audit pending'),indent=2)+'\n')
    print(json.dumps(validate(dest),indent=2))

if __name__=='__main__':main()
