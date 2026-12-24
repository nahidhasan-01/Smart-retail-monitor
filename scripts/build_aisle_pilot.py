"""Rebuild the visually annotated pilot without modifying the original dataset."""
import json
from pathlib import Path
import argparse
import cv2
import yaml
from products import ROOT, check_box, validate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'data/retail/products_pilot')
    parser.add_argument('--destination',type=Path,default=ROOT/'data/retail/aisle_products_pilot')
    args=parser.parse_args();dest=args.destination.resolve()
    rows=json.loads((args.source/'frames.json').read_text())
    pixels=json.loads((ROOT/'scripts/annotations/merl_aisle_pixel_boxes.json').read_text())
    if len(rows)!=128 or len(pixels)!=128:raise ValueError('Expected the original 128-frame pilot')
    # Prevent accidental application to a differently ordered or sampled manifest.
    expected=json.loads((ROOT/'scripts/annotations/merl_aisle_sources.json').read_text())
    if [r['image'] for r in rows]!=expected:raise ValueError('Sampling manifest differs from annotation provenance')
    dest.mkdir(parents=True,exist_ok=False)
    for i,r in enumerate(rows):
        image=cv2.imread(str(args.source/r['image']))
        if image is None or image.shape[:2]!=(680,920):raise ValueError('Expected 920x680 source images')
        image=image[330:680,:];target=dest/r['image'];target.parent.mkdir(parents=True,exist_ok=True)
        label_dir=dest/'labels'/r['split'];label_dir.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(target),image,[cv2.IMWRITE_JPEG_QUALITY,95]):raise OSError('Image write failed')
        boxes=[]
        for x1,y1,x2,y2 in pixels[str(i)]:
            box=[(x1+x2)/1840,(y1+y2)/700,(x2-x1)/920,(y2-y1)/350];check_box(box);boxes.append(box)
        (label_dir/(target.stem+'.txt')).write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in b)+'\n' for b in boxes))
        r.update(width=920,height=350,boxes=boxes,reviewed=True,crop_xyxy=[0,330,920,680],annotation_scope='visible individual products within aisle crop',parent_image=str((args.source/r['image']).resolve()),reviewer='Codex visual review; provisional annotations',review_note='Visible extent only; no shelf products outside crop. Ambiguous overlapping items need human audit.')
    (dest/'frames.json').write_text(json.dumps(rows,indent=2)+'\n')
    (dest/'data.yaml').write_text(yaml.safe_dump(dict(path=str(dest),train='images/train',val='images/val',test='images/test',names={0:'product'}),sort_keys=False))
    print(json.dumps(validate(dest),indent=2))

if __name__=='__main__':main()
