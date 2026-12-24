"""Save reproducible hand-area review crops chosen after inspecting full frames."""
import json
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/real_product_expansion'

def main():
    rows=json.loads((OUT/'candidates.json').read_text())
    centers=json.loads((ROOT/'scripts/annotations/real_product_expansion_crops.json').read_text())
    if len(rows)!=len(centers):raise ValueError('Crop selection count mismatch')
    (OUT/'details').mkdir(exist_ok=True)
    offsets=[]
    for r,(x,y) in zip(rows,centers):
        im=cv2.imread(str(OUT/r['raw_image']));a=max(0,min(im.shape[1]-480,2*x-240));b=max(0,min(im.shape[0]-480,2*y-240));crop=im[b:b+480,a:a+480]
        if crop.shape[:2]!=(480,480):raise ValueError('Invalid crop')
        offsets.append([a,b,a+480,b+480]);cv2.imwrite(str(OUT/f"details/{r['index']:02}.jpg"),crop,[cv2.IMWRITE_JPEG_QUALITY,95])
    (OUT/'crop_coordinates.json').write_text(json.dumps(offsets,indent=2)+'\n')
    for start in range(0,40,4):
        tiles=[]
        for i in range(start,start+4):
            im=cv2.imread(str(OUT/f'details/{i:02}.jpg'));im=cv2.copyMakeBorder(im,30,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(im,str(i),(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1);tiles.append(im)
        cv2.imwrite(str(OUT/f'detail_{start:02}.jpg'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
if __name__=='__main__':main()
