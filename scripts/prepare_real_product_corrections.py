"""Decode fixed failure-correction candidates and a separate development regression panel."""
import json
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/real_product_corrections'


def main():
    if (OUT/'candidates.json').exists():raise ValueError('Refusing to overwrite correction candidates')
    (OUT/'raw').mkdir(parents=True);(OUT/'crops').mkdir()
    entries=[]
    def add(video,frames,box,role,reason):
        for frame in frames:entries.append(dict(index=len(entries),source=f'data/raw/IMG_{video}.MOV',frame=frame,crop_xyxy=box,role=role,sampling_reason=reason))
    add(1468,[1190,1255,1355,1455,1525,1645],[560,560,880,880],'correction','table/tablecloth/bag context: candidate negative, requires visual inspection')
    add(1471,[100,300,600,900,1200,1500],[0,300,480,780],'correction','stocked shelf candidate negatives')
    add(1469,[600,900,1200],[0,200,480,680],'correction','dense stocked shelf candidate negatives')
    add(1467,[400,1000,1800],[560,480,880,800],'correction','table and bag context candidate negatives')
    add(1469,[380,450,580,700,850,1000,1100,1400,1500],[410,600,890,1080],'correction','crouching and overlapping held items, no labels inferred')
    add(1467,[775,790],[900,380,1380,860],'correction','overlapping red and rice packets')
    add(1468,[800,825],[820,350,1300,830],'correction','overlapping orange and yellow packets')
    add(1470,[460,490,700,850],[440,240,920,720],'correction','multiple held products and shelf interactions')
    add(1467,[760],[900,380,1380,860],'regression','known duplicate rice-fragment case')
    add(1468,[520],[820,350,1300,830],'regression','held item in ordinary stance')
    add(1469,[534,1069],[410,600,890,1080],'regression','crouching/standing view')
    add(1470,[416],[440,240,920,720],'regression','held rice packet')
    add(1471,[479],[620,500,1100,980],'regression','overlapping held items')
    add(1468,[1562,1718],[560,560,880,880],'regression','tablecloth false-positive case')
    add(1471,[1580],[740,520,1060,840],'regression','stocked packet false-positive case')
    add(1467,[500],[1440,300,1920,780],'regression','stocked bottles')
    add(1469,[200],[0,200,480,680],'regression','dense shelves')
    add(1470,[1200],[0,180,480,660],'regression','stocked shelves')
    needed={}
    for r in entries:needed.setdefault(r['source'],{}).setdefault(r['frame'],[]).append(r)
    # Additional full-frame person-coverage sentinels; never used as training data.
    person_frames=[250,267,280,534,804,1336]
    for f in person_frames:needed.setdefault('data/raw/IMG_1469.MOV',{}).setdefault(f,[])
    for source,wanted in needed.items():
        cap=cv2.VideoCapture(str(ROOT/source));i=0
        try:
            while True:
                ok,im=cap.read()
                if not ok:break
                if i in wanted:
                    name=f'{Path(source).stem}_f{i:06d}.jpg';cv2.imwrite(str(OUT/'raw'/name),im,[cv2.IMWRITE_JPEG_QUALITY,95])
                    for r in wanted[i]:
                        r['raw_image']='raw/'+name;r['time_seconds_approx']=i/cap.get(cv2.CAP_PROP_FPS)
                        a,b,c,d=r['crop_xyxy'];crop=im[b:d,a:c]
                        if crop.shape[:2]!=(d-b,c-a):raise ValueError('Crop outside frame')
                        # Preserve true crop scale in metadata, standardize only the saved review/training image.
                        crop=cv2.resize(crop,(480,480),interpolation=cv2.INTER_AREA)
                        r['image']=f'crops/{r["index"]:02}.jpg';cv2.imwrite(str(OUT/r['image']),crop,[cv2.IMWRITE_JPEG_QUALITY,95])
                i+=1
                if i>max(wanted):break
        finally:cap.release()
    if any('image' not in r for r in entries):raise ValueError('Missing decoded candidate')
    (OUT/'candidates.json').write_text(json.dumps(entries,indent=2)+'\n')
    (OUT/'person_sentinels.json').write_text(json.dumps(dict(source='data/raw/IMG_1469.MOV',frames=person_frames,role='development coverage checks, not independent evaluation'),indent=2)+'\n')
    for start in range(0,len(entries),4):
        tiles=[]
        for r in entries[start:start+4]:
            im=cv2.imread(str(OUT/r['image']));im=cv2.copyMakeBorder(im,30,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(im,f"{r['index']} {r['role']} {Path(r['source']).stem} f{r['frame']}",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1);tiles.append(im)
        while len(tiles)<4:tiles.append(np.zeros((510,480,3),np.uint8))
        cv2.imwrite(str(OUT/f'panel_{start:02}.jpg'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    print(f'{len(entries)} review candidates: {sum(r["role"]=="correction" for r in entries)} corrections and {sum(r["role"]=="regression" for r in entries)} regression checks.')


if __name__=='__main__':main()
