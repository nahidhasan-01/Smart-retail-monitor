"""One fixed correction trial; related new clip is explicitly development/training."""
import argparse
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import cv2
import torch
from ultralytics import YOLO
from PIL import Image,ImageDraw

from run_real_store_videos import crop_windows,sha
from prepare_hand_handle_correction_v1 import crop_labels

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/retail/bag_entry_products_v3'
OUT=ROOT/'outputs/experiments/bag_entry_products_v3'
BASE=ROOT/'data/retail/hand_handle_correction_v1'
REVIEW=ROOT/'scripts/annotations/bag_entry_products_v3.json'


def prepare():
    if (DATA/'manifest.json').exists():raise ValueError('Dataset already exists; preserve it')
    review=json.loads(REVIEW.read_text());source=ROOT/review['source']
    assert sha(source)==review['source_sha256'] and review['human_verified'] is False
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    base_manifest=json.loads((BASE/'dataset_manifest.json').read_text())
    for name in ['images','labels']:
        for original in (BASE/name).rglob('*'):
            if not original.is_file() or original.suffix=='.cache':continue
            relative=original.relative_to(BASE);expected=base_manifest['files'][str(relative)]
            assert sha(original)==expected
            target=DATA/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha(target)==expected
            else:shutil.copy2(original,target)
    rows=json.loads((BASE/'frames.json').read_text())
    for row in rows:
        row['inherited_from']='hand_handle_correction_v1'
        row['image_sha256']=base_manifest['files'][row['image']]
    predictions=json.loads((ROOT/'outputs/test_1000058582_20261111/detections.json').read_text());cap=cv2.VideoCapture(str(source));added=[];excluded=[]
    gallery=OUT/'annotation_review';gallery.mkdir(exist_ok=True)
    for reference in review['frames']:
        index=reference['frame'];cap.set(1,index);ok,image=cap.read();assert ok
        boxes=reference['boxes']
        for a,b,c,d in boxes:assert 0<=a<c<=1280 and 0<=b<d<=720 and min(c-a,d-b)>=8
        persons=[[*person['box'],person['track_id'] or -1,person['confidence']] for person in predictions['frames'][index]['detections'] if person['class']=='person']
        windows={tuple(bounds) for bounds,_ in crop_windows(persons,1280,720)}
        wrists=[point[:2] for person in predictions['frames'][index]['pose_people'] for point in person.get('wrists',{}).values() if point[2]>=.55]
        if wrists:
            cx=sum(point[0] for point in wrists)/len(wrists);cy=sum(point[1] for point in wrists)/len(wrists)
            a=max(0,min(800,round(cx-240)));b=max(0,min(240,round(cy-240)));windows.add((a,b,a+480,b+480))
        overlay=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(overlay)
        for box in boxes:draw.rectangle(box,outline='#caff88',width=2)
        overlay.save(gallery/f'{index:04}.jpg',quality=95)
        for slot,bounds in enumerate(sorted(windows)):
            normalized=crop_labels(boxes,bounds)
            if normalized is None:excluded.append(dict(frame=index,window=bounds,reason='Visible product crosses crop boundary'));continue
            a,b,c,d=bounds;filename=f'bag_entry_f{index:04}_window{slot}.jpg';target=DATA/'images/development'/filename
            assert cv2.imwrite(str(target),image[b:d,a:c],[cv2.IMWRITE_JPEG_QUALITY,97])
            label=DATA/'labels/development'/Path(filename).with_suffix('.txt')
            label.write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in box)+'\n' for box in normalized))
            row=dict(image=str(target.relative_to(DATA)),source=review['source'],source_sha256=review['source_sha256'],frame=index,time_seconds=index/24,
                     width=480,height=480,crop_xyxy=list(bounds),boxes=normalized,group='supplied_1000058582_development',split='development',
                     annotation_origin='ai_visual_review',human_verified=False,image_sha256=sha(target),annotation_note=reference['note'])
            rows.append(row);added.append(row)
    cap.release()
    for row in rows:
        image=DATA/row['image'];label=DATA/Path(row['image'].replace('images/','labels/')).with_suffix('.txt')
        assert image.is_file() and label.is_file() and sha(image)==row['image_sha256']
        parsed=[list(map(float,line.split()[1:])) for line in label.read_text().splitlines()]
        assert len(parsed)==len(row['boxes']) and all(abs(x-y)<1e-8 for a,b in zip(parsed,row['boxes']) for x,y in zip(a,b))
        row.update(label=str(label.relative_to(DATA)),label_sha256=sha(label))
    manifest=dict(rows=rows,added_images=len(added),training_images=len(rows),product_boxes=sum(len(row['boxes']) for row in rows),
                  negative_images=sum(not row['boxes'] for row in rows),new_source_frames=len(review['frames']),excluded=excluded,
                  source_review_sha256=sha(REVIEW),base_manifest_sha256=sha(BASE/'dataset_manifest.json'),
                  human_verified=False,independent_accuracy=False,event_ground_truth=False,
                  scope='All supplied-clip frames and inherited examples are consumed development/training. Trainer validation is training fit only.')
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (DATA/'fit_only.yaml').write_text(f'path: {DATA}\ntrain: images/development\nval: images/development\nnames:\n  0: held_product\n')
    print(json.dumps({key:value for key,value in manifest.items() if key not in ('rows','excluded')},indent=2),flush=True)


def train():
    if (OUT/'training').exists():raise ValueError('Preserve prior training; do not overwrite')
    manifest=json.loads((DATA/'manifest.json').read_text());config=json.loads((ROOT/'configs/upload_inference_v2.json').read_text());warm=ROOT/config['weights']['held_product']['path']
    assert sha(warm)==config['weights']['held_product']['sha256']
    plan=dict(client_date='2026-11-11',dataset_manifest_sha256=sha(DATA/'manifest.json'),review_sha256=sha(REVIEW),warm_start_sha256=sha(warm),
              train_script_sha256=sha(Path(__file__)),epochs=20,checkpoint='fixed final epoch 20',imgsz=480,batch=4,freeze=10,seed=42,optimizer='AdamW',lr0=.00015,
              training_only_validation=True,automatic_promotion=False,independent_accuracy=False,
              gate='No added full-video review cues on six existing recordings; retain current model unless all consumed object regression panels avoid losing matches or adding false boxes.',
              note='New clip is consumed development, not an independent test; no parameter or checkpoint sweep.')
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');torch.set_num_threads(4);cv2.setNumThreads(2)
    model=YOLO(str(warm));assert model.names=={0:'held_product'}
    def progress(trainer):
        row=dict(epoch=int(trainer.epoch)+1,epochs=20);(OUT/'progress.json').write_text(json.dumps(row)+'\n');print('Completed',row,flush=True)
    model.add_callback('on_train_epoch_end',progress)
    model.train(data=str(DATA/'fit_only.yaml'),epochs=20,patience=0,imgsz=480,batch=4,freeze=10,workers=0,device='cpu',seed=42,deterministic=True,
                optimizer='AdamW',lr0=.00015,mosaic=.25,close_mosaic=5,degrees=5,translate=.05,scale=.15,fliplr=.5,flipud=0.,
                cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training')
    assert sha(DATA/'manifest.json')==plan['dataset_manifest_sha256'] and sha(warm)==plan['warm_start_sha256']
    checkpoint=OUT/'training/weights/last.pt'
    (OUT/'checkpoint.json').write_text(json.dumps(dict(path=str(checkpoint.relative_to(ROOT)),sha256=sha(checkpoint),selection='fixed_final_epoch_20'),indent=2)+'\n')
    print('Fixed final checkpoint saved',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['prepare','train']);args=parser.parse_args()
    prepare() if args.phase=='prepare' else train()
