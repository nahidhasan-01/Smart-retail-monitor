"""Prepare, review, validate and train a product-only MERL pilot."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'data/retail/products_pilot'

def prepare(root):
    import cv2
    import numpy as np
    from scipy.io import loadmat
    import yaml
    root.mkdir(parents=True, exist_ok=False)
    records = []
    # Hold entire filename-prefix groups out, including all other takes.
    for video_id, split in [('10_1', 'train'), ('11_1', 'train'), ('12_1', 'val'), ('13_1', 'test')]:
        source = ROOT / f'data/MERL_Shopping_Dataset/videos/{video_id}_crop.mp4'
        label = ROOT / f'data/MERL_Shopping_Dataset/labels/{video_id}_label.mat'
        cap = cv2.VideoCapture(str(source))
        try:
            fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or fps <= 0 or count < 1:
                raise ValueError(f'Unreadable source: {source}')
            # Raw interval midpoints are sampling hints only. No action names or boxes inferred.
            intervals = [pair for cell in loadmat(label)['tlabs'].ravel() for pair in cell.reshape(-1, 2)]
            candidates = sorted(set(int((int(a) + int(b)) / 2) for a, b in intervals))
            active = [candidates[i] for i in np.linspace(0, len(candidates)-1, min(24, len(candidates)), dtype=int)]
            indices = sorted(set(active + np.linspace(0, count-1, 8, dtype=int).tolist()))
            directory = root / 'images' / split
            directory.mkdir(parents=True, exist_ok=True)
            (root / 'labels' / split).mkdir(parents=True, exist_ok=True)
            for frame_id in indices:
                if not 0 <= frame_id < count:
                    raise ValueError('Annotation sampling index outside video')
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode {source} frame {frame_id}')
                path = directory / f'{video_id}_f{frame_id:06d}.jpg'
                if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f'Cannot save {path}')
                records.append(dict(image=path.relative_to(root).as_posix(), split=split,
                    group=video_id.split('_')[0], source=str(source.relative_to(ROOT)),
                    frame=frame_id, time_seconds=round(frame_id/fps, 4), width=image.shape[1],
                    height=image.shape[0], reviewed=False, boxes=[]))
        finally:
            cap.release()
    (root/'frames.json').write_text(json.dumps(records, indent=2)+'\n')
    (root/'data.yaml').write_text(yaml.safe_dump(dict(path=str(root.resolve()), train='images/train', val='images/val', test='images/test', names={0:'product'}), sort_keys=False))
    print(f'Prepared {len(records)} images at {root}; none labeled or reviewed.')

def validate(root):
    import cv2
    import yaml
    records = json.loads((root/'frames.json').read_text())
    config = yaml.safe_load((root/'data.yaml').read_text())
    expected = dict(path=str(root.resolve()), train='images/train', val='images/val', test='images/test', names={0:'product'})
    if config != expected:
        raise ValueError('Unexpected product dataset configuration')
    groups, seen, digests = {}, set(), {}
    stats = {s:dict(images=0, boxes=0, negatives=0) for s in ('train','val','test')}
    for r in records:
        s, name = r['split'], r['image']
        p = Path(name)
        if s not in stats or p.parts[:2] != ('images',s) or len(p.parts)!=3 or name in seen:
            raise ValueError('Invalid or duplicate image provenance')
        seen.add(name)
        if groups.setdefault(r['group'],s) != s:
            raise ValueError('Video-group leakage')
        image = cv2.imread(str(root/p))
        if image is None or image.shape[:2] != (r['height'],r['width']):
            raise ValueError(f'Corrupt or changed image: {name}')
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digests.setdefault(digest,s) != s:
            raise ValueError('Duplicate image across splits')
        if r['reviewed'] is not True:
            raise ValueError(f'Image needs explicit review: {name}')
        label = root/'labels'/s/(p.stem+'.txt')
        if not label.is_file():
            raise ValueError(f'Missing label: {name}')
        parsed=[]
        for line in label.read_text().splitlines():
            fields=line.split()
            if len(fields)!=5 or fields[0]!='0':
                raise ValueError(f'Invalid product label: {name}')
            try:
                box=list(map(float,fields[1:])); check_box(box)
            except ValueError as exc:
                raise ValueError(f'{label}, line {len(parsed)+1}: {exc}') from exc
            parsed.append(box)
        if len(parsed)!=len(r['boxes']) or any(abs(a-b)>1e-6 for x,y in zip(parsed,r['boxes']) for a,b in zip(x,y)):
            raise ValueError(f'Label differs from reviewed boxes: {name}')
        stats[s]['images']+=1; stats[s]['boxes']+=len(parsed); stats[s]['negatives']+=not parsed
    actual={p.relative_to(root).as_posix() for p in (root/'images').glob('*/*.jpg')}
    if actual!=seen:
        raise ValueError('Images differ from provenance manifest')
    expected_labels={str(Path(n).with_suffix('.txt')).replace('images/','labels/',1) for n in seen}
    if {p.relative_to(root).as_posix() for p in (root/'labels').glob('*/*.txt')} != expected_labels:
        raise ValueError('Unexpected or missing label files')
    for s,v in stats.items():
        if not v['images'] or not v['boxes']:
            raise ValueError(f'{s} needs reviewed images and product boxes')
    return stats

def check_box(box):
    if len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box):
        raise ValueError('Box must contain four finite numbers')
    x,y,w,h=box
    # Ten-decimal YOLO serialization can move an edge by up to 7.5e-11.
    tolerance = 1e-9
    if not (0<w<=1 and 0<h<=1 and
            x-w/2>=-tolerance and x+w/2<=1+tolerance and
            y-h/2>=-tolerance and y+h/2<=1+tolerance):
        raise ValueError('Box must lie within image')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','annotate','validate','train','evaluate'])
    parser.add_argument('--dataset',type=Path,default=DEFAULT)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--model',default=str(ROOT/'yolo11n.pt'))
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--freeze',type=int,default=0)
    parser.add_argument('--optimizer',choices=['auto','AdamW'],default='auto')
    parser.add_argument('--lr0',type=float,default=.01)
    parser.add_argument('--save-period',type=int,default=-1)
    args=parser.parse_args(); root=args.dataset.resolve()
    if args.command=='prepare': prepare(root)
    elif args.command=='annotate':
        from product_annotator import serve
        serve(root,args.port)
    else:
        print(json.dumps(validate(root),indent=2))
        if args.command in ('train','evaluate'):
            from ultralytics import YOLO
            if args.command=='train':
                if args.epochs<=0: raise ValueError('Epochs must be positive')
                if args.imgsz<=0 or args.batch<=0 or args.freeze<0 or not math.isfinite(args.lr0) or args.lr0<=0:
                    raise ValueError('Invalid training size, batch, freeze or learning rate')
                YOLO(args.model).train(data=str(root/'data.yaml'),epochs=args.epochs,device=args.device,imgsz=args.imgsz,batch=args.batch,freeze=args.freeze,optimizer=args.optimizer,lr0=args.lr0,save_period=args.save_period,workers=0,seed=42,project=str(ROOT/'outputs/training'),name='products')
            else:
                if Path(args.model).resolve()==(ROOT/'yolo11n.pt').resolve():
                    raise ValueError('Evaluate with --model pointing to trained product weights')
                YOLO(args.model).val(data=str(root/'data.yaml'),split='test',device=args.device,imgsz=args.imgsz,project=str(ROOT/'outputs/evaluation'),name='products_test')

if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError) as exc:
        print(f'Error: {exc}',file=sys.stderr); sys.exit(1)
