"""Import supplied people/cart export honestly; never relabel carts as baskets."""
import json,math,shutil,zipfile,tempfile,hashlib
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,yaml
ROOT=Path(__file__).resolve().parents[1]
def sha(data):return hashlib.sha256(data).hexdigest()
def main(archive):
 archive=Path(archive);dest=ROOT/'data/retail/people_and_shopping_carts_v1';external=ROOT/'data/external/shopping_baskets_v1'
 if dest.exists():raise ValueError('Refuse overwrite')
 with zipfile.ZipFile(archive) as z:
  entries=defaultdict(list)
  for info in z.infolist():
   p=PurePosixPath(info.filename)
   if p.is_absolute() or '..' in p.parts or '\\' in info.filename or (info.external_attr>>16)&0o170000==0o120000:raise ValueError('Unsafe path')
   if not info.is_dir():entries[info.filename].append(info)
  duplicates={}
  for name,infos in entries.items():
   if len(infos)>1:
    if name!='data.yaml' or len({sha(z.read(i)) for i in infos})!=1:raise ValueError('Ambiguous duplicate file')
    duplicates[name]=len(infos)
  config=yaml.safe_load(z.read(entries['data.yaml'][0]));assert config['names']==['cart','person'] and config['nc']==2
  records=[];seen={};totals=Counter();panels=[]
  for name,infos in entries.items():
   parts=PurePosixPath(name).parts
   if len(parts)!=3 or parts[0] not in ('train','valid','test') or parts[1]!='images' or PurePosixPath(name).suffix.lower() not in ('.jpg','.jpeg','.png'):continue
   data=z.read(infos[0]);image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
   if image is None:raise ValueError('Unreadable image')
   h,w=image.shape[:2];label=str(PurePosixPath(parts[0])/'labels'/PurePosixPath(name).with_suffix('.txt').name)
   if label not in entries:raise ValueError('Missing annotation')
   boxes=[]
   for line in z.read(entries[label][0]).decode().splitlines():
    if not line.strip():continue
    values=line.split()
    if len(values)!=5:raise ValueError('Expected YOLO box')
    cls=int(values[0]);x,y,bw,bh=map(float,values[1:]);assert 0<=cls<2 and all(math.isfinite(v) for v in (x,y,bw,bh)) and 0<bw<=1 and 0<bh<=1 and min(x-bw/2,y-bh/2)>=-1e-6 and max(x+bw/2,y+bh/2)<=1+1e-6
    boxes.append([cls,x,y,bw,bh]);totals[config['names'][cls]]+=1
   digest=sha(data)
   if digest in seen:raise ValueError('Exact duplicate image; review required')
   seen[digest]=name;records.append(dict(image=name,label=label,split=parts[0],width=w,height=h,image_sha256=digest,label_sha256=sha(z.read(entries[label][0])),boxes=boxes,annotation_source='external_provider',locally_human_verified=False))
   if any(b[0]==0 for b in boxes) and len(panels)<12:
    pic=cv2.resize(image,(320,320));cv2.putText(pic,str(len(records)-1),(5,22),0,.6,(0,0,255),2);panels.append(pic)
  assert len(records)==223 and dict(totals)=={'person':349,'cart':68}
  with tempfile.TemporaryDirectory(prefix='people_cart_import_',dir=ROOT/'data/retail') as temp:
   stage=Path(temp)/'dataset';stage.mkdir()
   for r in records:
    for key in ('image','label'):
     p=stage/r[key];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(entries[r[key]][0]));assert sha(p.read_bytes())==r[key+'_sha256']
   for name in ('data.yaml','README.dataset.txt','README.roboflow.txt'):(stage/name).write_bytes(z.read(entries[name][0]))
   cfg=dict(path=str(dest),train='train/images',val='valid/images',test='test/images',names={0:'cart',1:'person'});(stage/'local.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
   manifest=dict(status='imported_external_annotations',source='https://universe.roboflow.com/test-g55c2/people-and-shopping-carts/dataset/1',source_archive_sha256=sha(archive.read_bytes()),license='CC BY 4.0 as declared in supplied archive README',class_names=config['names'],boxes_by_class=dict(totals),images_by_split=dict(Counter(r['split'] for r in records)),identical_duplicate_metadata_entries=duplicates,exact_duplicate_images=0,basket_labels_present=False,basket_training_ready=False,training_started=False,scope='Person/cart source labels preserved. No class is renamed basket. No merge into MERL or phone data, no independent accuracy or visual-label verification claimed.',rows=records)
   (stage/'manifest.json').write_text(json.dumps(manifest,indent=2));shutil.move(str(stage),str(dest))
  external.mkdir(parents=True,exist_ok=True);shutil.copyfile(archive,external/'source.zip');assert sha((external/'source.zip').read_bytes())==manifest['source_archive_sha256'];(external/'SOURCE.json').write_text(json.dumps({k:v for k,v in manifest.items() if k!='rows'},indent=2));out=ROOT/'outputs/shopping_basket_import_v1';out.mkdir(parents=True,exist_ok=True)
  if panels:cv2.imwrite(str(out/'cart_examples.jpg'),np.vstack([np.hstack(panels[i:i+4]) for i in range(0,12,4)]))
  (out/'verification.json').write_text(json.dumps(dict(status='passed',verified_image_label_pairs=len(records),source_archive_sha256=manifest['source_archive_sha256'],images_by_split=manifest['images_by_split'],boxes_by_class=dict(totals),basket_labels_present=False,training_started=False,scope='Archive, image, bbox and exact-duplicate checks; no human certification of label semantics.'),indent=2))
  print(json.dumps({k:v for k,v in manifest.items() if k!='rows'},indent=2))
if __name__=='__main__':
 import sys
 main(sys.argv[1])
