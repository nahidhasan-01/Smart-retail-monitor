"""Import an authorized Roboflow YOLO ZIP as a separate basket-only dataset."""
import argparse,hashlib,json,math,shutil,tempfile,zipfile
from pathlib import Path,PurePosixPath
import cv2,numpy as np,yaml
ROOT=Path(__file__).resolve().parents[1]
SOURCE_URL='https://universe.roboflow.com/test-g55c2/people-and-shopping-carts/dataset/1'

def digest(data):return hashlib.sha256(data).hexdigest()
def normalize_box(values,width,height):
 x,y,bw,bh=values
 if not all(math.isfinite(q) for q in values) or min(bw,bh)<=0:raise ValueError('Invalid bounding box')
 edges=[x-bw/2,y-bh/2,x+bw/2,y+bh/2]
 excess=max(0,-edges[0]*width,-edges[1]*height,(edges[2]-1)*width,(edges[3]-1)*height)
 if excess>0.05:raise ValueError('Bounding box exceeds image by more than0.05pixel')
 a,b,c,d=[max(0,min(1,q)) for q in edges]
 if a>=c or b>=d:raise ValueError('Degenerate bounding box')
 normalized=[(a+c)/2,(b+d)/2,c-a,d-b]
 return normalized,excess
def import_archive(archive,destination):
 archive=Path(archive);destination=Path(destination)
 if destination.exists():raise ValueError('Refuse overwrite existing dataset')
 with zipfile.ZipFile(archive) as z:
  infos=z.infolist()
  if len(infos)>50000 or sum(i.file_size for i in infos)>4*1024**3:raise ValueError('Archive exceeds import limits')
  for i in infos:
   p=PurePosixPath(i.filename)
   if p.is_absolute() or '..' in p.parts or '\\' in i.filename or (i.external_attr>>16)&0o170000==0o120000:raise ValueError('Unsafe archive entry')
  names=z.namelist()
  duplicate_metadata={}
  for name in set(names):
   entries=[i for i in infos if i.filename==name]
   if len(entries)>1:
    if PurePosixPath(name).name not in ('data.yaml','data.yml') or len({digest(z.read(i)) for i in entries})!=1:raise ValueError('Conflicting duplicate archive entry')
    duplicate_metadata[name]=len(entries)
  names=list(dict.fromkeys(names))
  configs=[n for n in names if PurePosixPath(n).name in ('data.yaml','data.yml')]
  if len(configs)!=1:raise ValueError('Expected exactly one YOLO data.yaml')
  config=yaml.safe_load(z.read(configs[0]));classes=config['names']
  if isinstance(classes,dict):classes=[classes[i] if i in classes else classes[str(i)] for i in range(len(classes))]
  if not isinstance(classes,list) or not classes or not all(isinstance(x,str) for x in classes):raise ValueError('Invalid class names')
  basket_ids=[i for i,n in enumerate(classes) if n.strip().lower().replace('_',' ') in ('basket','shopping basket')]
  if len(basket_ids)!=1:raise ValueError('Expected exactly one basket class')
  prefix=PurePosixPath(configs[0]).parent;rows=[];hash_splits={};duplicate_within_split=0;rounding_repairs=[]
  for name in names:
   p=PurePosixPath(name)
   try:parts=p.relative_to(prefix).parts
   except ValueError:continue
   if len(parts)!=3 or parts[0] not in ('train','valid','val','test') or parts[1]!='images' or p.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
   split='val' if parts[0] in ('val','valid') else parts[0];label_name=str(prefix/parts[0]/'labels'/p.with_suffix('.txt').name)
   if label_name not in names:raise ValueError('Missing label file: '+name)
   data=z.read(name);im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
   if im is None:raise ValueError('Unreadable image: '+name)
   h,w=im.shape[:2];boxes=[]
   for line in z.read(label_name).decode('utf-8-sig').splitlines():
    if not line.strip():continue
    v=line.split()
    if len(v)!=5:raise ValueError('Expected YOLO detection boxes, not polygons')
    cls=int(v[0]);x,y,bw,bh=map(float,v[1:])
    if not 0<=cls<len(classes):raise ValueError('Invalid class')
    normalized,excess=normalize_box([x,y,bw,bh],w,h)
    if excess>0:rounding_repairs.append(dict(label=label_name,source_class=cls,original=[x,y,bw,bh],normalized=normalized,maximum_correction_pixels=excess))
    if cls==basket_ids[0]:boxes.append(normalized)
   image_hash=digest(data)
   if image_hash in hash_splits:
    if hash_splits[image_hash]!=split:raise ValueError('Exact duplicate image crosses source splits; needs review')
    duplicate_within_split+=1
   hash_splits[image_hash]=split
   rows.append(dict(split=split,original_image=name,original_label=label_name,width=w,height=h,boxes=boxes,image_sha256=image_hash,annotation_review='external_labels_not_locally_verified',human_verified=False))
  if not rows or not any(r['split']=='train' and r['boxes'] for r in rows):raise ValueError('No basket-positive training images')
  destination.parent.mkdir(parents=True,exist_ok=True)
  with tempfile.TemporaryDirectory(prefix='basket_import_',dir=destination.parent) as temp:
   stage=Path(temp)/'dataset';stage.mkdir()
   for index,r in enumerate(rows):
    filename=f'{index:06}'+PurePosixPath(r['original_image']).suffix.lower();image=stage/'images'/r['split']/filename;label=stage/'labels'/r['split']/(Path(filename).stem+'.txt');image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True);image.write_bytes(z.read(r['original_image']));label.write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in b)+'\n' for b in r['boxes']));r.update(image=str(image.relative_to(stage)),label=str(label.relative_to(stage)),label_sha256=digest(label.read_bytes()))
   # Store original archive and publisher metadata for provenance; never execute its contents.
   shutil.copyfile(archive,stage/'source.zip');(stage/'source_data.yaml').write_bytes(z.read(configs[0]));readmes={}
   for name in names:
    if PurePosixPath(name).name.lower().startswith('readme') and not name.endswith('/'):
     data=z.read(name);readmes[name]=data.decode('utf-8',errors='replace')
   (stage/'source_readmes.json').write_text(json.dumps(readmes,indent=2))
   summary={s:dict(images=sum(r['split']==s for r in rows),basket_boxes=sum(len(r['boxes']) for r in rows if r['split']==s)) for s in ('train','val','test')}
   manifest=dict(status='imported_external_labels_pending_visual_review',source=config.get('roboflow',{}).get('url','not_declared_in_archive'),listed_license=config.get('roboflow',{}).get('license','not_declared_in_yaml; inspect source readmes'),identical_duplicate_metadata_entries=duplicate_metadata,source_archive_sha256=digest(archive.read_bytes()),source_classes=classes,source_basket_class=basket_ids[0],target_names={0:'shopping_basket'},summary=summary,within_split_exact_duplicates=duplicate_within_split,source_export_rounding_repairs=rounding_repairs,rows=rows,scope='Basket-only external dataset, not merged into MERL/phone splits; original splits preserved. No model trained. Split independence and near-duplicate leakage require visual review before accuracy claims.')
   (stage/'manifest.json').write_text(json.dumps(manifest,indent=2));cfg=dict(path=str(destination.resolve()),train='images/train',names={0:'shopping_basket'})
   for split in ('val','test'):
    if summary[split]['images']:cfg[split]='images/'+split
   (stage/'data.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));shutil.move(str(stage),str(destination))
 return manifest
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('archive',type=Path);parser.add_argument('--destination',type=Path,default=ROOT/'data/retail/shopping_baskets_v1');args=parser.parse_args();result=import_archive(args.archive,args.destination);print(json.dumps(result['summary'],indent=2))
