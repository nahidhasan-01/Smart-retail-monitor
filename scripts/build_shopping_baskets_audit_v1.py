"""Build separately curated basket labels with conservative split groups."""
import json,shutil,hashlib,math,html
from pathlib import Path
from collections import Counter,defaultdict
import cv2,numpy as np,yaml
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'data/retail/shopping_baskets_v1';LABEL=ROOT/'scripts/annotations/shopping_baskets_audit_v1.json';DATA=ROOT/'data/retail/shopping_baskets_audit_v1';OUT=ROOT/'outputs/basket_annotation_audit_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(rows):
 indices=set();groups={}
 for r in rows:
  if r['index'] in indices:raise ValueError('Duplicate review index')
  indices.add(r['index'])
  if r['human_verified'] or not r['ai_reviewed']:raise ValueError('Invalid AI review status')
  if r['decision']=='exclude':
   if r['product_class_complete']:raise ValueError('Excluded class cannot be complete')
   continue
  if not r['product_class_complete']:raise ValueError('Incomplete image cannot enter YOLO export')
  if r['split'] not in ('train','val','test'):raise ValueError('Invalid split')
  if r['group'] in groups and groups[r['group']]!=r['split']:raise ValueError('Related image group crosses splits')
  groups[r['group']]=r['split']
  for b in r['boxes_xyxy_normalized']:
   if len(b)!=4 or not all(math.isfinite(v) for v in b):raise ValueError('Invalid box')
   a,b,c,d=b
   if not 0<=a<c<=1 or not 0<=b<d<=1:raise ValueError('Box outside image')
 return True

def main():
 if DATA.exists():raise ValueError('Refuse overwrite curated data')
 audit=json.loads(LABEL.read_text());rows=audit['rows'];validate(rows);assert len(rows)==83 and sha(SOURCE/'manifest.json')==audit['source_manifest_sha256'];OUT.mkdir(exist_ok=True);(OUT/'reviewed').mkdir(exist_ok=True);export=[];body='<h1>Basket annotation audit</h1><p>All83 source images reviewed by AI. Green boxes are retained/corrected basket references; red border means whole image excluded, not a negative. Original labels and archive preserved. No model trained. Photo-source grouping is conservative and does not establish independent store/session accuracy.</p>'
 for r in rows:
  source=SOURCE/r['source_image'];assert sha(source)==r['source_image_sha256'];im=cv2.imread(str(source));h,w=im.shape[:2];assert (w,h)==(r['width'],r['height']);pic=im.copy()
  if r['decision']!='exclude':
   image=DATA/'images'/r['split']/f'{r["index"]:03}.jpg';label=DATA/'labels'/r['split']/f'{r["index"]:03}.txt';image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,image)
   label.write_text(''.join(f'0 {(a+c)/2:.10f} {(b+d)/2:.10f} {c-a:.10f} {d-b:.10f}\n' for a,b,c,d in r['boxes_xyxy_normalized']))
   for a,b,c,d in r['boxes_xyxy_normalized']:cv2.rectangle(pic,(round(a*w),round(b*h)),(round(c*w),round(d*h)),(30,235,60),max(1,round(w/500)))
   export.append(dict(index=r['index'],split=r['split'],group=r['group'],image=str(image.relative_to(DATA)),label=str(label.relative_to(DATA)),image_sha256=sha(image),label_sha256=sha(label),boxes_xyxy_normalized=r['boxes_xyxy_normalized']))
  else:cv2.rectangle(pic,(2,2),(w-3,h-3),(0,0,255),max(3,round(w/120)))
  cv2.imwrite(str(OUT/'reviewed'/f'{r["index"]:03}.jpg'),pic);body+=f'<h2>{r["index"]}: {r["decision"]}; {r["original_split"]} → {r["split"]}</h2><p>{html.escape(r["note"])}</p><img loading="lazy" style="max-width:100%;max-height:650px" src="reviewed/{r["index"]:03}.jpg">'
 stats={s:dict(images=sum(r['split']==s for r in export),basket_boxes=sum(len(r['boxes_xyxy_normalized']) for r in export if r['split']==s),negative_images=sum(r['split']==s and not r['boxes_xyxy_normalized'] for r in export)) for s in ('train','val','test')}
 manifest=dict(status='curated_AI_labels_no_training',source=str(SOURCE.relative_to(ROOT)),source_manifest_sha256=audit['source_manifest_sha256'],audit_sha256=sha(LABEL),summary=stats,excluded=[r['index'] for r in rows if r['decision']=='exclude'],rows=export,human_verified=False,scope=audit['scope']);(DATA/'manifest.json').write_text(json.dumps(manifest,indent=2));(DATA/'data.yaml').write_text(yaml.safe_dump(dict(path=str(DATA),train='images/train',val='images/val',test='images/test',names={0:'shopping_basket'}),sort_keys=False))
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Basket label audit</title><style>body{font:16px system-ui;max-width:1100px;margin:auto}</style>'+body+'<pre>'+html.escape(json.dumps(stats,indent=2))+'</pre>');(OUT/'summary.json').write_text(json.dumps(dict(summary=stats,decisions=dict(Counter(r['decision'] for r in rows)),reviewed_images=83,curated_images=len(export),training_started=False),indent=2));print(json.dumps(dict(summary=stats,retained=len(export),excluded=len(rows)-len(export)),indent=2))
if __name__=='__main__':main()
