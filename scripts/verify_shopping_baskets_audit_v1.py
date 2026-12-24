"""Replay complete curated labels and group/split safety; no model inference."""
import json,math,re
from collections import Counter
import cv2,numpy as np
from build_shopping_baskets_audit_v1 import ROOT,SOURCE,DATA,LABEL,OUT,sha,validate

def main():
 audit=json.loads(LABEL.read_text());manifest=json.loads((DATA/'manifest.json').read_text());original=json.loads((SOURCE/'manifest.json').read_text());rows=audit['rows'];validate(rows);assert {r['index'] for r in rows}==set(range(83));assert sha(SOURCE/'manifest.json')==audit['source_manifest_sha256']==manifest['source_manifest_sha256'];assert sha(LABEL)==manifest['audit_sha256'];assert sha(SOURCE/'source.zip')==audit['source_archive_sha256'];lookup={r['index']:r for r in rows};seen={};groups={}
 for row in rows:
  assert sha(SOURCE/row['source_image'])==row['source_image_sha256'];assert sha(SOURCE/row['source_label'])==row['source_label_sha256'];assert row['note']
 for r in manifest['rows']:
  ref=lookup[r['index']];assert ref['decision']!='exclude' and ref['product_class_complete'];assert r['split']==ref['split'] and r['group']==ref['group'];assert r['boxes_xyxy_normalized']==ref['boxes_xyxy_normalized'];assert sha(DATA/r['image'])==r['image_sha256']==ref['source_image_sha256'];assert sha(DATA/r['label'])==r['label_sha256'];im=cv2.imread(str(DATA/r['image']));assert im.shape[:2]==(ref['height'],ref['width'])
  if r['image_sha256'] in seen:assert seen[r['image_sha256']]==r['split']
  seen[r['image_sha256']]=r['split']
  if r['group'] in groups:assert groups[r['group']]==r['split']
  groups[r['group']]=r['split'];lines=(DATA/r['label']).read_text().splitlines();assert len(lines)==len(ref['boxes_xyxy_normalized'])
  for line,(a,b,c,d) in zip(lines,ref['boxes_xyxy_normalized']):
   values=list(map(float,line.split()));expected=[0,(a+c)/2,(b+d)/2,c-a,d-b];assert len(values)==5 and all(math.isfinite(x) for x in values) and max(abs(x-y) for x,y in zip(values,expected))<1e-9
 assert {r['index'] for r in manifest['rows']}=={r['index'] for r in rows if r['decision']!='exclude'};assert len(manifest['rows'])==74
 for split,summary in manifest['summary'].items():
  r=[x for x in manifest['rows'] if x['split']==split];assert summary==dict(images=len(r),basket_boxes=sum(len(x['boxes_xyxy_normalized']) for x in r),negative_images=sum(not x['boxes_xyxy_normalized'] for x in r))
 def phash(row):
  im=cv2.imread(str(SOURCE/row['source_image']));gray=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(32,32)).astype(np.float32);values=cv2.dct(gray)[:8,:8].flatten()[1:];return values>np.median(values)
 hashes=[phash(r) for r in rows];pairs=[dict(first=i,second=j,distance=int(np.count_nonzero(hashes[i]!=hashes[j]))) for i in range(83) for j in range(i) if np.count_nonzero(hashes[i]!=hashes[j])<=10];assert pairs==[dict(first=46,second=1,distance=2)];assert lookup[46]['decision']=='exclude' and lookup[1]['split']=='test';assert lookup[10]['split']==lookup[68]['split']=='val'
 for link in re.findall(r'(?:href|src)="([^"]+)"',(OUT/'index.html').read_text()):assert (OUT/link).exists()
 tests=(OUT/'tests.log').read_text();assert 'OK' in tests
 result=dict(status='passed',source_images_reviewed=83,curated_images=74,basket_boxes=sum(len(r['boxes_xyxy_normalized']) for r in manifest['rows']),excluded_images=9,corrected_images=sum(r['decision'] in ('correct_boxes','remove_wrong_class') for r in rows),split_changes=[dict(index=r['index'],previous=r['original_split'],current=r['split'],group=r['group']) for r in rows if r['split']!=r['original_split']],near_duplicate_candidates=pairs,summary=manifest['summary'],tests_summary=tests.strip().splitlines()[-3:],original_archive_and_labels_preserved=True,training_started=False,human_verified=False,scope='AI curation and integrity verification. Perceptual-hash scan is a candidate screen, not proof all related web images are found or that source splits are independent.')
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
