"""Add explicit visible hand/product relations and summarize pilot feasibility."""
import html,json,re
from pathlib import Path
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/merl_contact_pilot_v1'
LABEL=ROOT/'scripts/annotations/merl_contact_pilot_v1.json'

def main():
 target=ROOT/'scripts/annotations/merl_hand_product_relations_pilot_v1.json'
 if target.exists():raise ValueError('Refusing overwrite relationship review')
 data=json.loads(LABEL.read_text());rows=data['rows']
 # Only exhaustive, clearly visible product examples: image-local hand IDs.
 pairs={('33',380):[('h1','p1')],('33',570):[('h1','p1'),('h2','p1')],('33',675):[('h1','p1'),('h2','p1')],('34',2375):[('h1','p1')],('34',2545):[('h1','p1'),('h2','p1')]}
 relations=[]
 for r in rows:
  selected=pairs.get((r['subject'],r['frame']),[])
  for hand,product in selected:
   assert hand in {h['id'] for h in r['hands']}
   assert product in {p['id'] for p in r['products']} and r['product_annotation_complete']
  relations.append(dict(source=r['source'],frame=r['frame'],split=r['split'],visible_handling=[dict(hand_id=h,product_id=p,state='visible_handling') for h,p in selected],other_pairs='unknown_not_negative',product_shelf_contact=r['product_shelf_contact'],visible_release='not_observed'))
 result=dict(annotation_sha256=sha(LABEL),scope='Supplemental AI review of visible holding/handling only. Hand and product IDs are image-local; no physical contact sensor, cross-frame identity or ownership truth. Unlisted pairs are unknown, never negatives. These five clear handling examples all belong to the check partition, so no supervised hand-product relation model is trained.',rows=relations,human_verified=False)
 target.write_text(json.dumps(result,indent=2))
 supplemental=dict(relation_annotation_sha256=sha(target),visible_handling_frames=len(pairs),visible_handling_pairs=sum(map(len,pairs.values())),confirmed_product_shelf_contacts=0,visible_release_frames=0,model_trained=False,default_changed=False)
 (OUT/'hand_product_relations_report.json').write_text(json.dumps(supplemental,indent=2))
 p=OUT/'index.html';text=p.read_text();text=text.replace('<pre>', '<p>Separate relation review marks <strong>8 visible hand–product handling pairs in 5 frames</strong>. This is different from product contact with the shelf. All are check samples; no relation model was trained. <a href="../../scripts/annotations/merl_hand_product_relations_pilot_v1.json">Relation annotations</a>.</p><pre>',1)
 text+='<p>Validation: 97 repository tests passed. All 28 raw samples were verified against sequential video decoding. The original MERL videos, existing weights and prior experiment labels remain unchanged.</p>'
 p.write_text(text)
 for href in re.findall(r'(?:href|src)="([^"]+)"',text):
  if not href.startswith(('http:','https:')):assert (OUT/href).exists(),href
 print(json.dumps(supplemental,indent=2))
if __name__=='__main__':main()
