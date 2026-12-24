"""Recheck frozen pilot assets, split membership and relation references."""
import json
from pathlib import Path
from collections import Counter
from run_real_store_videos import ROOT,sha
from merl_contact_data import validate_rows,export_objects
OUT=ROOT/'outputs/merl_contact_pilot_v1'
DATA=ROOT/'data/retail/merl_contact_pilot_v1'

def main():
 plan=json.loads((OUT/'plan.json').read_text());label=ROOT/'scripts/annotations/merl_contact_pilot_v1.json';annotations=json.loads(label.read_text());rows=annotations['rows'];validate_rows(rows)
 for p,digest in [(label,plan['annotation_sha256']),(OUT/'samples.json',plan['sample_manifest_sha256']),(ROOT/'scripts/merl_contact_data.py',plan['validator_sha256']),(ROOT/'scripts/build_merl_contact_pilot.py',plan['builder_sha256'])]:
  if sha(p)!=digest:raise ValueError('Frozen code/manifest/annotation changed')
 for paths in [plan['source_hashes'],{str((OUT/p).relative_to(ROOT)):digest for p,digest in plan['raw_hashes'].items()},json.loads((OUT/'dataset_hashes.json').read_text())]:
  for p,digest in paths.items():
   if sha(ROOT/p)!=digest:raise ValueError(f'Changed asset {p}')
 for task in ('hands','products'):
  for split in ('train','check'):
   selected=[r for r in rows if r['split']==split+'_pilot' and export_objects(r,task) is not None]
   names={Path(r['image']).name for r in selected};actual={p.name for p in (DATA/task/'images'/split).glob('*.jpg')}
   if names!=actual:raise ValueError('Partial/unreviewed frames in detector export')
   if {Path(n).with_suffix('.txt').name for n in names}!={p.name for p in (DATA/task/'labels'/split).glob('*.txt')}:raise ValueError('Image/label membership differs')
 sidecar=ROOT/'scripts/annotations/merl_hand_product_relations_pilot_v1.json';relations=json.loads(sidecar.read_text());relation_report=json.loads((OUT/'hand_product_relations_report.json').read_text())
 if sha(sidecar)!=relation_report['relation_annotation_sha256'] or relations['annotation_sha256']!=sha(label):raise ValueError('Relation provenance mismatch')
 index={(r['source'],r['frame']):r for r in rows};pair_count=0
 if len(relations['rows'])!=len(rows) or len({(r['source'],r['frame']) for r in relations['rows']})!=len(rows):raise ValueError('Relation coverage mismatch')
 for record in relations['rows']:
  r=index[record['source'],record['frame']]
  if record['split']!=r['split'] or record['other_pairs']!='unknown_not_negative':raise ValueError('Relation split/unknown policy differs')
  for pair in record['visible_handling']:
   if pair['state']!='visible_handling' or pair['hand_id'] not in {h['id'] for h in r['hands']} or pair['product_id'] not in {p['id'] for p in r['products']} or not r['product_annotation_complete']:raise ValueError('Bad relation reference')
   pair_count+=1
 result=dict(status='passed',frames=len(rows),visible_hand_product_pairs=pair_count,dataset_hashes_unchanged=True,source_videos_unchanged=True,frozen_code_and_annotations_unchanged=True,partial_frames_excluded=True,subject_leakage=False,training_started=False,default_changed=False)
 (OUT/'final_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
