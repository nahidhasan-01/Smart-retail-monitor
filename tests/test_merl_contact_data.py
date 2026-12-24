"""Protect split provenance and unknown-label exclusions at the training boundary."""
import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from merl_contact_data import validate_rows,export_objects

def sample():
 return dict(subject='32',source='videos/32_1_crop.mp4',frame=100,image_sha256='a',split='train_pilot',width=920,height=680,ai_reviewed=True,human_verified=False,hands=[dict(id='h1',box=[400,310,430,340])],products=[dict(id='p1',box=[420,320,440,350],status='reviewed_visible_extent')],hand_annotation_complete=True,product_annotation_complete=True,product_shelf_contact='unknown',contact_training_eligible=False,visible_release='not_observed')

class ContactDataTests(unittest.TestCase):
 def test_partial_is_excluded_not_background(self):
  r=sample();r['hand_annotation_complete']=False
  self.assertIsNone(export_objects(r,'hands'))
  r['hands']=[];r['hand_annotation_complete']=True
  self.assertEqual(export_objects(r,'hands'),[])
 def test_tasks_do_not_share_completeness(self):
  r=sample();r['product_annotation_complete']=False
  self.assertIsNone(export_objects(r,'products'))
  self.assertEqual(len(export_objects(r,'hands')),1)
 def test_subject_leakage_even_across_sessions(self):
  a=sample();b=copy.deepcopy(a);b.update(source='videos/32_2_crop.mp4',split='check_pilot',image_sha256='b')
  with self.assertRaisesRegex(ValueError,'leakage'):validate_rows([a,b])
 def test_duplicate_raw_frame(self):
  a=sample();b=copy.deepcopy(a);b['image_sha256']='b'
  with self.assertRaisesRegex(ValueError,'Duplicate'):validate_rows([a,b])
 def test_duplicate_image_across_subjects(self):
  a=sample();b=copy.deepcopy(a);b.update(subject='33',source='videos/33_1_crop.mp4',split='check_pilot')
  with self.assertRaisesRegex(ValueError,'Duplicate'):validate_rows([a,b])
 def test_unknown_cannot_be_negative(self):
  r=sample();r['contact_training_eligible']=True
  with self.assertRaisesRegex(ValueError,'Uncertain'):validate_rows([r])
 def test_contact_needs_direct_evidence(self):
  r=sample();r.update(product_shelf_contact='confirmed_contact',contact_training_eligible=True)
  with self.assertRaisesRegex(ValueError,'direct evidence'):validate_rows([r])
 def test_uncertain_product_count_excluded(self):
  r=sample();r['products'][0]['status']='partial_or_count_uncertain'
  with self.assertRaisesRegex(ValueError,'Uncertain products'):validate_rows([r])
 def test_bad_or_nonfinite_boxes(self):
  for box in ([0,0,921,10],[20,20,10,30],[0,float('nan'),20,30]):
   r=sample();r['hands'][0]['box']=box
   with self.assertRaisesRegex(ValueError,'box'):validate_rows([r])
 def test_provenance_and_subject_mismatch(self):
  for change in (dict(human_verified=True),dict(subject='33')):
   r=sample();r.update(change)
   with self.assertRaises(ValueError):validate_rows([r])
 def test_absence_does_not_establish_release(self):
  r=sample();r['visible_release']='returned'
  with self.assertRaisesRegex(ValueError,'release'):validate_rows([r])
 def test_no_contact_without_visible_product(self):
  r=sample();r.update(products=[],product_shelf_contact='no_contact_visible',contact_training_eligible=True)
  with self.assertRaisesRegex(ValueError,'visible product'):validate_rows([r])
if __name__=='__main__':unittest.main()
