import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from merl_association_hybrid import HybridAssociator
from review_merl_association_followup import relationship_match,relationship_counts

def person(i=1):return dict(track_id=i,box=[100,100,300,500],confidence=.9)
def product(i=10,box=None):return dict(track_id=i,box=box or [180,100,220,130],confidence=.9)
class OverheadRelationshipTests(unittest.TestCase):
 def test_top_boundary_confirmed_after_three(self):
  a=HybridAssociator()
  for f in range(3):r=a.step(f,[product()],[person()])[0]
  self.assertEqual(r['linked_person_id'],1)
 def test_upright_core_support_preserved(self):
  a=HybridAssociator()
  for f in range(3):r=a.step(f,[product(box=[180,290,220,330])],[person()])[0]
  self.assertEqual(r['status'],'linked')
 def test_competing_people_ambiguous(self):
  self.assertEqual(HybridAssociator().step(0,[product()],[person(1),person(2)])[0]['status'],'uncertain')
 def test_absent_person_does_not_keep_link(self):
  a=HybridAssociator()
  for f in range(3):a.step(f,[product()],[person()])
  self.assertIsNone(a.step(3,[product()],[])[0]['linked_person_id'])
 def test_track_change_and_long_gap_reset(self):
  a=HybridAssociator()
  for f in range(3):a.step(f,[product()],[person()])
  self.assertEqual(a.step(3,[product()],[person(2)])[0]['status'],'tentative');self.assertEqual(a.step(10,[product()],[person(2)])[0]['status'],'tentative')
 def test_unconfirmed_track_not_fabricated(self):
  r=HybridAssociator().step(0,[product(None)],[person()])[0];self.assertEqual(r['status'],'uncertain');self.assertIsNone(r['linked_person_id'])
 def test_duplicate_track_in_frame_rejected(self):
  with self.assertRaises(ValueError):HybridAssociator().step(0,[product(),product()],[person()])
 def test_far_product_rejected(self):
  self.assertIsNone(HybridAssociator().step(0,[product(box=[700,700,740,740])],[person()])[0]['linked_person_id'])
 def test_partial_crop_relationship_separate_from_full_iou(self):
  p=[product(box=[10,30,20,40])];targets=[dict(box=[10,10,20,40])];self.assertEqual(relationship_match(p,targets),{0:0})
 def test_ambiguous_partial_match_abstains(self):
  p=[product(box=[8,8,12,12])];targets=[dict(box=[0,0,20,20]),dict(box=[2,2,22,22])];self.assertEqual(relationship_match(p,targets),{})
 def test_one_to_one_product_match(self):
  p=[product(box=[0,0,20,20]),product(11,box=[8,8,12,12])];self.assertEqual(len(relationship_match(p,[dict(box=[0,0,20,20])])),1)
 def test_wrong_actor_and_missing_detection_counted_separately(self):
  label=dict(products=[dict(box=[180,100,220,130],held_by='B'),dict(box=[400,400,420,420],held_by='B')],people=[dict(actor_id='A',box=person()['box']),dict(actor_id='B',box=[400,100,600,500])]);d=dict(held_product=[product()],person=[person(),dict(track_id=2,box=[400,100,600,500],confidence=.9)]);r=relationship_counts(label,d,[dict(linked_person_id=1)])
  self.assertEqual(r['wrong_actor_links'],1);self.assertEqual(r['product_misses'],1)
if __name__=='__main__':unittest.main()
