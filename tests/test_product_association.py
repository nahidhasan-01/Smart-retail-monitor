import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from associate_real_products import Associator,candidate_score

def person(identifier=1):return dict(track_id=identifier,box=[100,100,300,500])
def product(identifier=10):return dict(track_id=identifier,box=[105,300,135,340])

class AssociationTests(unittest.TestCase):
 def test_three_observations_required(self):
  a=Associator();rows=[a.step(i,[product()],[person()])[0] for i in range(3)]
  self.assertEqual([r['status'] for r in rows],['tentative','tentative','linked']);self.assertEqual(rows[-1]['linked_person_id'],1)
 def test_equal_people_ambiguous(self):
  r=Associator().step(0,[product()],[person(1),person(2)])[0];self.assertEqual(r['status'],'uncertain');self.assertIsNone(r['linked_person_id'])
 def test_missing_person_clears_link(self):
  a=Associator()
  for i in range(3):a.step(i,[product()],[person()])
  self.assertEqual(a.step(3,[product()],[])[0]['status'],'unassigned');self.assertEqual(a.step(4,[product()],[person()])[0]['status'],'tentative')
 def test_switch_requires_new_confirmation(self):
  a=Associator()
  for i in range(3):a.step(i,[product()],[person()])
  r=a.step(3,[product()],[person(2)])[0];self.assertEqual(r['status'],'tentative');self.assertIsNone(r['linked_person_id'])
 def test_long_gap_resets(self):
  a=Associator()
  for i in range(3):a.step(i,[product()],[person()])
  self.assertEqual(a.step(10,[product()],[person()])[0]['status'],'tentative')
 def test_missing_track_not_assigned(self):
  self.assertEqual(Associator().step(0,[product(None)],[person()])[0]['status'],'uncertain')
 def test_multiple_items_can_link_same_person(self):
  a=Associator()
  for i in range(3):r=a.step(i,[product(10),product(11)],[person()])
  self.assertEqual([x['linked_person_id'] for x in r],[1,1])
 def test_head_region_and_far_object_rejected(self):
  self.assertIsNone(candidate_score([110,110,130,130],person()['box']));self.assertIsNone(candidate_score([900,300,940,340],person()['box']))
 def test_ambiguity_clears_history(self):
  a=Associator()
  for i in range(3):a.step(i,[product()],[person()])
  a.step(3,[product()],[person(),person(2)]);self.assertEqual(a.step(4,[product()],[person()])[0]['status'],'tentative')
 def test_frame_order_rejected(self):
  a=Associator();a.step(0,[],[])
  with self.assertRaises(ValueError):a.step(0,[],[])
if __name__=='__main__':unittest.main()
