import sys,unittest,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from product_continuity import ProductContinuity

def item(raw=1,x=100):return dict(track_id=raw,box=[x,100,x+20,130],confidence=.9)
class ProductContinuityTests(unittest.TestCase):
 def test_three_observations_before_confirming(self):
  t=ProductContinuity();r=[t.step(i,[item()])[0] for i in range(3)];self.assertIsNone(r[1]['continuity_id']);self.assertEqual(r[2]['continuity_id'],1)
 def test_raw_id_switch_does_not_break_clear_motion(self):
  t=ProductContinuity()
  for i in range(3):t.step(i,[item(1,100+i)])
  r=t.step(3,[item(9,103)])[0];self.assertEqual(r['continuity_id'],1);self.assertEqual(r['raw_product_track_id'],9)
 def test_unconfirmed_raw_ids_can_gain_separate_spatial_id(self):
  t=ProductContinuity()
  for i in range(3):r=t.step(i,[item(None,100+i)])[0]
  self.assertEqual(r['continuity_id'],1);self.assertIsNone(r['raw_product_track_id'])
 def test_no_phantom_detection_during_gap(self):
  t=ProductContinuity()
  for i in range(3):t.step(i,[item()])
  self.assertEqual(t.step(3,[]),[]);self.assertEqual(t.step(4,[item(8)])[0]['continuity_id'],1)
 def test_long_occlusion_starts_new_tentative_id(self):
  t=ProductContinuity()
  for i in range(3):t.step(i,[item()])
  r=t.step(10,[item()])[0];self.assertIsNone(r['continuity_id']);self.assertNotEqual(r['tentative_continuity_id'],1)
 def test_recycled_raw_id_far_away_is_not_reconnected(self):
  t=ProductContinuity()
  for i in range(3):t.step(i,[item()])
  self.assertIsNone(t.step(3,[item(1,500)])[0]['continuity_id'])
 def test_identical_competing_detections_remain_uncertain(self):
  t=ProductContinuity()
  for i in range(3):t.step(i,[item()])
  r=t.step(3,[item(1),item(2)]);self.assertTrue(all(x['continuity_id'] is None for x in r));self.assertIn(1,t.reset_ids)
 def test_two_clear_items_keep_distinct_ids(self):
  t=ProductContinuity()
  for i in range(3):r=t.step(i,[item(1,100+i),item(2,200-i)])
  self.assertEqual(len({x['continuity_id'] for x in r}),2);self.assertTrue(all(x['continuity_id'] is not None for x in r))
 def test_two_tracks_competing_for_one_detection_abstain(self):
  t=ProductContinuity()
  for i in range(3):t.step(i,[item(1,100),item(2,116)])
  r=t.step(3,[item(1,108)])[0]
  self.assertIsNone(r['continuity_id']);self.assertEqual(r['continuity_status'],'uncertain');self.assertEqual(t.reset_ids,{1,2})
 def test_ambiguity_requires_fresh_confirmation(self):
  t=ProductContinuity()
  for i in range(3):t.step(i,[item()])
  t.step(3,[item(1),item(2)])
  self.assertIsNone(t.step(4,[item()])[0]['continuity_id'])
 def test_input_rows_are_never_modified(self):
  p=[item(None)];old=copy.deepcopy(p);ProductContinuity().step(0,p);self.assertEqual(p,old)
 def test_nonincreasing_frames_and_bad_boxes_rejected(self):
  t=ProductContinuity();t.step(0,[])
  with self.assertRaises(ValueError):t.step(0,[])
  with self.assertRaises(ValueError):ProductContinuity().step(0,[dict(track_id=1,box=[10,10,5,20])])
if __name__=='__main__':unittest.main()
