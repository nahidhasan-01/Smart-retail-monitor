import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from merl_tiled_inference import tile_windows,lift_detection,merge_detections

def detection(box,score=.8,cls=0,origin='full'):return dict(box=box,confidence=score,class_id=cls,origin=origin)

class TilingTests(unittest.TestCase):
 def test_merl_grid_complete_coverage(self):
  windows=tile_windows(920,680);self.assertEqual(len(windows),4);self.assertEqual(len(set(windows)),4)
  self.assertTrue(all(any(a<=x<c and b<=y<d for a,b,c,d in windows) for x in range(920) for y in (0,167,168,511,512,679)))
  self.assertIn((408,168,920,680),windows)
 def test_small_image_and_nonstandard_coverage(self):
  self.assertEqual(tile_windows(300,200),[(0,0,300,200)])
  for a,b,c,d in tile_windows(1024,768):self.assertTrue(0<=a<c<=1024 and 0<=b<d<=768)
 def test_invalid_grid_parameters(self):
  for args in [(0,680),(920,680,0),(920,680,512,1)]:
   with self.assertRaises(ValueError):tile_windows(*args)
 def test_coordinate_translation(self):
  r=lift_detection([20,30,40,60],.8,1,(408,168,920,680),920,680,'tile')
  self.assertEqual(r['box'],[428,198,448,228])
 def test_internal_edges_rejected(self):
  self.assertIsNone(lift_detection([0,30,25,60],.8,0,(408,168,920,680),920,680,'tile'))
  self.assertIsNone(lift_detection([490,30,512,60],.8,0,(0,0,512,512),920,680,'tile'))
 def test_real_image_edges_retained(self):
  self.assertIsNotNone(lift_detection([0,0,20,25],.8,0,(0,0,512,512),920,680,'tile'))
  self.assertIsNotNone(lift_detection([490,490,512,512],.8,1,(408,168,920,680),920,680,'tile'))
 def test_invalid_prediction_rejected(self):
  for box,score,cls in [([0,0,513,10],.8,0),([0,0,10,10],float('nan'),0),([0,0,10,10],.8,7)]:
   with self.assertRaises(ValueError):lift_detection(box,score,cls,(0,0,512,512),920,680,'tile')
 def test_duplicates_suppressed_with_provenance(self):
  raw=[detection([100,100,130,130]),detection([101,101,131,131],.9,origin='tile')];kept,suppressed=merge_detections(raw)
  self.assertEqual(len(kept),1);self.assertEqual(kept[0]['origin'],'tile');self.assertEqual(suppressed[0]['raw_candidate_index'],0);self.assertNotIn('raw_candidate_index',raw[0])
 def test_different_classes_and_adjacent_items_preserved(self):
  rows=[detection([100,100,130,130]),detection([100,100,130,130],cls=1),detection([132,100,162,130],cls=1)]
  self.assertEqual(len(merge_detections(rows)[0]),3)
 def test_full_frame_tie_priority_and_no_synthetic_boxes(self):
  kept,_=merge_detections([detection([101,101,131,131],origin='tile'),detection([100,100,130,130])])
  self.assertEqual(kept[0]['origin'],'full');self.assertEqual(kept[0]['box'],[100,100,130,130]);self.assertEqual(merge_detections([]),([],[]))
if __name__=='__main__':unittest.main()
