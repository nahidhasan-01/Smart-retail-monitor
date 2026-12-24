"""Prevent crop fragments becoming negatives or losing object instances."""
import unittest
from merl_crop_training_v1 import crop_labels
class CropTrainingTests(unittest.TestCase):
 def test_translate_both_classes(self):
  r=dict(hands=[[420,180,450,210]],products=[[460,200,480,230]])
  self.assertEqual(crop_labels(r,(408,168,920,680)),[(0,[12,12,42,42]),(1,[52,32,72,62])])
 def test_crossing_target_rejects_entire_crop(self):
  for box in [[400,180,450,210],[420,160,450,210],[900,180,930,210],[420,660,450,690]]:
   self.assertIsNone(crop_labels(dict(hands=[],products=[box]),(408,168,920,680)))
 def test_no_overlap_is_valid_negative(self):
  self.assertEqual(crop_labels(dict(hands=[[1,1,20,20]],products=[[100,100,150,150]]),(408,168,920,680)),[])
 def test_touching_boundary_without_intersection(self):
  self.assertEqual(crop_labels(dict(hands=[],products=[[400,200,408,250]]),(408,168,920,680)),[])
 def test_exactly_contained_edge_preserved(self):
  self.assertEqual(crop_labels(dict(hands=[],products=[[408,168,430,190]]),(408,168,920,680)),[(1,[0,0,22,22])])
 def test_adjacent_instances_preserved(self):
  boxes=[[420,200,450,230],[451,200,480,230]]
  self.assertEqual(len(crop_labels(dict(hands=[],products=boxes),(408,168,920,680))),2)
if __name__=='__main__':unittest.main()
