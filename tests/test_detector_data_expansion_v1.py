"""Guard reserved subjects, domain scope and provisional annotations."""
import unittest,copy
from build_detector_data_expansion_v1 import validate
class ExpansionValidation(unittest.TestCase):
 def row(self,**kwargs):
  r=dict(domain='merl',subject='3',source='video3.mp4',frame=100,split='train',width=920,height=680,products=[[420,340,450,365]],human_verified=False,ai_reviewed=True,hand_complete=False,joint_complete=False)
  r.update(kwargs);return r
 def test_accept_product_only(self):self.assertTrue(validate([self.row()]))
 def test_subject_split_overlap(self):
  with self.assertRaises(ValueError):validate([self.row(),self.row(frame=200,split='reserved_check')])
 def test_final_reserved_subject_protected(self):
  with self.assertRaises(ValueError):validate([self.row(subject='35')])
 def test_duplicate_sample(self):
  with self.assertRaises(ValueError):validate([self.row(),self.row()])
 def test_unknown_hands_cannot_be_claimed_complete(self):
  with self.assertRaises(ValueError):validate([self.row(hand_complete=True)])
 def test_no_fabricated_human_review(self):
  with self.assertRaises(ValueError):validate([self.row(human_verified=True)])
 def test_invalid_product_boxes(self):
  for boxes in [[[1,2,1,3]],[[1,2,930,4]],[[float('nan'),2,3,4]]]:
   with self.assertRaises(ValueError):validate([self.row(products=boxes)])
 def test_phone_cannot_be_independent_check(self):
  with self.assertRaises(ValueError):validate([self.row(domain='phone',subject='IMG_1467',split='reserved_check',session_group='unconfirmed_recording_session')])
 def test_phone_related_development_valid(self):
  self.assertTrue(validate([self.row(domain='phone',subject='IMG_1467',split='related_development_train',session_group='unconfirmed_recording_session')]))
if __name__=='__main__':unittest.main()
