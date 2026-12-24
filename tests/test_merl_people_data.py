import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_merl_people import validate_rows
class PersonDataGuardTests(unittest.TestCase):
 def rows(self):return [dict(subject='10',split='train',source='10.mp4',frame=100,image_sha256='a',ai_reviewed=True,human_verified=False,boxes_xyxy=[[100,200,300,500]]),dict(subject='32',split='check',source='32.mp4',frame=100,image_sha256='b',ai_reviewed=True,human_verified=False,boxes_xyxy=[[200,200,400,500]])]
 def test_subject_leakage_rejected(self):
  rows=self.rows();rows[1]['subject']='10'
  with self.assertRaises(ValueError):validate_rows(rows)
 def test_duplicate_image_content_rejected(self):
  rows=self.rows();rows[1]['image_sha256']='a'
  with self.assertRaises(ValueError):validate_rows(rows)
 def test_unreviewed_image_rejected(self):
  rows=self.rows();rows[1]['ai_reviewed']=False
  with self.assertRaises(ValueError):validate_rows(rows)
 def test_nonfinite_and_outside_boxes_rejected(self):
  for box in [[-1,2,100,200],[1,2,921,200],[1,2,float('nan'),200],[100,2,20,200]]:
   with self.subTest(box=box):
    rows=self.rows();rows[1]['boxes_xyxy']=[box]
    with self.assertRaises(ValueError):validate_rows(rows)
 def test_same_subject_multiple_takes_cannot_cross_split(self):
  rows=self.rows();rows[1].update(subject='10',source='10_2.mp4')
  with self.assertRaises(ValueError):validate_rows(rows)
if __name__=='__main__':unittest.main()
