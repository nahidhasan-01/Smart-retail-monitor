import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from merl_fullframe_data import validate

def row(subject,frame=100):
 return dict(subject=subject,source=f'videos/{subject}_1_crop.mp4',frame=frame,image_sha256=f'{subject}_{frame}',ai_reviewed=True,human_verified=False,joint_complete=True,hands=[[400,300,430,330]],products=[[420,310,450,350]])

class FullframeDataTests(unittest.TestCase):
 def test_subject_separation(self):
  self.assertEqual(validate([row('10')],[row('33')])['training_subjects'],['10'])
  check=row('10',200);check['source']='videos/10_2_crop.mp4'
  with self.assertRaisesRegex(ValueError,'leakage'):validate([row('10')],[check])
 def test_partial_frame_not_joint_background(self):
  r=row('10');r['joint_complete']=False
  with self.assertRaisesRegex(ValueError,'Partial'):validate([r],[row('33')])
 def test_duplicate_hash_across_subjects(self):
  a=row('10');b=row('33');b['image_sha256']=a['image_sha256']
  with self.assertRaisesRegex(ValueError,'Duplicate'):validate([a],[b])
 def test_invalid_fullframe_coordinates(self):
  for box in ([0,0,921,100],[10,20,5,30],[0,0,float('nan'),30]):
   a=row('10');a['hands']=[box]
   with self.assertRaises(ValueError):validate([a],[row('33')])
 def test_empty_clear_frame_and_provenance(self):
  a=row('10');a.update(hands=[],products=[]);validate([a],[row('33')])
  a['human_verified']=True
  with self.assertRaisesRegex(ValueError,'provenance'):validate([a],[row('33')])
if __name__=='__main__':unittest.main()
