import sys,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import savemat
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from merl_action_labels import read_intervals,active_slots
class MerlLabelTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.path=Path(self.tmp.name)/'label.mat';self.cells=np.empty((5,1),dtype=object)
  for i in range(5):self.cells[i,0]=np.empty((0,2))
 def read(self,count=10,base=1):savemat(self.path,{'tlabs':self.cells});return read_intervals(self.path,count,base)
 def test_inclusive_one_based_boundaries(self):
  self.cells[0,0]=np.array([[1,3]]);r=self.read();self.assertEqual(active_slots(r,0),[1]);self.assertEqual(active_slots(r,2),[1]);self.assertEqual(active_slots(r,3),[]);self.assertEqual(r[0]['raw_start'],1)
 def test_overlaps_preserved(self):
  self.cells[0,0]=np.array([[1,4]]);self.cells[1,0]=np.array([[4,5]]);self.assertEqual(active_slots(self.read(),3),[1,2])
 def test_empty_cells(self):self.assertEqual(self.read(),[])
 def test_single_frame_and_zero_base(self):
  self.cells[4,0]=np.array([[0,0]]);self.assertEqual(active_slots(self.read(base=0),0),[5])
 def test_invalid_intervals_rejected(self):
  for pair in [[0,2],[4,3],[1,11],[1.5,3],[1,float('nan')]]:
   with self.subTest(pair=pair):
    self.cells[0,0]=np.array([pair])
    with self.assertRaises(ValueError):self.read()
 def test_bad_cell_shape_rejected(self):
  self.cells[0,0]=np.array([[1,2,3]])
  with self.assertRaises(ValueError):self.read()
if __name__=='__main__':unittest.main()
