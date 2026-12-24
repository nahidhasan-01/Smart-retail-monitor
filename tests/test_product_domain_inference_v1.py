"""Single-class products must not be confused with old class0 hands."""
import unittest
from product_domain_inference_v1 import product_rows,development_gate
class ProductDomainTests(unittest.TestCase):
 def test_old_hand_class_filtered_before_remap(self):
  rows,bad=product_rows([[10,20,30,40,.9,0],[50,60,80,100,.8,1]],1,(0,0,920,680),920,680,'full')
  self.assertEqual(len(rows),1);self.assertEqual(rows[0]['box'],[50,60,80,100]);self.assertEqual(rows[0]['class_id'],1)
 def test_new_single_class_mapped_explicitly(self):
  rows,_=product_rows([[10,20,30,40,.8,0]],0,(408,168,920,680),920,680,'tile_408_168')
  self.assertEqual(rows[0]['box'],[418,188,438,208]);self.assertEqual(rows[0]['class_id'],1)
 def test_crop_edge_product_rejected(self):
  rows,bad=product_rows([[1,30,40,60,.8,0]],0,(408,168,920,680),920,680,'tile_408_168')
  self.assertEqual(rows,[]);self.assertEqual(len(bad),1)
 def test_neighboring_products_remain_separate(self):
  rows,_=product_rows([[10,20,30,40,.8,0],[31,20,51,40,.7,0]],0,(0,0,920,680),920,680,'full')
  self.assertEqual(len(rows),2)
 def test_gate_requires_change(self):self.assertFalse(development_gate(dict(tp=5,fp=2),dict(tp=5,fp=2)))
 def test_gate_rejects_more_false_boxes(self):self.assertFalse(development_gate(dict(tp=5,fp=2),dict(tp=6,fp=3)))
 def test_gate_rejects_fewer_matches(self):self.assertFalse(development_gate(dict(tp=5,fp=2),dict(tp=4,fp=0)))
 def test_gate_accepts_less_false_boxes_with_same_matches(self):self.assertTrue(development_gate(dict(tp=5,fp=2),dict(tp=5,fp=1)))
if __name__=='__main__':unittest.main()
