import unittest
from build_shopping_baskets_audit_v1 import validate
class BasketAuditTests(unittest.TestCase):
 def row(self,**kwargs):
  r=dict(index=0,group='g0',split='train',human_verified=False,ai_reviewed=True,decision='retain',product_class_complete=True,boxes_xyxy_normalized=[[.1,.2,.4,.6]]);r.update(kwargs);return r
 def test_valid_complete(self):self.assertTrue(validate([self.row()]))
 def test_related_group_cannot_cross_split(self):
  with self.assertRaises(ValueError):validate([self.row(),self.row(index=1,split='test')])
 def test_excluded_not_negative(self):
  with self.assertRaises(ValueError):validate([self.row(decision='exclude')])
 def test_no_fabricated_human_review(self):
  with self.assertRaises(ValueError):validate([self.row(human_verified=True)])
 def test_bad_box(self):
  with self.assertRaises(ValueError):validate([self.row(boxes_xyxy_normalized=[[0,0,1.1,1]])])
 def test_duplicate_review_index(self):
  with self.assertRaises(ValueError):validate([self.row(),self.row()])
if __name__=='__main__':unittest.main()
