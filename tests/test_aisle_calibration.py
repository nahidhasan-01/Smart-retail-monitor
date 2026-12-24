"""Regression checks for duplicate suppression and one-to-one product scoring."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibrate_aisle_products import suppress,measure

class CalibrationTests(unittest.TestCase):
    def test_keep_distinct_items_remove_duplicate(self):
        boxes=[[0,0,10,10],[1,0,11,10],[20,0,30,10]]
        self.assertEqual(suppress(boxes,[.9,.8,.7],.5,.35),[0,2])
    def test_confidence_filters_before_suppression(self):
        self.assertEqual(suppress([[0,0,10,10],[20,0,30,10]],[.1,.9],.5,.35),[1])
    def test_do_not_credit_duplicate_twice(self):
        frames=[dict(boxes=[[0,0,10,10],[1,0,11,10]],scores=[.9,.8],targets=[[0,0,10,10]])]
        result=measure(frames,.5,1.0)
        self.assertEqual((result['tp'],result['fp'],result['fn']),(1,1,0))
    def test_negative_frame_penalizes_false_positive(self):
        result=measure([dict(boxes=[[0,0,10,10]],scores=[.9],targets=[])],.5,.35)
        self.assertEqual((result['tp'],result['fp'],result['fn']),(0,1,0))
        self.assertEqual(result['f1'],0)

if __name__=='__main__':unittest.main()
