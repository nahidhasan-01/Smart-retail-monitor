import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from product_rescue_v3 import fuse


class RescueTests(unittest.TestCase):
    def test_primary_boxes_and_scores_are_preserved(self):
        primary=[dict(box=[10,10,40,40],confidence=.3)]
        rows=fuse(primary,[dict(box=[9,9,41,41],confidence=.99)])
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['box'],primary[0]['box']);self.assertEqual(rows[0]['confidence'],.3)
        self.assertNotIn('prediction_origin',primary[0])

    def test_strong_separate_rescue_is_admitted(self):
        rows=fuse([dict(box=[10,10,40,40],confidence=.8)],[dict(box=[80,80,110,110],confidence=.9)])
        self.assertEqual(len(rows),2);self.assertEqual(rows[1]['prediction_origin'],'rescue_detector')

    def test_weak_new_hand_candidate_is_not_added(self):
        self.assertEqual(fuse([],[dict(box=[10,10,40,40],confidence=.4)]),[])

    def test_small_fragment_inside_existing_product_is_not_duplicated(self):
        rows=fuse([dict(box=[10,10,100,100],confidence=.5)],[dict(box=[40,40,55,55],confidence=.9)])
        self.assertEqual(len(rows),1)

    def test_two_rescue_crops_cannot_duplicate_one_object(self):
        rows=fuse([],[dict(box=[10,10,40,40],confidence=.9),dict(box=[11,11,39,39],confidence=.8)])
        self.assertEqual(len(rows),1)


if __name__=='__main__':unittest.main()
