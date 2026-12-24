"""Ordered image-supported evidence, basket exclusion and missing-evidence guards."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bag_placement_review_v3 import BagPlacementReviewer, basket_conflict, opening_contact


class BagReviewTests(unittest.TestCase):
    def test_small_bag_box_inside_large_basket_is_conflicting_despite_low_iou(self):
        self.assertTrue(basket_conflict([100,100,130,130],[50,50,250,250]))

    def test_separate_adjacent_bag_is_not_a_basket_conflict(self):
        self.assertFalse(basket_conflict([260,100,290,170],[50,50,250,250]))

    def test_long_product_can_touch_opening_before_its_center_enters(self):
        self.assertTrue(opening_contact([170,160,200,210],[160,200,220,240]))
        self.assertFalse(opening_contact([170,140,200,190],[160,200,220,240]))

    def run_sequence(self,*,basket=False,empty=False,visible_after=False,missing_bag=False,missing_hand=False,unsupported_flow=False):
        reviewer=BagPlacementReviewer(10)
        for frame in range(18):
            before=frame<5;contact=5<=frame<9;after=frame>=9
            point=[180,155] if before else [180,210] if contact else [180,175]
            person=dict(track_id=1,box=[80,20,250,320],wrists={'left':[*point,.95]},hips={})
            if after and missing_hand:person['wrists']={}
            product=[]
            if not empty and (not after or visible_after):
                px,py=point if not after else [180,210]
                row=dict(id=1,box=[px-10,py-10,px+10,py+10],observation_kind='detector',detector_confidence=.8,detector_frame=frame)
                if unsupported_flow:row.update(observation_kind='optical_flow',detector_frame=0,flow_evidence=None)
                product=[row]
            bag=dict(id=9,box=[160,200,220,280],observation_kind='detector',detector_confidence=.8,detector_frame=frame)
            bags=[] if missing_bag and after else [bag]
            baskets=[dict(box=[150,190,230,290])] if basket else []
            reviewer.step(frame,[person],product,bags,baskets)
        return reviewer

    def test_ordered_observation_sequence_produces_one_review_cue(self):
        reviewer=self.run_sequence();self.assertEqual(len(reviewer.events),1)
        event=reviewer.events[0];self.assertTrue(event['audible_eligible']);self.assertFalse(event['verified_insertion'])
        self.assertGreaterEqual(event['time_seconds'],1.3);self.assertTrue(event['evidence_frames']['outside']);self.assertEqual(event['kind'],'possible_bag_placement')

    def test_basket_placement_is_quiet(self):self.assertEqual(self.run_sequence(basket=True).events,[])
    def test_empty_hand_in_bag_is_quiet(self):self.assertEqual(self.run_sequence(empty=True).events,[])
    def test_still_visible_product_is_quiet(self):self.assertEqual(self.run_sequence(visible_after=True).events,[])
    def test_lost_bag_is_quiet(self):self.assertEqual(self.run_sequence(missing_bag=True).events,[])
    def test_hidden_hand_is_quiet(self):self.assertEqual(self.run_sequence(missing_hand=True).events,[])
    def test_unsupported_invented_tracking_boxes_are_rejected(self):self.assertEqual(self.run_sequence(unsupported_flow=True).events,[])

    def test_short_observation_cannot_jump_directly_to_contact(self):
        reviewer=BagPlacementReviewer(10)
        for frame in range(15):
            person=dict(track_id=1,box=[80,20,250,320],wrists={'left':[180,210 if frame<3 else 175,.95]})
            product=[dict(id=1,box=[170,200,190,220],observation_kind='detector',detector_confidence=.8,detector_frame=frame)] if frame<3 else []
            bag=dict(id=9,box=[160,200,220,280],observation_kind='detector',detector_confidence=.8,detector_frame=frame)
            reviewer.step(frame,[person],product,[bag],[])
        self.assertEqual(reviewer.events,[])

    def test_two_overlapping_people_cannot_claim_one_product(self):
        reviewer=BagPlacementReviewer(10)
        for frame in range(18):
            people=[dict(track_id=identifier,box=[80,20,250,320],wrists={'left':[180,155 if frame<5 else 210,.95]}) for identifier in [1,2]]
            product=[dict(id=1,box=[170,145,190,165],observation_kind='detector',detector_confidence=.8,detector_frame=frame)]
            bag=[dict(id=9,box=[160,200,220,280],observation_kind='detector',detector_confidence=.8,detector_frame=frame)]
            reviewer.step(frame,people,product,bag,[])
        self.assertEqual(reviewer.events,[])

    def test_backward_time_rejected(self):
        reviewer=BagPlacementReviewer(10);reviewer.step(1,[],[],[],[])
        with self.assertRaises(ValueError):reviewer.step(1,[],[],[],[])


if __name__=='__main__':unittest.main()
