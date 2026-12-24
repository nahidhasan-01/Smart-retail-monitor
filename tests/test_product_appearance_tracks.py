"""Image-supported continuation must stop on loss, appearance change or expiry."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from product_appearance_tracks import AppearanceTracks, FlowPolicy


class AppearanceTrackTests(unittest.TestCase):
    def image(self,x=50,visible=True,color=None):
        image=np.full((240,320,3),35,np.uint8)
        if visible:
            patch=np.random.default_rng(3).integers(40,240,(60,60,3),dtype=np.uint8)
            if color is not None:patch[:]=color
            image[70:130,x:x+60]=patch
        return image

    def test_tracks_real_translation_without_copying_a_detection_score(self):
        tracker=AppearanceTracks(24);tracker.step(0,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        output=tracker.step(1,self.image(54),[]);self.assertEqual(len(output),1)
        self.assertEqual(output[0]['observation_kind'],'optical_flow');self.assertNotIn('confidence',output[0])
        self.assertAlmostEqual(output[0]['box'][0],54,delta=1)
        self.assertEqual(output[0]['detector_frame'],0)

    def test_fully_hidden_object_has_no_filled_box(self):
        tracker=AppearanceTracks(24);tracker.step(0,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        self.assertEqual(tracker.step(1,self.image(visible=False),[]),[])

    def test_appearance_change_is_rejected(self):
        tracker=AppearanceTracks(24);tracker.step(0,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        self.assertEqual(tracker.step(1,self.image(color=[0,0,255]),[]),[])

    def test_no_detection_no_track_and_no_timed_alert(self):
        tracker=AppearanceTracks(24)
        for index in range(20):self.assertEqual(tracker.step(index,self.image(),[]),[])

    def test_expired_detector_anchor_is_not_extended(self):
        tracker=AppearanceTracks(24,FlowPolicy(maximum_detector_gap_seconds=.05))
        tracker.step(0,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        self.assertEqual(len(tracker.step(1,self.image(51),[])),1)
        self.assertEqual(tracker.step(2,self.image(52),[]),[])

    def test_dropped_frame_rejected_instead_of_using_stale_image(self):
        tracker=AppearanceTracks(24);tracker.step(0,self.image(),[])
        with self.assertRaises(ValueError):tracker.step(2,self.image(),[])

    def test_fresh_detection_retains_identity_when_flow_texture_is_missing(self):
        tracker=AppearanceTracks(24);image=self.image(color=[20,180,220])
        first=tracker.step(0,image,[dict(box=[50,70,110,130],confidence=.8)])
        second=tracker.step(1,image,[dict(box=[51,70,111,130],confidence=.8)])
        self.assertEqual(first[0]['id'],second[0]['id']);self.assertEqual(second[0]['observation_kind'],'detector')
        self.assertEqual(tracker.step(2,self.image(visible=False),[]),[])

    def test_short_reidentification_gap_does_not_fill_missing_boxes(self):
        tracker=AppearanceTracks(24);first=tracker.step(0,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        self.assertEqual(tracker.step(1,self.image(visible=False),[]),[])
        self.assertEqual(tracker.step(2,self.image(visible=False),[]),[])
        observed=tracker.step(3,self.image(55),[dict(box=[55,70,115,130],confidence=.85)])
        self.assertEqual(observed[0]['id'],first[0]['id']);self.assertEqual(observed[0]['observation_kind'],'detector')

    def test_fast_motion_requires_fresh_detection_and_matching_appearance(self):
        tracker=AppearanceTracks(24);first=tracker.step(0,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        observed=tracker.step(1,self.image(105),[dict(box=[105,70,165,130],confidence=.85)])
        self.assertEqual(observed[0]['id'],first[0]['id'])

    def test_expired_identity_memory_assigns_new_id(self):
        tracker=AppearanceTracks(24);first=tracker.step(0,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        for index in range(1,13):self.assertEqual(tracker.step(index,self.image(visible=False),[]),[])
        observed=tracker.step(13,self.image(),[dict(box=[50,70,110,130],confidence=.8)])
        self.assertNotEqual(observed[0]['id'],first[0]['id'])


if __name__=='__main__':unittest.main()
