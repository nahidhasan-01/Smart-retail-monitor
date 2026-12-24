"""Synthetic observation sequences verify rules; these are not video accuracy tests."""
from copy import deepcopy
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from placement_events_v1 import PlacementReviewer,VisibleTracks,match_pose

def sequence(kind='bag'):
    frames=[]
    # Continuous visible held product, gradual entry, multiple contact samples,
    # then disappearance with a visible wrist withdrawing from the region.
    xs=[180]*8+list(range(184,241,4))+[240]*5
    for x in xs:frames.append((x,250,True))
    frames.extend([(350,170,False)]*10)
    rows=[]
    for i,(x,y,held) in enumerate(frames):
        person=dict(box=[80,30,390,460],track_id=1,wrists={'left':[x,y,.95]},hips={})
        bags=[dict(box=[220,210,300,310],confidence=.9)] if kind=='bag' else []
        if kind=='pocket':person['hips']={'left':[260,240,.9]}
        product=[dict(box=[x-10,y-10,x+10,y+10],confidence=.9)] if held else []
        rows.append(dict(frame=i*3,people=[person],products=product,bags=bags,baskets=[]))
    return rows

def run(rows):
    reviewer=PlacementReviewer(640,480,24)
    for row in rows:reviewer.step(**row)
    return reviewer

class PlacementEventTests(unittest.TestCase):
    def test_ordered_bag_sequence_is_only_an_unverified_review_proposal(self):
        events=run(sequence()).events;self.assertEqual(len(events),1)
        event=events[0];self.assertEqual(event['kind'],'possible_bag_placement');self.assertTrue(event['audible_eligible']);self.assertFalse(event['verified_insertion']);self.assertEqual(event['person_track_id'],1)
    def test_pocket_region_sequence_is_uncertain_and_has_no_sound_eligibility(self):
        events=run(sequence('pocket')).events;self.assertEqual(len(events),1)
        self.assertEqual(events[0]['kind'],'uncertain_pocket_interaction');self.assertFalse(events[0]['audible_eligible'])
    def test_empty_hand_movements_never_make_events(self):
        rows=sequence()
        for row in rows:row['products']=[]
        self.assertEqual(run(rows).events,[])
    def test_product_disappearance_without_bag_or_pocket_contact_is_insufficient(self):
        rows=sequence()
        for row in rows:row['bags']=[]
        self.assertEqual(run(rows).events,[])
    def test_product_visible_again_before_followup_cancels_the_candidate(self):
        rows=sequence()
        for row in rows[-7:]:row['products']=[dict(box=[340,160,360,180],confidence=.9)]
        self.assertEqual(run(rows).events,[])
    def test_lost_bag_during_followup_is_uncertain_without_event(self):
        rows=sequence()
        for row in rows[-10:]:row['bags']=[]
        self.assertEqual(run(rows).events,[])
    def test_lost_wrist_or_person_identity_does_not_bridge_an_occlusion(self):
        for field in ['wrists','track_id']:
            rows=sequence()
            for row in rows[-10:]:row['people'][0][field]={} if field=='wrists' else None
            self.assertEqual(run(rows).events,[])
    def test_basket_contact_suppresses_bag_review(self):
        rows=sequence()
        for row in rows:row['baskets']=[dict(box=[210,200,310,320],confidence=.9)]
        self.assertEqual(run(rows).events,[])
    def test_overlapping_customers_and_edge_clipping_suppress_events(self):
        for mode in ['overlap','edge']:
            rows=sequence()
            for row in rows:
                if mode=='overlap':row['people'].append(dict(box=[90,30,395,460],track_id=2,wrists={},hips={}))
                else:row['people'][0]['box'][0]=0
            self.assertEqual(run(rows).events,[])
    def test_low_confidence_hand_product_cannot_arm_event(self):
        rows=sequence()
        for row in rows:
            for product in row['products']:product['confidence']=.44
        self.assertEqual(run(rows).events,[])
    def test_multiple_products_near_one_hand_remain_ambiguous(self):
        rows=sequence()
        for row in rows:
            if row['products']:
                extra=deepcopy(row['products'][0]);extra['box']=[v+3 for v in extra['box']];row['products'].append(extra)
        self.assertEqual(run(rows).events,[])
    def test_time_jump_invalidates_prior_contact(self):
        rows=sequence()
        for row in rows[-10:]:row['frame']+=100
        self.assertEqual(run(rows).events,[])
    def test_pose_matching_does_not_assign_one_pose_to_two_people(self):
        people=[dict(box=[10,10,100,200],track_id=1),dict(box=[10,10,100,200],track_id=2)]
        poses=[dict(box=[10,10,100,200],keypoints=[[20,20,.9]]*17)]
        result=match_pose(people,poses);self.assertEqual(sum(bool(p['wrists']) for p in result),1)
    def test_unordered_frames_and_invalid_boxes_are_rejected(self):
        r=PlacementReviewer(640,480,24);r.step(0,[],[],[],[])
        with self.assertRaises(ValueError):r.step(0,[],[],[],[])
        with self.assertRaises(ValueError):r.step(3,[],[dict(box=[0,0,0,1],confidence=.9)],[],[])

if __name__=='__main__':unittest.main()
