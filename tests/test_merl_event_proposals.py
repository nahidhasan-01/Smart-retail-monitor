import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from merl_event_proposals import ShelfMotionProposer

def row(y,cid=1,p=2):
    return dict(continuity_id=cid,linked_person_id=p,box=[100,y-10,120,y+10])

class EventTests(unittest.TestCase):
    def run_motion(self,ys):
        engine=ShelfMotionProposer();events=[]
        for f,y in enumerate(ys):events.extend(engine.step(f,[] if y is None else [row(y)]))
        return events
    def test_pickup_and_reverse(self):
        events=self.run_motion([350]*3+[390]*3+[430]*3+[390]*3+[350]*3)
        self.assertEqual([r['kind'] for r in events],['pickup_candidate','shelf_return_candidate'])
        self.assertTrue(all(not r['outcome_verified'] for r in events))
    def test_disappearance_is_not_return(self):
        self.assertEqual(self.run_motion([430]*10+[None]*15),[])
    def test_static_held_item_is_not_pickup(self):
        self.assertEqual(self.run_motion([430]*100),[])
    def test_long_gap_resets(self):
        self.assertEqual(self.run_motion([350]*4+[None]*4+[430]*4),[])
    def test_unconfirmed_or_unlinked_ignored(self):
        e=ShelfMotionProposer()
        for f in range(12):self.assertEqual(e.step(f,[row(350 if f<6 else 430,None,2),row(350 if f<6 else 430,1,None)]),[])
    def test_person_switch_resets(self):
        e=ShelfMotionProposer();events=[]
        for f in range(9):events+=e.step(f,[row(350 if f<4 else 430,p=2 if f<4 else 3)])
        self.assertEqual(events,[])
    def test_fragments_not_joined(self):
        e=ShelfMotionProposer();events=[]
        for f in range(9):events+=e.step(f,[row(350 if f<4 else 430,cid=1 if f<4 else 2)])
        self.assertEqual(events,[])
    def test_jitter_and_insufficient_dwell(self):
        self.assertEqual(self.run_motion([365,375,365,375,405,415,405,415]),[])
    def test_old_origin_expires(self):
        self.assertEqual(self.run_motion([350]*3+[390]*100+[430]*3),[])
    def test_duplicate_and_frame_order_rejected(self):
        e=ShelfMotionProposer()
        with self.assertRaises(ValueError):e.step(0,[row(350),row(350)])
        with self.assertRaises(ValueError):e.step(0,[])
if __name__=='__main__':unittest.main()
