"""A larger replay set must not hide losses on an earlier or separate source panel."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_personal_bags_v2 import extended_gate


class BagReplayGateTests(unittest.TestCase):
    def result(self):
        return dict(recovered_table_targets=16,matched_backpacks=10,
                    summary={k:dict(tp=4,fp=0,fn=0) for k in ['phone_training_fit','public_regression','public_negative_regression','video_negative_regression']},
                    rows=[dict(id='COCO_000000000572',role='regression',counts=dict(tp=1,fp=0,fn=0),targets=[dict(class_id=28)],matches=[dict(target=0)]),
                          dict(id='COCO_val2017_123456',role='regression',counts=dict(tp=1,fp=0,fn=0),targets=[dict(class_id=26)],matches=[dict(target=0)]),
                          dict(id='BASKET_1',role='regression',counts=dict(tp=0,fp=0,fn=0),targets=[],matches=[])])

    def test_combined_gain_cannot_hide_loss_on_original_public_panel(self):
        baseline=self.result();candidate=copy.deepcopy(baseline)
        candidate['rows'][0].update(counts=dict(tp=0,fp=0,fn=1),matches=[])
        candidate['rows'][1]['counts']['tp']=3
        checks,_=extended_gate(baseline,candidate)
        self.assertFalse(checks['original_public_regression_matches_do_not_decrease'])

    def test_new_basket_false_detection_fails_even_if_other_negatives_improve(self):
        baseline=self.result();candidate=copy.deepcopy(baseline)
        candidate['rows'][2]['counts']['fp']=1
        checks,_=extended_gate(baseline,candidate)
        self.assertFalse(checks['fresh_baskets_have_zero_false_bag_boxes'])

    def test_suitcase_loss_is_separate_from_other_bag_matches(self):
        baseline=self.result();candidate=copy.deepcopy(baseline)
        candidate['rows'][0]['matches']=[]
        checks,_=extended_gate(baseline,candidate)
        self.assertFalse(checks['suitcase_matches_do_not_decrease'])


if __name__=='__main__':unittest.main()
