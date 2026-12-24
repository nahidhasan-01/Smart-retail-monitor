"""Reject bag annotation leakage and regressions before any candidate is considered."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_personal_bags_v1 import validate_manifest
from train_personal_bags_v1 import match_boxes, fixed_gate


class PersonalBagDatasetTests(unittest.TestCase):
    def row(self):
        return dict(id='a',group='phone-session',role='train',image_sha256='image-a',
                    annotation_origin='ai_visual_review',status='ai_reviewed',width=960,height=390,
                    boxes=[dict(class_id=26,xyxy=[100,20,180,100])])

    def test_related_phone_recordings_cannot_cross_roles(self):
        first=self.row();second=dict(first,id='b',role='regression',image_sha256='image-b')
        with self.assertRaises(ValueError):validate_manifest([first,second])

    def test_duplicate_images_cannot_cross_source_groups_and_roles(self):
        first=self.row();second=dict(first,id='b',role='regression',group='another-source')
        with self.assertRaises(ValueError):validate_manifest([first,second])

    def test_pending_annotations_are_rejected(self):
        row=self.row();row['status']='pending'
        with self.assertRaises(ValueError):validate_manifest([row])

    def test_geometry_must_remain_inside_the_annotated_crop(self):
        for box in [[100,20,180,400],[100,20,100,100],[100,float('nan'),180,100]]:
            row=self.row();row['boxes'][0]['xyxy']=box
            with self.subTest(box=box),self.assertRaises(ValueError):validate_manifest([row])

    def test_baskets_are_not_valid_personal_bag_targets(self):
        row=self.row();row['boxes'][0]['class_id']=0
        with self.assertRaises(ValueError):validate_manifest([row])

    def test_ai_annotations_keep_explicit_development_roles(self):
        self.assertEqual(validate_manifest([self.row()]),{'phone-session':'train'})


class PersonalBagEvaluationTests(unittest.TestCase):
    def test_duplicate_predictions_cannot_count_as_two_detected_bags(self):
        targets=[dict(xyxy=[10,10,50,50])]
        predictions=[dict(box=[10,10,50,50],confidence=.8),dict(box=[11,11,49,49],confidence=.7)]
        counts,matches=match_boxes(targets,predictions)
        self.assertEqual(counts,dict(tp=1,fp=1,fn=0));self.assertEqual(len(matches),1)

    def test_nonoverlapping_prediction_is_a_false_box_and_a_miss(self):
        counts,_=match_boxes([dict(xyxy=[10,10,50,50])],[dict(box=[60,60,90,90],confidence=.9)])
        self.assertEqual(counts,dict(tp=0,fp=1,fn=1))

    def test_table_improvement_cannot_hide_regression_on_public_bags(self):
        baseline=dict(recovered_table_targets=0,matched_backpacks=10,summary={
            'phone_training_fit':dict(tp=10,fp=0),'public_regression':dict(tp=12,fp=0),
            'public_negative_regression':dict(tp=0,fp=0),'video_negative_regression':dict(tp=0,fp=0)})
        candidate=copy.deepcopy(baseline);candidate['recovered_table_targets']=16
        candidate['summary']['public_regression']['tp']=11
        checks=fixed_gate(baseline,candidate)
        self.assertTrue(checks['missed_table_targets_strictly_improve'])
        self.assertFalse(checks['public_regression_matches_do_not_decrease']);self.assertFalse(all(checks.values()))

    def test_false_bag_boxes_on_negatives_block_the_gate(self):
        baseline=dict(recovered_table_targets=0,matched_backpacks=10,summary={
            'phone_training_fit':dict(tp=10,fp=0),'public_regression':dict(tp=12,fp=0),
            'public_negative_regression':dict(tp=0,fp=0),'video_negative_regression':dict(tp=0,fp=0)})
        candidate=copy.deepcopy(baseline);candidate['recovered_table_targets']=16
        candidate['summary']['video_negative_regression']['fp']=1
        self.assertFalse(all(fixed_gate(baseline,candidate).values()))


if __name__=='__main__':
    unittest.main()
