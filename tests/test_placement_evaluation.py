"""Evaluation must not score proposal-only notes as a complete human reference."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_placement_review import evaluate

class PlacementEvaluationTests(unittest.TestCase):
    def test_incomplete_notes_have_no_accuracy_metrics(self):
        result=evaluate({'source_sha256':'a'},{'source_sha256':'a','annotation_origin':'human_entered','reviews':[]})
        self.assertFalse(result['ready']);self.assertIsNone(result['metrics'])
    def test_wrong_source_is_rejected(self):
        with self.assertRaises(ValueError):evaluate({'source_sha256':'a'},{'source_sha256':'b'})
    def test_ai_labels_cannot_be_scored_as_human_ground_truth(self):
        result=evaluate({'source_sha256':'a','events':[]},{'source_sha256':'a','annotation_origin':'ai_visual_review','complete_recording_reviewed':True,'reviewer_names':['Codex'],'duration_seconds':10,'reviews':[]})
        self.assertFalse(result['ready']);self.assertIsNone(result['metrics']);self.assertFalse(result['operational_alerts_validated'])
    def test_one_to_one_scoring_counts_duplicates_false_proposals_and_misses(self):
        prediction={'source_sha256':'a','events':[{'id':'a','kind':'possible_bag_placement','time_seconds':10},{'id':'b','kind':'possible_bag_placement','time_seconds':10.5},{'id':'c','kind':'possible_bag_placement','time_seconds':70},{'id':'d','kind':'uncertain_pocket_interaction','time_seconds':30}]}
        reference={'source_sha256':'a','annotation_origin':'human_entered','complete_recording_reviewed':True,'reviewer_names':['Synthetic test reviewer'],'duration_seconds':100,'reviews':[{'start_seconds':9,'end_seconds':11,'verdict':'observed_bag_placement'},{'start_seconds':50,'end_seconds':51,'verdict':'observed_bag_placement'}]}
        result=evaluate(prediction,reference);self.assertEqual((result['metrics']['tp'],result['metrics']['fp'],result['metrics']['fn']),(1,2,1));self.assertFalse(result['operational_alerts_validated'])
    def test_uncertain_intervals_block_unqualified_full_event_scores(self):
        result=evaluate({'source_sha256':'a'},{'source_sha256':'a','annotation_origin':'human_entered','complete_recording_reviewed':True,'reviewer_names':['Synthetic test reviewer'],'duration_seconds':10,'reviews':[{'start_seconds':1,'end_seconds':2,'verdict':'uncertain'}]})
        self.assertFalse(result['ready']);self.assertIsNone(result['metrics'])

if __name__=='__main__':unittest.main()
