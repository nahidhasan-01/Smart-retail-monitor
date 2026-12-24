import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from validate_human_review import validate

class ReviewValidationTests(unittest.TestCase):
    def setUp(self):
        self.original = {'rows': [dict(index=0, source='clip.mp4', frame=10, boxes_xyxy=[[1, 2, 20, 30]], excluded=False)]}
        self.data = dict(schema_version=1, benchmark='aisle_multisession_review', rows=[dict(index=0, source='clip.mp4', source_frame=10, reviewer_name='Reviewer', human_status='accepted', boxes_xyxy=[[1, 2, 20, 30]], excluded=False, correction_note='')])
    def test_accept_original(self):
        self.assertEqual(validate(self.data, self.original)['accepted'], 1)
    def test_reject_anonymous_review(self):
        self.data['rows'][0]['reviewer_name'] = ''
        with self.assertRaises(ValueError): validate(self.data, self.original)
    def test_reject_changed_accepted_boxes(self):
        self.data['rows'][0]['boxes_xyxy'] = []
        with self.assertRaises(ValueError): validate(self.data, self.original)
    def test_reject_invalid_correction(self):
        r = self.data['rows'][0];r.update(human_status='corrected', correction_note='Changed extent', boxes_xyxy=[[0, 0, 921, 20]])
        with self.assertRaises(ValueError): validate(self.data, self.original)
    def test_pending_is_not_completed(self):
        self.data['rows'][0] = dict(index=0, source='clip.mp4', source_frame=10, human_status='pending')
        self.assertEqual(validate(self.data, self.original)['accepted'], 0)
    def test_source_mismatch(self):
        self.data['rows'][0]['source_frame'] = 11
        with self.assertRaises(ValueError): validate(self.data, self.original)

if __name__ == '__main__': unittest.main()
