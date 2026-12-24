"""Prevent review cases from silently changing source, timing or reviewer status."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_placement_validation_report import validate_ai_cases


class PlacementValidationReportTests(unittest.TestCase):
    def setUp(self):
        self.runs = [{'source': 'data/raw/example.mp4', 'duration_seconds': 10}]
        self.reference = dict(annotation_origin='ai_visual_review', human_reviewed=False,
                              independently_reviewed=False, complete_recording_reviewed=False,
                              cases=[dict(id='AI-001', clip='example', start_seconds=1, end_seconds=3,
                                          eligible_as_human_ground_truth=False, insertion_truth='not_established')])

    def test_incomplete_ai_cases_are_accepted_as_review_tasks(self):
        self.assertEqual(set(validate_ai_cases(self.reference, self.runs)), {'example'})

    def test_human_or_complete_status_cannot_be_implied(self):
        for field in ['human_reviewed', 'independently_reviewed', 'complete_recording_reviewed']:
            reference = copy.deepcopy(self.reference)
            reference[field] = True
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_ai_cases(reference, self.runs)

    def test_cases_outside_source_duration_are_rejected(self):
        for start, end in [(-1, 2), (2, 11), (3, 3), (float('nan'), 4)]:
            reference = copy.deepcopy(self.reference)
            reference['cases'][0].update(start_seconds=start, end_seconds=end)
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                validate_ai_cases(reference, self.runs)

    def test_unknown_recordings_and_duplicate_cases_are_rejected(self):
        unknown = copy.deepcopy(self.reference)
        unknown['cases'][0]['clip'] = 'unregistered'
        duplicate = copy.deepcopy(self.reference)
        duplicate['cases'].append(copy.deepcopy(duplicate['cases'][0]))
        for reference in [unknown, duplicate]:
            with self.assertRaises(ValueError):
                validate_ai_cases(reference, self.runs)

    def test_ai_cases_cannot_claim_ground_truth(self):
        reference = copy.deepcopy(self.reference)
        reference['cases'][0]['eligible_as_human_ground_truth'] = True
        with self.assertRaises(ValueError):
            validate_ai_cases(reference, self.runs)


if __name__ == '__main__':
    unittest.main()
