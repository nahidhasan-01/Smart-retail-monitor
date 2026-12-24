"""Intake notes must not silently become negative labels, human truth or training data."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_public_cctv_review import validate_review_row, sync_review_queue


class PublicReviewTests(unittest.TestCase):
    def row(self):
        return dict(training_allowed=False,publication_allowed=False,human_verified=False,verified_negative=False,
                    eligible_for_precision_recall=False,annotation_status='uncertain_or_occluded',width=320,height=240,boxes=[])

    def test_uncertain_empty_boxes_do_not_establish_a_negative(self):
        row=self.row();validate_review_row(row);self.assertFalse(row['verified_negative'])

    def test_training_publication_and_human_status_cannot_be_implied(self):
        for key in ['training_allowed','publication_allowed','human_verified','verified_negative','eligible_for_precision_recall']:
            row=self.row();row[key]=True
            with self.subTest(key=key),self.assertRaises(ValueError):validate_review_row(row)

    def test_uncertain_or_title_frames_cannot_acquire_targets(self):
        for status in ['uncertain_or_occluded','context_only','excluded_title_card']:
            row=self.row();row['annotation_status']=status;row['boxes']=[dict(**{'class':'bag_candidate'},xyxy=[10,10,40,40])]
            with self.subTest(status=status),self.assertRaises(ValueError):validate_review_row(row)

    def test_tiny_and_out_of_bounds_targets_are_rejected(self):
        for box in [[10,10,15,25],[300,200,330,230],[10,10,30,245]]:
            row=self.row();row['annotation_status']='ai_provisional_visible_bag';row['boxes']=[dict(**{'class':'bag_candidate'},xyxy=box)]
            with self.subTest(box=box),self.assertRaises(ValueError):validate_review_row(row)

    def test_valid_visible_body_stays_provisional(self):
        row=self.row();row['annotation_status']='ai_provisional_visible_bag';row['boxes']=[dict(**{'class':'bag_candidate'},xyxy=[20,30,50,60])]
        validate_review_row(row);self.assertFalse(row['human_verified']);self.assertFalse(row['training_allowed'])

    def test_queue_refreshes_stale_ai_suggestions_without_inventing_human_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'queue.csv'
            row=dict(id='frame1',source='raw.mp4',frame=10,time_seconds=1.0,annotation_status='ai_provisional_visible_bag',boxes=[{'xyxy':[1,2,20,30]}])
            sync_review_queue(path,[row]);row.update(annotation_status='uncertain_or_occluded',boxes=[])
            sync_review_queue(path,[row])
            with path.open() as stream:saved=list(csv.DictReader(stream))[0]
            self.assertEqual(json.loads(saved['ai_boxes']),[])
            self.assertEqual(saved['ai_status'],'uncertain_or_occluded')
            self.assertTrue(all(saved[key]=='' for key in ['human_verdict','reviewer','evidence']))

    def test_queue_preserves_human_fields_and_rejects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'queue.csv'
            row=dict(id='frame1',source='raw.mp4',frame=10,time_seconds=1.0,annotation_status='uncertain_or_occluded',boxes=[])
            sync_review_queue(path,[row])
            with path.open() as stream:saved=list(csv.DictReader(stream))
            saved[0].update(human_verdict='uncertain',reviewer='Example reviewer',evidence='Occluded')
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(saved[0]));writer.writeheader();writer.writerows(saved)
            before=path.read_bytes();sync_review_queue(path,[row]);self.assertEqual(path.read_bytes(),before)
            row['annotation_status']='context_only'
            with self.assertRaises(ValueError):sync_review_queue(path,[row])
            self.assertEqual(path.read_bytes(),before)


if __name__=='__main__':unittest.main()
