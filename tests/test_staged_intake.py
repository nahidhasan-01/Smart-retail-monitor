import csv
import sys
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_staged_intake import check_sessions, inspect_video

class StagedIntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'data/raw').mkdir(parents=True)
        self.rows = [dict(session_id=f'{prefix}{i:02}', split=split, video_path=f'data/raw/{prefix}{i:02}.mp4', performer_id='P1', camera_id='C1', width='', height='', fps='') for prefix, split in [('DEV','development'),('EVAL','evaluation')] for i in range(1,7)]
    def video(self):
        path = self.root / 'data/raw/DEV01.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64,48))
        self.assertTrue(writer.isOpened())
        for i in range(5): writer.write(np.full((48,64,3), i*30, dtype=np.uint8))
        writer.release()
        return path
    def test_decodes_every_frame(self):
        result = inspect_video(self.video())
        self.assertEqual(result['frames_decoded'],5)
        self.assertEqual(result['dimensions'],[64,48])
    def test_missing_not_ready(self):
        results = check_sessions(self.rows,self.root)
        self.assertTrue(all(r['status']=='missing' for r in results))
    def test_identical_clip_across_splits_rejected(self):
        path = self.video()
        (self.root/'data/raw/EVAL01.mp4').write_bytes(path.read_bytes())
        results = check_sessions(self.rows,self.root)
        self.assertEqual(results[6]['status'],'invalid')
    def test_wrong_split_rejected(self):
        self.rows[6]['split']='development'
        with self.assertRaises(ValueError): check_sessions(self.rows,self.root)
    def test_outside_raw_rejected(self):
        self.rows[0]['video_path']='../elsewhere.mp4'
        with self.assertRaises(ValueError): check_sessions(self.rows,self.root)
    def test_metadata_mismatch_reported(self):
        self.video();self.rows[0]['width']='920'
        self.assertEqual(check_sessions(self.rows,self.root)[0]['status'],'invalid')

if __name__ == '__main__': unittest.main()
