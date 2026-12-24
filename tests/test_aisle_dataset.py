"""Check the annotation gates that prevent invalid detector training."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from products import check_box,validate
from evaluate_aisle_products import iou

class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.records=[]
        for i,split in enumerate(('train','val','test')):
            images=self.root/'images'/split;labels=self.root/'labels'/split
            images.mkdir(parents=True);labels.mkdir(parents=True)
            image=np.full((350,920,3),40+i*40,dtype=np.uint8);cv2.imwrite(str(images/'frame.jpg'),image)
            box=[.5,.03,.1,.06] # Exactly clipped at the top boundary.
            (labels/'frame.txt').write_text('0 0.5000000000 0.0300000000 0.1000000000 0.0600000000\n')
            self.records.append(dict(image=f'images/{split}/frame.jpg',split=split,group=str(i),width=920,height=350,reviewed=True,boxes=[box]))
        config=dict(path=str(self.root),train='images/train',val='images/val',test='images/test',names={0:'product'})
        (self.root/'data.yaml').write_text(yaml.safe_dump(config));self.save()
    def save(self):(self.root/'frames.json').write_text(json.dumps(self.records))
    def test_reviewed_clipped_labels_pass(self):
        self.assertEqual(validate(self.root)['train']['boxes'],1)
        check_box([.5,.0385714286,.1,.0771428571])
    def test_unreviewed_frame_rejected(self):
        self.records[0]['reviewed']=False;self.save()
        with self.assertRaisesRegex(ValueError,'explicit review'):validate(self.root)
    def test_group_leakage_rejected(self):
        self.records[1]['group']=self.records[0]['group'];self.save()
        with self.assertRaisesRegex(ValueError,'leakage'):validate(self.root)
    def test_duplicate_image_across_splits_rejected(self):
        (self.root/'images/val/frame.jpg').write_bytes((self.root/'images/train/frame.jpg').read_bytes())
        with self.assertRaisesRegex(ValueError,'Duplicate image'):validate(self.root)
    def test_label_review_mismatch_rejected(self):
        (self.root/'labels/train/frame.txt').write_text('0 0.5 0.5 0.1 0.1\n')
        with self.assertRaisesRegex(ValueError,'differs'):validate(self.root)
    def test_outside_image_rejected(self):
        for b in ([.99,.5,.2,.1],[.5,.5,0,.1],[.5,.5,float('nan'),.1]):
            with self.assertRaises(ValueError):check_box(b)
    def test_iou_for_detection_matching(self):
        a=np.array([0,0,10,10]);b=np.array([5,0,15,10]);c=np.array([20,20,30,30])
        self.assertAlmostEqual(iou(a,a),1);self.assertAlmostEqual(iou(a,b),1/3);self.assertEqual(iou(a,c),0)

if __name__=='__main__':unittest.main()
