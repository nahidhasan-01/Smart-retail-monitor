"""Synthetic fixtures test imports only; they are never added to training data."""
import tempfile,unittest,zipfile,json
from pathlib import Path
import cv2,numpy as np
from import_shopping_baskets_v1 import import_archive,normalize_box
class BasketImportTests(unittest.TestCase):
 def archive(self,path,duplicate=False,missing=False,unsafe=False):
  with zipfile.ZipFile(path,'w') as z:
   z.writestr('data.yaml','names: [person, basket, cart]\n')
   for split,color in [('train',30),('valid',30 if duplicate else 170)]:
    ok,data=cv2.imencode('.jpg',np.full((40,60,3),color,np.uint8));self.assertTrue(ok);z.writestr(f'{split}/images/a.jpg',data.tobytes())
    if not missing:z.writestr(f'{split}/labels/a.txt','0 0.2 0.2 0.2 0.2\n1 0.5 0.5 0.4 0.4\n')
   if unsafe:z.writestr('../outside.txt','never extract')
 def test_preserve_splits_and_remap_basket_only(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'source.zip');r=import_archive(p/'source.zip',p/'dataset');self.assertEqual(r['source_basket_class'],1);self.assertEqual(r['summary']['val']['basket_boxes'],1);self.assertTrue((p/'dataset/source.zip').exists());labels=list((p/'dataset/labels').rglob('*.txt'));self.assertEqual(len(labels),2)
   for label in labels:self.assertEqual(label.read_text().split()[0],'0');self.assertEqual(len(label.read_text().splitlines()),1)
 def test_cross_split_duplicate_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'s.zip',duplicate=True)
   with self.assertRaises(ValueError):import_archive(p/'s.zip',p/'dataset')
   self.assertFalse((p/'dataset').exists())
 def test_missing_labels_not_assumed_negative(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'s.zip',missing=True)
   with self.assertRaises(ValueError):import_archive(p/'s.zip',p/'dataset')
 def test_unsafe_archive_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'s.zip',unsafe=True)
   with self.assertRaises(ValueError):import_archive(p/'s.zip',p/'dataset')
 def test_existing_dataset_not_overwritten(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'s.zip');(p/'dataset').mkdir()
   with self.assertRaises(ValueError):import_archive(p/'s.zip',p/'dataset')
 def test_identical_duplicate_metadata_supported(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'s.zip')
   import warnings
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    with zipfile.ZipFile(p/'s.zip','a') as z:z.writestr('data.yaml','names: [person, basket, cart]\n')
   result=import_archive(p/'s.zip',p/'dataset');self.assertEqual(result['identical_duplicate_metadata_entries'],{'data.yaml':2})
 def test_conflicting_duplicate_metadata_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'s.zip')
   import warnings
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    with zipfile.ZipFile(p/'s.zip','a') as z:z.writestr('data.yaml','names: [cart, person]\n')
   with self.assertRaises(ValueError):import_archive(p/'s.zip',p/'dataset')
 def test_missing_attribution_is_not_replaced_with_wrong_project(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.archive(p/'s.zip');result=import_archive(p/'s.zip',p/'dataset');self.assertEqual(result['source'],'not_declared_in_archive')
 def test_tiny_source_rounding_clipped_at_native_pixel_scale(self):
  box,excess=normalize_box([.9,.5,.20002,.4],640,640)
  self.assertGreater(excess,0);self.assertLessEqual(excess,.05);self.assertAlmostEqual(box[0]+box[2]/2,1)
 def test_larger_outside_box_not_silently_repaired(self):
  with self.assertRaises(ValueError):normalize_box([.9,.5,.21,.4],640,640)
if __name__=='__main__':unittest.main()
