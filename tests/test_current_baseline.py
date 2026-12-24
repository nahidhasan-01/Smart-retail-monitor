"""Check pinned-model enforcement and safe delegation to the video runner."""
import contextlib,hashlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import run_current_baseline as runner
class CurrentBaselineTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);(self.root/'configs').mkdir();self.config=dict(product_model='product.pt',person_model='person.pt',source_registry='sources.json',person_imgsz=640,crop_memory_frames=0,baskets_enabled=False,placement_recognition=False,alerts_enabled=False)
  for kind in ('person','product'):
   p=self.root/(kind+'.pt');p.write_bytes(kind.encode());self.config[kind+'_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
  (self.root/'sources.json').write_text(json.dumps([dict(source='data/raw/one.MOV')]))
  self.write()
 def write(self):(self.root/'configs/current_phone_baseline.json').write_text(json.dumps(self.config))
 def invoke(self,*args):
  with patch.object(runner,'ROOT',self.root),patch('sys.argv',['runner',*args]),contextlib.redirect_stdout(io.StringIO()):runner.main()
 def test_check_never_launches_video_processing(self):
  with patch.object(runner.subprocess,'run') as call:self.invoke('--check');call.assert_not_called()
 def test_modified_weights_rejected(self):
  (self.root/'product.pt').write_bytes(b'changed')
  with self.assertRaises(ValueError):self.invoke('--check')
 def test_baskets_cannot_be_enabled(self):
  self.config['baskets_enabled']=True;self.write()
  with self.assertRaises(ValueError):self.invoke('--check')
 def test_source_is_passed_as_argument_with_pinned_model(self):
  with patch.object(runner.subprocess,'run') as call:
   self.invoke('--source-name','one.MOV');args=call.call_args.args[0];self.assertEqual(args[-2:],['--source-name','one.MOV']);self.assertIn(str(self.root/'product.pt'),args);self.assertTrue(call.call_args.kwargs['check'])
if __name__=='__main__':unittest.main()
