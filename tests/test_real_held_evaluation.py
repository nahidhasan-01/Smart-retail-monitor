import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_real_held_evaluation import validate_sessions
from run_real_store_videos import sha

class ReservedHeldIntakeTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);(self.root/'data/raw').mkdir(parents=True)
  self.row=dict(session_id='HEVAL01',split='evaluation',video_path='data/raw/new.MOV',recording_session_id='new-session',performer_id='P2',camera_id='C1',recorded_at='2026-10-15',independent_of_development='yes')
 def file(self):
  p=self.root/self.row['video_path'];p.write_bytes(b'fixture-for-content-audit-only');return p
 def test_missing_is_not_eligible(self):
  self.assertEqual(validate_sessions([self.row],self.root,set())[0]['status'],'missing')
 def test_renamed_development_file_rejected(self):
  p=self.file();self.assertEqual(validate_sessions([self.row],self.root,{sha(p)})[0]['status'],'rejected')
 def test_absent_attestation_is_not_eligible(self):
  self.file();self.row['independent_of_development']='';self.assertEqual(validate_sessions([self.row],self.root,set())[0]['status'],'needs_session_metadata')
 def test_duplicate_content_rejected(self):
  p=self.file();other=dict(self.row,session_id='HEVAL02',video_path='data/raw/other.MOV');(self.root/other['video_path']).write_bytes(p.read_bytes());self.assertEqual(validate_sessions([self.row,other],self.root,set())[1]['status'],'rejected')
 def test_missing_metadata_not_invented(self):
  self.file();self.row['recorded_at']='';self.assertEqual(validate_sessions([self.row],self.root,set())[0]['missing_metadata'],['recorded_at'])
 def test_split_and_path_escape_rejected(self):
  for changes in [dict(split='development'),dict(video_path='../outside.MOV')]:
   with self.subTest(changes=changes),self.assertRaises(ValueError):validate_sessions([dict(self.row,**changes)],self.root,set())
 def test_duplicate_ids_rejected(self):
  with self.assertRaises(ValueError):validate_sessions([self.row,self.row],self.root,set())
if __name__=='__main__':unittest.main()
