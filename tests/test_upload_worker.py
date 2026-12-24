"""Private worker transport, stale heartbeat and generated-file retention checks."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_upload_inference_worker import Worker,prune_local_jobs

class UploadWorkerTests(unittest.TestCase):
    def worker(self):
        worker=Worker.__new__(Worker)
        worker.lock=threading.Lock();worker.job_stop=threading.Event()
        worker.active={'id':'next','lease_token':'new'}
        worker.base='https://private.example';worker.config={'worker_key':'worker-test','site_token':'site-test'}
        return worker

    def test_delayed_heartbeat_cannot_cancel_a_new_job_or_new_attempt(self):
        worker=self.worker()
        for stale in [None,{'id':'old','lease_token':'old'},{'id':'next','lease_token':'old'}]:
            worker.cancel_if_current(stale)
            self.assertFalse(worker.job_stop.is_set())
        worker.cancel_if_current(dict(worker.active))
        self.assertTrue(worker.job_stop.is_set())

    @patch('run_upload_inference_worker.requests.request')
    def test_private_tokens_are_sent_only_to_the_fixed_origin_without_redirects(self,request):
        worker=self.worker();response=Mock(status_code=200);request.return_value=response
        worker.request('GET','/api/processor/jobs/x/input',lease='lease-test')
        args=request.call_args
        self.assertEqual(args.args[1],'https://private.example/api/processor/jobs/x/input')
        self.assertFalse(args.kwargs['allow_redirects'])
        self.assertEqual(args.kwargs['headers']['OAI-Sites-Authorization'],'Bearer site-test')
        self.assertEqual(args.kwargs['headers']['X-Job-Lease'],'lease-test')
        for path in ['https://foreign.example/api/x','//foreign.example/api/x','/api/https://foreign.example']:
            with self.assertRaises(ValueError):worker.request('GET',path)
        self.assertEqual(request.call_count,1)

    @patch('run_upload_inference_worker.requests.request')
    def test_redirect_and_expired_private_credentials_stop_the_request(self,request):
        worker=self.worker()
        for status in [301,307,401,403]:
            response=Mock(status_code=status);request.return_value=response
            with self.assertRaisesRegex(RuntimeError,'denied'):worker.request('GET','/api/processor/claim')
            response.close.assert_called_once()

    def test_retention_removes_only_expired_generated_attempts_without_following_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'jobs';root.mkdir();now=2000000
            expired=root/str(uuid.uuid4())/str(uuid.uuid4());expired.mkdir(parents=True)
            (expired/'private.mp4').write_bytes(b'old');os.utime(expired,(1,1))
            recent=root/str(uuid.uuid4())/str(uuid.uuid4());recent.mkdir(parents=True);os.utime(recent,(now,now))
            raw=root/'raw-videos';raw.mkdir();(raw/'original.MOV').write_bytes(b'keep');os.utime(raw,(1,1))
            outside=Path(tmp)/'outside';outside.mkdir();(outside/'source.mp4').write_bytes(b'keep')
            (root/str(uuid.uuid4())).symlink_to(outside,target_is_directory=True)
            prune_local_jobs(root,now)
            self.assertFalse(expired.exists());self.assertTrue(recent.exists())
            self.assertTrue((raw/'original.MOV').exists());self.assertTrue((outside/'source.mp4').exists())

if __name__=='__main__':unittest.main()
