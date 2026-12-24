"""Real FFmpeg regression checks for short, long and absent audio tracks."""
from pathlib import Path
import subprocess,sys,tempfile,threading,unittest
import cv2,imageio_ffmpeg
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from upload_video_inference import encode_annotated_video

class MediaExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.folder=Path(cls.temp.name);cls.ff=imageio_ffmpeg.get_ffmpeg_exe();cls.video=cls.folder/'video.mp4'
        subprocess.run([cls.ff,'-nostdin','-v','error','-y','-f','lavfi','-i','testsrc2=size=640x480:rate=24:duration=2','-an','-c:v','libx264','-pix_fmt','yuv420p',str(cls.video)],check=True,capture_output=True)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def check_export(self,name,duration):
        source=self.video
        if duration is not None:
            source=self.folder/(name+'-source.mp4')
            subprocess.run([self.ff,'-nostdin','-v','error','-y','-i',str(self.video),'-f','lavfi','-i',f'sine=frequency=400:duration={duration}','-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac',str(source)],check=True,capture_output=True)
        target=self.folder/(name+'-result.mp4');encode_annotated_video(self.video,source,target,{'frames':48,'fps':24},self.folder/(name+'.log'),threading.Event())
        cap=cv2.VideoCapture(str(target));count=0
        while True:
            ok,image=cap.read()
            if not ok:break
            self.assertEqual(image.shape[:2],(480,640));count+=1
        cap.release();self.assertEqual(count,48,'Audio duration must not discard any video frame')
    def test_short_audio_preserves_all_frames(self):self.check_export('short',.5)
    def test_long_audio_does_not_extend_video(self):self.check_export('long',3)
    def test_video_without_audio_preserves_all_frames(self):self.check_export('silent',None)

if __name__=='__main__':unittest.main()
