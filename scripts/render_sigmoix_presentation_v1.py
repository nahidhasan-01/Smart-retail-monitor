"""Create a twenty-second branded presentation using actual detector output."""
import json,subprocess
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/sigmoix_test_demo_v1';SITE=ROOT/'sites/sigmoix-retail-demo/dist';FF='/tmp/sigmoix-media-tools/ffmpeg'
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def card(title,subtitle,ending=False):
 im=Image.new('RGB',(1280,720),(13,17,20));d=ImageDraw.Draw(im);lime=(211,255,82);muted=(159,170,173)
 def text(pos,s,size,color,font=FONT):d.text(pos,s,font=ImageFont.truetype(font,size),fill=color)
 d.rectangle((64,68,101,105),fill=lime);text((119,65),'SIGMOIX AI',32,(242,245,236),BOLD);text((65,193),'RETAIL VISION / DEVELOPMENT DEMO',17,lime,BOLD)
 for j,line in enumerate(title):text((60,245+j*85),line,72,(244,247,239),BOLD)
 text((65,465),subtitle,22,muted)
 if ending:
  text((65,557),'Person + basket detection shown.',21,(244,247,239));text((65,596),'Held-product localization still needs improvement.',21,muted)
 else:
  for x,big,small in [(65,'10 SEC','SUPPLIED SOURCE'),(430,'720P','VIDEO RESOLUTION'),(790,'3','DETECTION CLASSES')]:text((x,552),big,37,lime,BOLD);text((x,608),small,15,muted)
 text((65,677),'Actual model predictions. Confidence scores are not measured accuracy.',16,muted)
 return cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
def main():
 asset=SITE/'assets/annotated.mp4';subprocess.run([FF,'-hide_banner','-loglevel','error','-y','-i',str(OUT/'annotated_intermediate.mp4'),'-i',str(ROOT/'data/raw/Test.mp4'),'-map','0:v:0','-map','1:a:0?','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-c:a','aac','-shortest','-movflags','+faststart',str(asset)],check=True)
 tmp=OUT/'presentation_intermediate.mp4';wr=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'mp4v'),24,(1280,720));assert wr.isOpened();intro=card(['Every aisle.','A clearer view.'],'A closer look at your supplied grocery-store clip.');outro=card(['See confidence.','Check the evidence.'],'Explore the interactive demo and reviewed sample results.',True)
 for _ in range(72):wr.write(intro)
 cap=cv2.VideoCapture(str(asset));count=0
 while True:
  ok,im=cap.read()
  if not ok:break
  wr.write(im);count+=1
 cap.release();assert count==240
 raw=cv2.VideoCapture(str(ROOT/'data/raw/Test.mp4'));annotated=cv2.VideoCapture(str(asset))
 for _ in range(120):
  ok,a=raw.read();ok2,b=annotated.read();assert ok and ok2
  canvas=np.zeros((720,1280,3),dtype=np.uint8);canvas[:]=(20,17,13)
  cv2.putText(canvas,'SAME FRAME. TWO VIEWS.',(45,65),0,1,(235,245,242),2,cv2.LINE_AA);cv2.putText(canvas,'Original source',(35,157),0,.6,(220,230,220),1,cv2.LINE_AA);cv2.putText(canvas,'Actual model detections',(675,157),0,.6,(220,230,220),1,cv2.LINE_AA)
  canvas[180:540,:640]=cv2.resize(a,(640,360));canvas[180:540,640:]=cv2.resize(b,(640,360));cv2.putText(canvas,'Model confidence shown on boxes. Reviewed accuracy available on the website.',(45,625),0,.6,(170,180,170),1,cv2.LINE_AA);wr.write(canvas)
 raw.release();annotated.release()
 for _ in range(48):wr.write(outro)
 wr.release();subprocess.run([FF,'-hide_banner','-loglevel','error','-y','-i',str(tmp),'-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-an','-movflags','+faststart',str(SITE/'assets/sigmoix-demo.mp4')],check=True)
 verified={}
 for path,expected in [(asset,240),(SITE/'assets/sigmoix-demo.mp4',480)]:
  c=cv2.VideoCapture(str(path));n=0
  while True:
   ok,im=c.read()
   if not ok:break
   assert im.shape[:2]==(720,1280);n+=1
  c.release();assert n==expected;verified[path.name]=dict(frames=n,duration_seconds=n/24,dimensions=[1280,720])
 (OUT/'media_verification.json').write_text(json.dumps(verified,indent=2));print(json.dumps(verified,indent=2))
if __name__=='__main__':main()
