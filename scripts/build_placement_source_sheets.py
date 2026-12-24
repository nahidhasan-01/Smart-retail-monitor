"""Raw-source sampling for AI review; sampling is not complete event ground truth."""
import argparse,json,math
from pathlib import Path
import cv2
from PIL import Image,ImageDraw

def build(source,output,step=1,start=0,end=None,focus=(.25,.1,.85,.99)):
    output.mkdir(parents=True,exist_ok=True);cap=cv2.VideoCapture(str(source))
    fps=cap.get(5);count=int(cap.get(7));width=int(cap.get(3));height=int(cap.get(4))
    if not cap.isOpened() or min(fps,count,width,height)<=0:raise ValueError('Unreadable source')
    stop=min(count/fps,end if end is not None else count/fps);times=[];t=start
    while t<stop:times.append(t);t+=step
    records=[]
    for page in range(math.ceil(len(times)/16)):
        sheet=Image.new('RGB',(1440,1520),'#151714');draw=ImageDraw.Draw(sheet)
        for slot,time in enumerate(times[page*16:(page+1)*16]):
            frame=min(count-1,round(time*fps));cap.set(1,frame);ok,bgr=cap.read()
            if not ok:raise ValueError(f'Could not sample frame {frame}')
            im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));x=(slot%4)*360;y=(slot//4)*380
            draw.text((x+7,y+5),f'{source.parent.name} | {time:.2f}s | f{frame}',fill='white')
            crop=im.crop(tuple(round(v*d) for v,d in zip(focus,(width,height,width,height))));crop.thumbnail((350,330));sheet.paste(crop,(x+(360-crop.width)//2,y+25))
            thumb=im.copy();thumb.thumbnail((120,68));sheet.paste(thumb,(x+235,y+300))
            records.append({'time_seconds':time,'frame':frame,'page':page,'slot':slot})
        sheet.save(output/f'sheet-{page:03d}.jpg',quality=94)
    cap.release();(output/'sampling.json').write_text(json.dumps({'source':str(source),'fps':fps,'frames':count,'duration_seconds':count/fps,'step_seconds':step,'focus_normalized':focus,'review_type':'sampled_ai_visual_review','complete_recording_reviewed':False,'samples':records},indent=2)+'\n')
    return len(times)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--step',type=float,default=1);p.add_argument('--start',type=float,default=0);p.add_argument('--end',type=float);p.add_argument('--focus',type=float,nargs=4,default=(.25,.1,.85,.99));a=p.parse_args()
    if a.step<=0 or not 0<=a.start or not (0<=a.focus[0]<a.focus[2]<=1 and 0<=a.focus[1]<a.focus[3]<=1):raise ValueError('Invalid sampling settings')
    print('Raw samples:',build(a.source,a.output,a.step,a.start,a.end,a.focus))

if __name__=='__main__':main()
