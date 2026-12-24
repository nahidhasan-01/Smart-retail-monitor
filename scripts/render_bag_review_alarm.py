"""Mix an audible local review cue using actual inferred event times only."""
import argparse
import json
from pathlib import Path
import subprocess
import wave

import cv2
import imageio_ffmpeg
import numpy as np

from run_real_store_videos import sha


def alarm_samples(duration,events,rate=48000):
    if duration<=0:raise ValueError('Positive video duration required')
    samples=np.zeros(round(duration*rate),np.float32)
    for event in events:
        if event.get('kind')!='possible_bag_placement' or event.get('audible_eligible') is not True:continue
        onset=event['time_seconds']
        if not 0<=onset<duration:raise ValueError('Review cue outside its video')
        for offset,frequency in [(0.,740.),(.32,880.),(.64,740.)]:
            first=round((onset+offset)*rate);end=min(len(samples),first+round(.2*rate))
            if end<=first:continue
            t=np.arange(end-first)/rate;envelope=np.minimum(1,np.minimum(t/.01,((end-first)/rate-t)/.015))
            samples[first:end]+=.2*np.sin(2*np.pi*frequency*t)*np.clip(envelope,0,1)
    return np.clip(samples,-.8,.8)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('candidate',type=Path);args=parser.parse_args();folder=args.candidate.resolve()
    data=json.loads((folder/'candidate.json').read_text());events=json.loads((folder/'events.json').read_text())
    assert sha(folder/'annotated.mp4')==data['annotated_sha256'] and events['source_sha256']==data['source_sha256'] and events['events']==data['events']
    output=folder/'review-alert.mp4'
    if output.exists():raise ValueError('Preserve existing alarm export')
    rate=48000;samples=alarm_samples(data['duration_seconds'],events['events'],rate);audio=folder/'review-cue.wav'
    with wave.open(str(audio),'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(rate);stream.writeframes((samples*32767).astype('<i2').tobytes())
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    probe=subprocess.run([ffmpeg,'-hide_banner','-i',str(folder/'annotated.mp4')],capture_output=True,text=True)
    has_audio='Audio:' in probe.stderr
    command=[ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(folder/'annotated.mp4'),'-i',str(audio)]
    if has_audio:command+=['-filter_complex','[0:a:0][1:a:0]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,alimiter=limit=0.95[a]','-map','0:v:0','-map','[a]']
    else:command+=['-map','0:v:0','-map','1:a:0']
    command+=['-c:v','copy','-c:a','aac','-b:a','128k','-t',str(data['duration_seconds']),'-movflags','+faststart',str(output)]
    subprocess.run(command,check=True,capture_output=True,timeout=120)
    cap=cv2.VideoCapture(str(output));decoded=0
    while True:
        ok,image=cap.read()
        if not ok:break
        decoded+=1
    cap.release();assert decoded==data['frames']
    result=dict(output='review-alert.mp4',sha256=sha(output),decoded_frames=decoded,video_stream_reencoded=False,
                source_video_sha256=data['annotated_sha256'],source_sha256=data['source_sha256'],events_sha256=sha(folder/'events.json'),
                audible_event_times=[event['time_seconds'] for event in events['events'] if event.get('audible_eligible') is True],
                cue_samples_sha256=sha(audio),peak_cue_amplitude=float(np.abs(samples).max()),
                warning='Experimental review cue. No verified insertion, theft or operational alarm certification.')
    (folder/'alarm-export.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
