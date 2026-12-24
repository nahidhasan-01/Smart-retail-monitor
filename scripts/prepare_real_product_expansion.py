"""Decode 40 new review candidates, between the first pilot's sampled frames."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/real_product_expansion'


def main():
    if (OUT/'candidates.json').exists():raise ValueError('Refusing to overwrite expansion candidates')
    source=ROOT/'data/retail/real_products_pilot'
    previous=json.loads((source/'frames.json').read_text())
    sources=json.loads((source/'sources.json').read_text())
    (OUT/'raw').mkdir(parents=True,exist_ok=True)
    candidates=[]
    for info in sources:
        prior=sorted(r['frame'] for r in previous if r['source']==info['source'])
        wanted=sorted([int(info['decoded_frames']*.03)]+[(a+b)//2 for a,b in zip(prior,prior[1:])])
        if len(wanted)!=8 or set(wanted)&set(prior):raise ValueError('Candidate sampling overlap')
        cap=cv2.VideoCapture(str(ROOT/info['source']));frame_id=0;selected=0
        try:
            while True:
                ok,im=cap.read()
                if not ok:break
                if frame_id in wanted:
                    name=f"{Path(info['source']).stem}_f{frame_id:06d}.jpg"
                    if not cv2.imwrite(str(OUT/'raw'/name),im,[cv2.IMWRITE_JPEG_QUALITY,95]):raise OSError('Cannot write frame')
                    candidates.append(dict(index=len(candidates),source=info['source'],frame=frame_id,
                        time_seconds=round(frame_id/info['nominal_fps'],4),
                        timestamp_basis='nominal_fps_approximation',decoder_time_seconds=cap.get(cv2.CAP_PROP_POS_MSEC)/1000,
                        raw_image='raw/'+name,width=im.shape[1],height=im.shape[0],
                        source_sha256=info['sha256'],group='unconfirmed_recording_session',split='development'))
                    selected+=1
                frame_id+=1
                if frame_id>max(wanted):break
        finally:cap.release()
        if selected!=8:raise ValueError('Could not decode all samples')
    (OUT/'candidates.json').write_text(json.dumps(candidates,indent=2)+'\n')
    for start in range(0,40,4):
        tiles=[]
        for r in candidates[start:start+4]:
            tile=cv2.resize(cv2.imread(str(OUT/r['raw_image'])),(960,540))
            cv2.putText(tile,f"{r['index']}: {Path(r['source']).stem} {r['time_seconds']:.1f}s",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),4)
            cv2.putText(tile,f"{r['index']}: {Path(r['source']).stem} {r['time_seconds']:.1f}s",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1);tiles.append(tile)
        cv2.imwrite(str(OUT/f'full_{start:02}.jpg'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    print('Prepared 40 distinct additional raw-frame candidates; no labels inferred.')


if __name__=='__main__':main()
