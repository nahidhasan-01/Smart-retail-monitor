"""Retrieve bounded UCF archive members for local inspection, never training admission."""
import argparse
import hashlib
import io
import json
import re
import struct
import zipfile
import zlib
from pathlib import Path
from urllib.parse import quote

import cv2
import requests
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/external/ucf_crime_intake_v1'
OUT=ROOT/'outputs/public_cctv_intake_v1'
REPO='jinmang2/ucf_crime'
ARCHIVE='Anomaly-Videos-Part-4.zip'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_range(url,start,end,total,session=requests):
    if not url.startswith('https://') or not 0<=start<=end<total or end-start+1>64*1024*1024:
        raise ValueError('Invalid or oversized archive range')
    # Distinct query parameters avoid intermediaries reusing a different cached range.
    source=url+('&' if '?' in url else '?')+f'intake_range={start}-{end}'
    response=session.get(source,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=60)
    try:
        if response.status_code!=206:raise ValueError('Archive server did not honor the bounded range')
        if response.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':raise ValueError('Archive range does not match')
        data=bytearray()
        for block in response.iter_content(1024*1024):
            data.extend(block)
            if len(data)>end-start+1:raise ValueError('Oversized archive response')
        if len(data)!=end-start+1:raise ValueError('Truncated archive response')
        return bytes(data)
    finally:response.close()


def decode_member(payload,compression,expected_bytes,crc):
    if not 0<expected_bytes<=64*1024*1024:raise ValueError('Member exceeds intake limit')
    if compression==8:
        decoder=zlib.decompressobj(-15);data=decoder.decompress(payload,expected_bytes+1)
        if not decoder.eof or decoder.unused_data:raise ValueError('Invalid compressed member')
    elif compression==0:data=payload
    else:raise ValueError('Unsupported archive compression')
    if len(data)!=expected_bytes or (zlib.crc32(data)&0xffffffff)!=crc:
        raise ValueError('Archive member failed size or CRC verification')
    return data


def inspect_video(source,folder,step=5):
    cap=cv2.VideoCapture(str(source));fps=cap.get(5);w=int(cap.get(3));h=int(cap.get(4));declared=int(cap.get(7));decoded=0
    if not cap.isOpened() or min(fps,w,h,declared)<=0:raise ValueError('Unreadable CCTV video')
    while True:
        ok,image=cap.read()
        if not ok:break
        if image.shape[:2]!=(h,w):raise ValueError('Video dimensions changed')
        decoded+=1
    cap.release()
    if decoded!=declared:raise ValueError('Source decode did not match its frame count')
    folder.mkdir(parents=True,exist_ok=True);cap=cv2.VideoCapture(str(source));samples=[]
    times=list(range(0,int(decoded/fps)+1,step));times=[t for t in times if t*fps<decoded]
    for page in range((len(times)+11)//12):
        sheet=Image.new('RGB',(1280,1050),'#151a13');draw=ImageDraw.Draw(sheet)
        for slot,time in enumerate(times[page*12:(page+1)*12]):
            index=round(time*fps);cap.set(1,index);ok,image=cap.read()
            if not ok:raise ValueError('Could not sample a verified frame')
            rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));rgb.thumbnail((315,310));x,y=slot%4*320,slot//4*350
            sheet.paste(rgb,(x,y+30));draw.text((x+5,y+5),f'{source.stem} {time}s / f{index}',fill='white')
            samples.append(dict(time_seconds=time,frame=index,page=page,slot=slot))
        sheet.save(folder/f'raw-{page:02}.jpg',quality=95)
    cap.release();metadata=dict(width=w,height=h,fps=fps,frames=decoded,duration_seconds=decoded/fps,
                               sampled_frames=len(samples),sampling_step_seconds=step,samples=samples,
                               visual_review_complete=False,human_reviewed=False)
    (folder/'sampling.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return {k:v for k,v in metadata.items() if k!='samples'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',choices=[ARCHIVE,'Normal_Videos_for_Event_Recognition.zip','Testing_Normal_Videos.zip'],default=ARCHIVE)
    parser.add_argument('--names',nargs='+')
    args=parser.parse_args()
    normal=args.archive!=ARCHIVE
    if args.names is None:
        args.names=['Normal_Videos_312_x264.mp4'] if normal else ['Shoplifting010_x264.mp4','Shoplifting018_x264.mp4','Shoplifting028_x264.mp4','Shoplifting047_x264.mp4']
    pattern=r'Normal_Videos_?\d{3}_x264\.mp4' if normal else r'Shoplifting\d{3}_x264\.mp4'
    if any(not re.fullmatch(pattern,name) for name in args.names):raise ValueError('Unexpected source selection')
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    info=requests.get('https://huggingface.co/api/datasets/'+REPO,timeout=30);info.raise_for_status();revision=info.json()['sha']
    tree=requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}?recursive=true&limit=1000',timeout=30);tree.raise_for_status()
    archive=next(r for r in tree.json() if r['path']==args.archive);size=archive['size']
    url=f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{quote(args.archive)}?download=true'
    tail=exact_range(url,size-131072,size-1,size)
    (DATA/(Path(args.archive).stem+'-directory-tail.bin')).write_bytes(tail)
    with zipfile.ZipFile(io.BytesIO(tail)) as z:members={Path(i.filename).name:i for i in z.infolist() if re.fullmatch(pattern,Path(i.filename).name) and not i.is_dir()}
    if set(args.names)-set(members):raise ValueError('Selected recording is absent from this archive: '+', '.join(sorted(set(args.names)-set(members))))
    records=[]
    for name in args.names:
        item=members[name]
        if item.flag_bits&1:raise ValueError('Encrypted source member')
        offset=item.header_offset+size-len(tail);header=exact_range(url,offset,offset+29,size)
        fields=struct.unpack('<4s5H3L2H',header)
        if fields[0]!=b'PK\x03\x04':raise ValueError('Invalid member header')
        start=offset+30+fields[-2]+fields[-1];payload=exact_range(url,start,start+item.compress_size-1,size)
        content=decode_member(payload,item.compress_type,item.file_size,item.CRC)
        target=DATA/'raw'/name;target.parent.mkdir(exist_ok=True)
        if target.exists():
            if target.read_bytes()!=content:raise ValueError('Refusing to overwrite a changed recording')
        else:target.write_bytes(content)
        media=inspect_video(target,OUT/'source_review'/target.stem)
        row=dict(id=target.stem,source=str(target.relative_to(ROOT)),source_sha256=sha(target),archive_member=item.filename,
                 member_crc32=f'{item.CRC:08x}',member_crc_verified=True,source_category=('Normal' if normal else 'Shoplifting')+' (dataset folder, not an independently established event verdict)',
                 media=media,usage='local_inspection_only',training_allowed=False,publication_allowed=False,
                 commercial_rights_verified=False,session_group='pending_visual_camera_group_review',human_verified=False,
                 independent_accuracy=False,event_ground_truth=False)
        records.append(row);print('Verified',name,media['frames'],'frames',media['duration_seconds'],'seconds',flush=True)
        manifest=dict(client_date='2026-11-06',dataset='UCF-Crime',original_source='https://www.crcv.ucf.edu/projects/real-world/',
                      mirror='https://huggingface.co/datasets/'+REPO,mirror_revision=revision,archive=args.archive,
                      archive_bytes=size,archive_declared_sha256=archive['lfs']['oid'],full_archive_sha256_verified=False,
                      retrieval='Selected members by bounded HTTP ranges; decompressed sizes and ZIP CRC verified; local SHA-256 computed.',
                      terms_status='Mirror claims CC0; original-media reuse and commercial rights not verified. UCA authors state academic/research use and also list Apache-2.0. Retain as local inspection only.',
                      clips=records,training_performed=False,default_changed=False,operational_alerts_validated=False)
        manifest_name={'Normal_Videos_for_Event_Recognition.zip':'normal_manifest.json','Testing_Normal_Videos.zip':'testing_normal_manifest.json'}.get(args.archive,'manifest.json')
        (DATA/manifest_name).write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
