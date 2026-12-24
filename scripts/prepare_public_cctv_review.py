"""Finalize transparent intake labels and exact-time local review clips."""
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
from PIL import Image,ImageDraw

from intake_public_cctv import ROOT,DATA as SOURCES,OUT,sha

DATA=ROOT/'data/retail/public_cctv_review_v1'


def sync_review_queue(path, rows):
    """Refresh AI suggestions without silently changing existing human decisions."""
    fields=['id','source','frame','time_seconds','ai_status','ai_boxes','human_verdict','reviewer','evidence']
    prior={}
    if path.exists():
        with path.open(newline='') as stream:
            for old in csv.DictReader(stream):
                if old['id'] in prior:raise ValueError('Duplicate review queue ID')
                prior[old['id']]=old
        if set(prior)!=set(row['id'] for row in rows):
            raise ValueError('Existing review queue has different frame IDs')
    updated=[]
    for row in rows:
        new=dict(id=row['id'],source=row['source'],frame=row['frame'],time_seconds=row['time_seconds'],ai_status=row['annotation_status'],
                 ai_boxes=json.dumps(row['boxes']),human_verdict='',reviewer='',evidence='')
        old=prior.get(row['id'])
        if old:
            human_fields=['human_verdict','reviewer','evidence']
            changed=any(str(new[key])!=old[key] for key in ['source','frame','time_seconds','ai_status']) or json.loads(old['ai_boxes'])!=row['boxes']
            if changed and any(old[key] for key in human_fields):
                raise ValueError('Cannot revise AI evidence underneath an existing human review')
            new.update({key:old[key] for key in human_fields})
        updated.append(new)
    temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(updated)
    temporary.replace(path)


def validate_review_row(row):
    if row['annotation_status'] not in ('ai_provisional_visible_bag','uncertain_or_occluded','context_only','excluded_title_card'):
        raise ValueError('Unknown intake annotation status')
    if row['training_allowed'] is not False or row['publication_allowed'] is not False or row['human_verified'] is not False:
        raise ValueError('These intake labels cannot imply training, publication or human approval')
    if row['annotation_status'] in ('uncertain_or_occluded','context_only','excluded_title_card') and row['boxes']:
        raise ValueError('Uncertain/excluded frames cannot acquire bag targets')
    if row.get('verified_negative') is not False or row.get('eligible_for_precision_recall') is not False:
        raise ValueError('Partial intake review cannot establish negatives or complete scoring truth')
    for box in row['boxes']:
        a,b,c,d=box['xyxy']
        if box['class']!='bag_candidate' or not 0<=a<c<=row['width'] or not 0<=b<d<=row['height'] or min(c-a,d-b)<8:
            raise ValueError('Invalid or too-small provisional bag geometry')


def main():
    decisions=json.loads((ROOT/'scripts/annotations/public_cctv_v1.json').read_text())
    rows=json.loads((DATA/'pending_frames.json').read_text());catalog={}
    manifests=[SOURCES/'manifest.json',SOURCES/'normal_manifest.json',SOURCES/'testing_normal_manifest.json']
    for path in manifests:
        data=json.loads(path.read_text())
        for clip in data['clips']:
            if sha(ROOT/clip['source'])!=clip['source_sha256']:raise ValueError('Original source changed')
            row=dict(clip,archive=data['archive'],mirror_revision=data['mirror_revision'],source_manifest=str(path.relative_to(ROOT)))
            row['scene_group']=decisions['scene_groups'][row['id']];row['scene_group_verified']=False
            row['scene_scope']='exterior_auxiliary' if row['id']=='Normal_Videos_686_x264' else 'indoor_grocery'
            catalog[row['id']]=row
    annotated=OUT/'annotated_frames';annotated.mkdir(exist_ok=True)
    for row in rows:
        if sha(DATA/row['image'])!=row['image_sha256'] or row['source_sha256']!=catalog[row['video_id']]['source_sha256']:
            raise ValueError('Frame provenance differs')
        row['boxes']=decisions['boxes'].get(row['id'],[])
        if row['boxes']:status='ai_provisional_visible_bag'
        elif row['id'] in decisions['excluded_title_cards']:status='excluded_title_card'
        elif row['video_id'] in decisions['context_only_videos']:status='context_only'
        else:status='uncertain_or_occluded'
        row.update(annotation_status=status,annotation_origin='ai_visual_review',reviewer='Codex',human_verified=False,
                   verified_negative=False,eligible_for_precision_recall=False,annotation_scope='selected_visible_objects_only_non_exhaustive',
                   insertion_truth='not_established',scene_group=catalog[row['video_id']]['scene_group'],scene_group_verified=False)
        validate_review_row(row)
        image=Image.open(DATA/row['image']);draw=ImageDraw.Draw(image)
        for box in row['boxes']:draw.rectangle(box['xyxy'],outline='#caff82',width=1)
        image.save(annotated/(row['id']+'.png'))
    manifest=dict(client_date='2026-11-06',annotation_origin='ai_visual_review',human_verified=False,complete_recordings_visually_reviewed=False,
                  selection='UCA descriptions and raw sampled views; no model outputs consulted',
                  training_allowed=False,publication_allowed=False,independent_accuracy=False,precision=None,recall=None,event_accuracy=None,
                  annotation_definition=decisions['definition'],scene_group_note=decisions['scene_group_note'],
                  source_count=len(catalog),indoor_grocery_sources=sum(r['scene_scope']=='indoor_grocery' for r in catalog.values()),
                  exterior_auxiliary_sources=sum(r['scene_scope']=='exterior_auxiliary' for r in catalog.values()),
                  source_frames=sum(r['media']['frames'] for r in catalog.values()),
                  rows=rows,sources=list(catalog.values()),status_counts=dict(Counter(r['annotation_status'] for r in rows)))
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (DATA/'manifest.sha256').write_text(sha(DATA/'manifest.json')+'\n')
    clips=OUT/'clips';clips.mkdir(exist_ok=True);verified=[]
    prior={r['id']:r for r in json.loads((OUT/'clips.json').read_text())} if (OUT/'clips.json').exists() else {}
    for window in decisions['windows']:
        source=catalog[window['video_id']];fps=source['media']['fps'];start=round(window['start_seconds']*fps);end=min(source['media']['frames'],round(window['end_seconds']*fps))
        if not 0<=start<end<=source['media']['frames']:raise ValueError('Invalid source window')
        target=clips/(window['id']+'.mp4');expected=end-start
        if target.exists():
            previous=prior.get(window['id'])
            if not previous or previous['source_sha256']!=source['source_sha256'] or previous['source_start_frame']!=start or previous['source_end_frame_exclusive']!=end or sha(target)!=previous['sha256']:
                raise ValueError('An existing excerpt does not match its original source/window/hash')
        if not target.exists():
            args=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-y','-threads','2','-ss',str(start/fps),'-i',str(ROOT/source['source']),
                  '-map','0:v:0','-frames:v',str(expected),'-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
            subprocess.run(args,check=True,capture_output=True,timeout=120)
        cap=cv2.VideoCapture(str(target));decoded=0;poster=None
        while True:
            ok,image=cap.read()
            if not ok:break
            if image.shape[:2]!=(source['media']['height'],source['media']['width']):raise ValueError('Clip dimensions differ')
            if decoded==min(expected-1,round(2*fps)):poster=image.copy()
            decoded+=1
        cap.release()
        if decoded!=expected:raise ValueError('Trimmed clip failed full frame verification')
        cv2.imwrite(str(clips/(window['id']+'.jpg')),poster)
        verified.append(dict(window,source_start_frame=start,source_end_frame_exclusive=end,source_sha256=source['source_sha256'],
                             file=str(target.relative_to(OUT)),sha256=sha(target),fps=fps,frames=decoded,duration_seconds=decoded/fps,
                             original_timestamp_offset_seconds=start/fps,transform='H.264 excerpt without audio; original native dimensions retained',
                             training_allowed=False,publication_allowed=False,verified_insertion=False,scene_group=source['scene_group']))
    (OUT/'clips.json').write_text(json.dumps(verified,indent=2)+'\n')
    sync_review_queue(DATA/'human_review_queue.csv',rows)
    print(json.dumps(dict(sources=len(catalog),source_frames=manifest['source_frames'],review_frames=len(rows),bag_suggestions=sum(len(r['boxes']) for r in rows),
                         status_counts=manifest['status_counts'],verified_excerpt_frames=sum(r['frames'] for r in verified)),indent=2))


if __name__=='__main__':main()
