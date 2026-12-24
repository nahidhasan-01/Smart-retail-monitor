"""Freeze and run recorded-placement development checks without changing deployed models."""
import argparse,csv,json,os,shutil,signal,sys,threading,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from upload_video_inference import UploadInference,artifact_names
from run_real_store_videos import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,default=ROOT/'data/retail/placement_events_v1/sources.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/placement_validation_v1')
    parser.add_argument('--reuse-verified',type=Path,help='Reuse complete checks with identical sources and model/policy settings; retain their actual runner provenance')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    engine=UploadInference();stop=threading.Event()
    for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:stop.set())
    with args.sources.open(newline='') as stream:rows=list(csv.DictReader(stream))
    freeze=dict(schema_version=1,model_signature=engine.signature,config=engine.config,
                runner_sha256=sha(ROOT/'scripts/upload_video_inference.py'),
                policy_sha256=sha(ROOT/'scripts/placement_events_v1.py'),
                sources=rows,reuse_verified=str(args.reuse_verified) if args.reuse_verified else None,
                reuse_note='Cached checks retain their original runner SHA; inference weights/policy must match. New executions use the current runner SHA.',
                training_performed=False,operational_alerts_validated=False)
    freeze_path=args.output/'freeze.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text())!=freeze:raise ValueError('Frozen inputs changed; choose a new output directory')
    freeze_path.write_text(json.dumps(freeze,indent=2)+'\n');runs=[]
    for index,row in enumerate(rows):
        source=(ROOT/row['source']).resolve();source.relative_to((ROOT/'data/raw').resolve())
        if sha(source)!=row['sha256']:raise ValueError('A registered recording differs from its fingerprint')
        folder=args.output/source.stem;folder.mkdir(exist_ok=True);marker=folder/'verified.json'
        if args.reuse_verified and not marker.exists():
            cached=args.reuse_verified/source.stem;cached_marker=cached/'verified.json'
            if cached_marker.exists():
                previous=json.loads(cached_marker.read_text())
                if previous['source_sha256']!=row['sha256'] or previous['model_signature']!=engine.signature:raise ValueError('Cached inputs differ')
                shutil.copytree(cached,folder,dirs_exist_ok=True)
                previous['reused_from']=str(cached);marker.write_text(json.dumps(previous,indent=2)+'\n')
        if marker.exists():
            prior=json.loads(marker.read_text())
            if prior['model_signature']!=engine.signature or prior['source_sha256']!=row['sha256']:raise ValueError('Stale result marker')
            summary=json.loads((folder/'summary.json').read_text())
            for name in artifact_names(summary):
                if not (folder/name).is_file():raise ValueError('Result is incomplete')
            if sha(folder/'events.json')!=summary['events_sha256'] or sha(folder/'detections.json')!=summary['detections_sha256'] or sha(folder/'source.mp4')!=summary['normalized_sha256'] or sha(folder/'annotated.mp4')!=summary['annotated_sha256']:raise ValueError('Result fingerprint differs')
            runs.append(prior);continue
        print(f'Processing {source.name} ({index+1}/{len(rows)}); proposals remain masked during source review',flush=True)
        last=[0]
        def progress(stage,percent,done,total):
            status=dict(source=source.name,index=index+1,total_sources=len(rows),stage=stage,progress=percent,frames_done=done,frames_total=total)
            (args.output/'progress.json').write_text(json.dumps(status))
            if time.monotonic()-last[0]>=30:print(source.name,stage,done,total,flush=True);last[0]=time.monotonic()
        summary=engine.process(source,folder,progress,stop)
        if summary['source_sha256']!=row['sha256']:raise ValueError('Recording changed during processing')
        verified=dict(source=row['source'],source_sha256=row['sha256'],normalized_sha256=summary['normalized_sha256'],model_signature=summary['model_signature'],
                      runner_sha256=summary['runner_sha256'],frames=summary['video']['frames'],fps=summary['video']['fps'],duration_seconds=summary['video']['duration_seconds'],
                      session_group=row['session_group'],split='development_only',event_labels='pending_ai_visual_review',independent_accuracy=False)
        marker.write_text(json.dumps(verified,indent=2)+'\n');runs.append(verified)
        (folder/'annotated-intermediate.mp4').unlink(missing_ok=True)
        (args.output/'runs.json').write_text(json.dumps(runs,indent=2)+'\n')
    print(f'Completed {len(runs)} original-recording checks; event accuracy remains unmeasured until reference review',flush=True)


if __name__=='__main__':main()
