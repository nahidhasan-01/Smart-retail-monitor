"""Run the pinned person/product development baseline without basket inference."""
import argparse,json,subprocess,sys
from pathlib import Path
from run_real_store_videos import sha
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true',help='Verify configuration and model hashes without processing video');p.add_argument('--source-name',help='One existing registered phone filename; omit to process all five');args=p.parse_args()
 config=json.loads((ROOT/'configs/current_phone_baseline.json').read_text());sources=json.loads((ROOT/config['source_registry']).read_text());names={Path(r['source']).name for r in sources}
 if args.source_name and args.source_name not in names:p.error('Choose a registered source: '+', '.join(sorted(names)))
 for key in ('product','person'):
  model=ROOT/config[key+'_model']
  if not model.is_file() or sha(model)!=config[key+'_sha256']:raise ValueError(key+' model differs from pinned baseline')
 if config['baskets_enabled'] or config['placement_recognition'] or config['alerts_enabled']:raise ValueError('Unsupported baseline configuration')
 command=[sys.executable,str(ROOT/'scripts/run_real_store_videos.py'),'--model',str(ROOT/config['product_model']),'--person-imgsz',str(config['person_imgsz']),'--crop-memory-frames',str(config['crop_memory_frames'])]
 if args.source_name:command+=['--source-name',args.source_name]
 if args.check:print(json.dumps(dict(status='verified',baskets_enabled=False,registered_sources=sorted(names),command=command),indent=2));return
 subprocess.run(command,cwd=ROOT,check=True)
if __name__=='__main__':main()
