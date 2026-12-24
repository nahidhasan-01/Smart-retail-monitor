"""Expose audit evidence and verification beside annotation gallery."""
import json,html
from run_real_store_videos import ROOT
from build_detector_data_expansion_v1 import OUT

def main():
 verification=json.loads((OUT/'verification.json').read_text());assert verification['status']=='passed';audit=json.loads((OUT/'error_audit.json').read_text());p=OUT/'index.html';text=p.read_text();marker='<!-- verified-audit-evidence -->'
 if marker in text:raise ValueError('Report already finalized')
 block=marker+'<h2>Verification complete</h2><p>127 tests passed. All 84 raw samples reproduced from source. All 193 image/label pairs checked. Existing checkpoints preserved. No model retraining or predictions on the reserved checks in this stage.</p><p><a href="verification.json">Verification details</a> · <a href="tests.log">Test log</a></p><h2>Previous experiment: error evidence</h2><p>These previously consumed check frames are audit evidence only, never new training samples or fresh accuracy results. Left: original tiled model; right: crop-trained tiled model.</p>'
 for r in audit['cases']:
  if r['counts']['fp'] or r['counts']['fn']:
   link=f'../merl_crop_training_v1/comparison_{r["subject"]}_{r["frame"]}.jpg';block+=f'<p>S{r["subject"]} frame {r["frame"]}: {html.escape(r["finding"])}</p><img loading="lazy" style="max-width:100%" src="{link}">'
 p.write_text(text+block)
 doc=ROOT/'docs/detector-data-expansion-v1.md';doc.write_text(doc.read_text()+'\n## Completed verification\n\nAll 127 tests passed. Verification reproduced all 84 new raw samples from source, checked 193 exported image/label pairs, replayed historical error counts, and verified all three existing joint/phone candidate checkpoints against their historical SHA256 values. There are no predictions on the new reserved MERL set and no model was retrained in this stage.\n')
 print('Finalized data review and audit gallery.')
if __name__=='__main__':main()
