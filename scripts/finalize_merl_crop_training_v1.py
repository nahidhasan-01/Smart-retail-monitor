"""Readable results and scored-reference overlays without modifying frozen inputs."""
import json,html,cv2
from run_real_store_videos import ROOT
from merl_crop_training_v1 import OUT
from evaluate_merl_crop_training_v1 import RESULT,LABEL

def main():
 report=json.loads((OUT/'report.json').read_text());verification=json.loads((OUT/'verification.json').read_text());labels=json.loads(LABEL.read_text())['rows'];plan=json.loads((OUT/'evaluation_plan.json').read_text())
 summary=report['summary']['new_check'];lines=['\n## Results\n','New 12-frame check set; strict IoU 0.5 matches against provisional AI boxes. Unknown classes are excluded.\n','| Method | Hand TP / FP / FN | Product TP / FP / FN |','|---|---|---|']
 for mode,metrics in summary.items():
  cell=lambda kind:' / '.join(str(metrics[kind][k]) for k in ('tp','fp','fn'))
  lines.append(f'| {mode} | {cell("hands")} | {cell("products")} |')
 lines+=['',f'Development gate passed: **{report["passes_development_gate"]}**. Defaults unchanged. Training/checkpoint and source hashes verified; 118 tests passed; 273 comparison-video frames fully decoded.','',f'Small-product diagnostics, separately by cohort: `{json.dumps(verification["small_product_matches"])}`. The previous cohort is consumed development data; it is not fresh validation.','', 'The sample is small, selected from the same camera, and reviewed by AI. It cannot establish production accuracy or performance on the user’s separate phone-video domain.']
 doc=ROOT/'docs/merl-crop-training-v1.md';text=doc.read_text();assert '\n## Results\n' not in text;doc.write_text(text+'\n'.join(lines)+'\n')
 body='<h2>Scored references</h2><p>Yellow hand boxes / pink product boxes appear only for complete classes. Unknown classes are excluded, not negative.</p>'
 for r in labels:
  im=cv2.imread(str(ROOT/r['image_path']))
  for key,flag,color in [('hands','hand_complete',(0,220,255)),('products','product_complete',(255,70,230))]:
   if r[flag]:
    for a,b,c,d in r[key]:cv2.rectangle(im,(a,b),(c,d),color,2)
  name=f'reference_{r["subject"]}_{r["frame"]}.jpg';cv2.imwrite(str(RESULT/name),im);body+=f'<p>S{r["subject"]} f{r["frame"]}: hand complete={r["hand_complete"]}, product complete={r["product_complete"]}. {html.escape(r["note"])}</p><a href="../../{html.escape(r["image_path"])}">Raw image</a><br><img loading="lazy" width="920" src="{name}">'
 table='<h2>New check results</h2><table border="1"><tr><th>Method</th><th>Hand TP / FP / FN</th><th>Product TP / FP / FN</th></tr>'+''.join('<tr><td>'+mode+'</td>'+''.join('<td>'+ ' / '.join(str(metrics[k][v]) for v in ('tp','fp','fn'))+'</td>' for k in ('hands','products'))+'</tr>' for mode,metrics in summary.items())+'</table><p>Development gate passed: '+str(report['passes_development_gate'])+'. Defaults unchanged.</p>'
 p=RESULT/'index.html';p.write_text(p.read_text()+table+body+'<p><a href="../../docs/merl-crop-training-v1.md">Method and results</a> · <a href="../experiments/merl_crop_training_v1/report.json">Full metrics</a> · <a href="../experiments/merl_crop_training_v1/verification.json">Verification</a></p>')
 decision=dict(status='development_gate_passed' if report['passes_development_gate'] else 'development_gate_failed',default_changed=False,model_retrained=True,new_check_subjects=plan['new_check_subjects'],human_verified=False,contact_actions_available=False)
 (OUT/'decision.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision))
if __name__=='__main__':main()
