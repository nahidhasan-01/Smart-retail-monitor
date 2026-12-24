"""Apply a raw-video-confirmed validation correction and publish every retained label."""
import hashlib
import html
import json
from pathlib import Path
import shutil
import cv2
import torch
import yaml
from ultralytics import YOLO
from products import ROOT,validate
from calibrate_aisle_products import measure


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


def main():
    source=ROOT/'data/retail/aisle_products_v5';destination=ROOT/'data/retail/aisle_products_v6';out=ROOT/'outputs/aisle_v6_audit'
    assert not destination.exists(),'Refuse to overwrite audited dataset'
    validate(source)
    source_lock=json.loads((ROOT/'outputs/aisle_v5_review/dataset_lock.json').read_text())
    for filename,checksum in source_lock.items():assert digest(ROOT/filename)==checksum,filename
    rows=json.loads((source/'frames.json').read_text())
    target='images/val/24_1_f001310.jpg'
    correction=dict(image=target,added_box_xyxy=[627,137,655,168],reason='Separate yellow packet below forearm, confirmed with raw source frames 784,1000,1280,1300,1310,1320,1340,1400; only visible portion boxed',label_status='AI visual re-audit; independent human review pending')
    dump(ROOT/'scripts/annotations/aisle_v6_corrections.json',dict(source_dataset=str(source),scope='Individual visible products within [0,330,920,680] only',corrections=[correction]))
    shutil.copytree(source,destination)
    r=next(r for r in rows if r['image']==target);assert r['split']=='val' and len(r['boxes'])==1
    before=list(r['boxes']);x1,y1,x2,y2=correction['added_box_xyxy'];r['boxes'].append([(x1+x2)/1840,(y1+y2)/700,(x2-x1)/920,(y2-y1)/350])
    r['annotation_note']=correction['reason'];r['reviewer']='Codex source-video re-audit; independent human review pending'
    label=Path(target.replace('images/','labels/')).with_suffix('.txt')
    (destination/label).write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in b)+'\n' for b in r['boxes']))
    (destination/'frames.json').write_text(json.dumps(rows,indent=2)+'\n')
    (destination/'data.yaml').write_text(yaml.safe_dump(dict(path=str(destination),train='images/train',val='images/val',test='images/test',names={0:'product'}),sort_keys=False))
    for p in (destination/'labels').glob('*.cache'):p.unlink()
    # Training is byte-identical: the change fixes the benchmark, not the training examples.
    for row in rows:
        assert (source/row['image']).read_bytes()==(destination/row['image']).read_bytes()
        lp=Path(row['image'].replace('images/','labels/')).with_suffix('.txt')
        if row['image']!=target:assert (source/lp).read_bytes()==(destination/lp).read_bytes()
    assert not {'16','20','25','31'} & {str(r['group']) for r in rows}
    counts=validate(destination)
    locks={str(p.relative_to(ROOT)):digest(p) for p in destination.rglob('*') if p.is_file() and p.suffix in {'.jpg','.txt','.json','.yaml'}}
    dump(out/'dataset_lock.json',locks)
    selection=json.loads((ROOT/'outputs/models/aisle_products_v5_selected.json').read_text())
    model_path=ROOT/'outputs/models/aisle_products_v5_selected.pt'
    assert digest(model_path)==selection['model_sha256']
    fixed=dict(model=str(model_path),model_sha256=selection['model_sha256'],confidence=selection['confidence'],nms_iou=selection['nms_iou'],imgsz=selection['imgsz'],dataset=str(destination),annotation_correction_sha256=digest(ROOT/'scripts/annotations/aisle_v6_corrections.json'),policy='Re-evaluate fixed deployed V5 settings; no checkpoint selection, threshold sweep or held-out group reuse')
    dump(out/'fixed_evaluation_plan.json',fixed)
    torch.set_num_threads(4);model=YOLO(str(model_path));frames=[];oldframes=[]
    for row in rows:
        if row['split']!='val':continue
        result=model.predict(str(destination/row['image']),conf=fixed['confidence'],iou=fixed['nms_iou'],imgsz=fixed['imgsz'],device='cpu',verbose=False)[0]
        boxes=[]
        for x,y,w,h in row['boxes']:boxes.append([(x-w/2)*920,(y-h/2)*350,(x+w/2)*920,(y+h/2)*350])
        f=dict(image=row['image'],targets=boxes,boxes=result.boxes.xyxy.cpu().tolist(),scores=result.boxes.conf.cpu().tolist());frames.append(f)
        old=dict(f)
        if row['image']==target:old['targets']=boxes[:len(before)]
        oldframes.append(old)
    metrics=measure(frames,fixed['confidence'],1.0);metrics['nms_iou']=fixed['nms_iou']
    oldmetrics=measure(oldframes,fixed['confidence'],1.0);oldmetrics['nms_iou']=fixed['nms_iou']
    dump(out/'validation.json',dict(plan=fixed,images=len(frames),targets=sum(len(f['targets']) for f in frames),before_correction=oldmetrics,after_correction=metrics,frames=frames,interpretation='Label revision changes benchmark; this is not a new model improvement or independent test'))
    ordered=json.loads((out/'sources.json').read_text());rowmap={r['image']:r for r in rows};records=[]
    details={44:'Both hands empty; motion blur can resemble pink packaging',83:'Cream garment under white cardigan; hands above crop',84:'Green neck lanyard, not a carried product',96:'Empty hands; white watch band',107:'White ID badge on neck lanyard, confirmed at frame 2115',108:'Products, if any, fully occluded behind torso; no identifiable visible extent',109:'Empty visible hand; other hand beyond crop',127:'One visible packet at crop edge; second packet above crop/occluded',154:'Yellow packet in hand near green shoe; existing box retained',227:'One visible pink packet; cream region is clothing',234:'One yellow packet; existing box retained',294:correction['reason']}
    cards=[]
    for index,original in enumerate(ordered):
        row=rowmap[original['image']];im=cv2.imread(str(destination/row['image']))
        for x,y,w,h in row['boxes']:cv2.rectangle(im,(round((x-w/2)*920),round((y-h/2)*350)),(round((x+w/2)*920),round((y+h/2)*350)),(0,220,0),2)
        filename=f'audited_{index:03}.jpg';cv2.imwrite(str(out/filename),im)
        status='Annotated product' if row['boxes'] else 'Reviewed empty crop'
        if row['image']==target:status='Corrected missing product'
        note=details.get(index,'Screened for visible products and additional unboxed instances')
        if index in [23,104,105]:note='Exposure flash already present in historical dataset; zero labels; flag for future data collection cleanup'
        record=dict(index=index,image=row['image'],split=row['split'],status=status,boxes=len(row['boxes']),audit_method='Full-crop contact sheet with existing boxes; selected ambiguities checked at native resolution and adjacent raw frames',note=note,independent_human_review=False)
        records.append(record)
        kind='empty' if not row['boxes'] else 'positive'
        cards.append(f'<article data-kind="{kind}" data-split="{row["split"]}" data-name="{html.escape(row["image"])}"><h3>{index}: {html.escape(Path(row["image"]).name)}</h3><p>{row["split"]} · {status} · {len(row["boxes"])} boxes</p><p>{html.escape(note)}</p><a href="{filename}"><img loading="lazy" src="{filename}" width="920" height="350"></a></article>')
    dump(out/'audit_records.json',dict(dataset=str(destination),counts=counts,corrections=[correction],records=records,review_quality='AI-assisted audit, not independently human-certified'))
    candidates=json.loads((ROOT/'scripts/annotations/aisle_v5_annotations.json').read_text())['rows'];excluded=[r for r in candidates if r['excluded']]
    dump(out/'excluded_candidates.json',dict(policy='Not used as negative training labels. Excluded raw candidates remain outside the retained dataset.',rows=excluded))
    candidate_cards=[]
    for r in excluded:
        candidate_cards.append(f'<article><h3>Candidate {r["index"]}: group {r["group"]}, take {r["take"]}, frame {r["frame"]}</h3><p>EXCLUDED — not used for training or evaluation. {html.escape(r.get("note",""))}</p><img loading="lazy" src="../aisle_v5_review/{r["index"]:03}.jpg" width="920" height="350"></article>')
    style='<style>body{font:16px system-ui;background:#17212b;color:#eee;margin:24px;max-width:1100px}a{color:#8df}img{max-width:100%;height:auto}article{padding:12px;margin:18px 0;border:1px solid #678}select,input{font:inherit;padding:8px}nav{position:sticky;top:0;background:#17212b;padding:12px}h3{overflow-wrap:anywhere}</style>'
    (out/'excluded.html').write_text('<!doctype html><meta charset="utf-8"><title>Excluded raw candidates</title>'+style+'<h1>Excluded raw candidates</h1><p>These images are outside the dataset. Missing boxes here are not empty training labels.</p><a href="index.html">Back to retained dataset</a>'+''.join(candidate_cards))
    page='<!doctype html><meta charset="utf-8"><title>Complete product annotation audit</title>'+style+'<h1>Complete retained annotation review</h1><p>304 original crops: 183 with product boxes and 121 reviewed empty crops. Green boxes cover individual visible products in the lower aisle crop. Shelf products outside this crop are outside scope. AI audit; independent human review pending.</p><p><a href="results.md">Audit results</a> · <a href="excluded.html">Excluded raw candidates</a> · <a href="../aisle_v5_holdout/index.html">Historical V5 detection evaluation</a></p><nav><select id="kind"><option value="all">All annotation statuses</option><option value="positive">Products boxed</option><option value="empty">Reviewed empty crops</option></select> <select id="split"><option value="all">All splits</option><option>train</option><option>val</option><option>test</option></select> <input id="search" placeholder="Find filename"><span id="count"></span></nav>'+''.join(cards)+'''<script>function filter(){let n=0;document.querySelectorAll('article').forEach(a=>{let visible=(kind.value==='all'||a.dataset.kind===kind.value)&&(split.value==='all'||a.dataset.split===split.value)&&a.dataset.name.toLowerCase().includes(search.value.toLowerCase());a.hidden=!visible;n+=visible});count.textContent=' '+n+' images'}const kind=document.getElementById('kind'),split=document.getElementById('split'),search=document.getElementById('search'),count=document.getElementById('count');[kind,split,search].forEach(e=>e.addEventListener('input',filter));filter();</script>'''
    (out/'index.html').write_text(page)
    lines=['# Missing-label audit','',
        'Screened all 304 retained original V5 crops: 121 empty labels and 183 product-bearing images. Existing boxes were shown during the full-crop screen to look for additional omitted products. Twelve selected ambiguities were inspected at native resolution; seven plus the confirmed correction were checked against adjacent raw video. This is an AI visual audit, not independent human certification.','',
        '**Confirmed correction:** `images/val/24_1_f001310.jpg` contains a separate partly occluded yellow packet below the forearm. Added visible box `[627,137,655,168]` alongside the existing orange packet. The nearby frame 1207 does not have a distinguishable visible yellow extent and was not given an inferred hidden box.','',
        'No missing visible products were confirmed in the 121 retained empty crops in this screen. Most contain empty hands, only clothing/footwear, or products entirely outside/occluded within the aisle crop. Three historical exposure-flash negatives are flagged in the gallery. Excluded candidate images are not retained empty labels. The prior V5 gallery displayed only the new additions, so it did not show the complete retained dataset.','',
        'Corrections are stored in `data/retail/aisle_products_v6`. All original images and all training/development-test labels are byte-identical to V5; only one validation label changed. V5 model weights, frozen annotations, metrics and videos remain historical artifacts. There is no reason to retrain on an evaluation-only label correction, and no threshold sweep was performed.','',
        f'Fixed selected V5 settings: confidence {fixed["confidence"]}, NMS IoU {fixed["nms_iou"]}, input {fixed["imgsz"]}, match IoU 0.5. Validation now has {sum(len(f["targets"]) for f in frames)} targets in 70 images. Before correction: TP {oldmetrics["tp"]}, FP {oldmetrics["fp"]}, FN {oldmetrics["fn"]}, F1 {oldmetrics["f1"]:.3f}. After correction: TP {metrics["tp"]}, FP {metrics["fp"]}, FN {metrics["fn"]}, precision {metrics["precision"]:.1%}, recall {metrics["recall"]:.1%}, F1 {metrics["f1"]:.3f}. This change reflects corrected ground truth, not model improvement.','',
        'Reserved groups 16, 20, 25 and 31 remain outside this dataset and were not re-evaluated or used to choose settings. Group 13 is a previously seen development split. No production claim follows from this same-camera audit.','',
        'Open [every retained annotation](index.html) or [excluded candidates](excluded.html). Annotation omissions, reviewed empty crops and missed detections in an annotated video are different issues: model-generated boxes do not replace reviewed dataset labels.','',
        'Verification: dataset bounds, manifest/YOLO agreement, split isolation, unchanged V5 dataset hashes, byte-identical training/test labels and frozen V5 checkpoint checksum passed. Reproduce into a fresh destination by adapting the paths in `scripts/audit_aisle_v6.py`; the script refuses to overwrite its destination.','',
        'Next: independently review the complete gallery, focusing on small fragments and multiple products, and report exact filenames for disagreements. Correct training labels before retraining; use a new reserved session for future final evaluation.']
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    for filename,checksum in source_lock.items():assert digest(ROOT/filename)==checksum,filename
    for filename,checksum in locks.items():assert digest(ROOT/filename)==checksum,filename
    print(json.dumps(dict(dataset=counts,correction=correction,validation=metrics),indent=2))

if __name__=='__main__':main()
