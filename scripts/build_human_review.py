"""Build a local, prediction-free human review page; preserve frozen annotations."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'outputs/aisle_multisession_review'

def main():
    rows = json.loads((REVIEW / 'annotations.json').read_text())['rows']
    page = TEMPLATE.replace('__ROWS__', json.dumps(rows).replace('</', '<\\/'))
    (REVIEW / 'human_review.html').write_text(page)
    print(REVIEW / 'human_review.html')

TEMPLATE = '''<!doctype html><meta charset="utf-8"><title>Independent product review</title>
<style>body{font:17px system-ui;max-width:1000px;margin:25px auto;background:#18212b;color:#eee}button,input,select,textarea{font:inherit;margin:5px;padding:8px}canvas{max-width:100%;touch-action:none;background:#333}textarea{width:90%}#message{color:#8fe5b0}</style>
<h1>Independent product annotation review</h1>
<p>Inspect the raw image first. Then reveal provisional boxes, correct visible product extents, and record your judgment. Predictions are excluded from this page. Excluded frames also need review. Saving a browser draft does not certify labels or change the frozen benchmark.</p>
<label>Reviewer <input id="name" placeholder="Your name"></label>
<button id="prev">Previous</button><button id="next">Next</button><select id="choose"></select>
<p id="info"></p><canvas id="canvas" width="920" height="350"></canvas><br>
<button id="reveal">Reveal / hide draft boxes</button><button id="undo">Undo last box</button><button id="clear">Clear boxes</button>
<p>Drag to draw a product box after revealing boxes. Coordinates refer to the 920 × 350 aisle crop. Empty visible scenes should have zero boxes; ambiguous instance counts should be marked uncertain.</p>
<label>Judgment <select id="status"><option value="pending">Pending</option><option value="accepted">Accepted original labels</option><option value="corrected">Corrected labels</option><option value="uncertain">Uncertain — needs adjudication</option></select></label>
<label><input type="checkbox" id="exclude">Exclude from scoring</label><br>
<textarea id="note" placeholder="Explain corrections, exclusions, or uncertainty"></textarea><br>
<button id="save">Save draft</button><button id="export">Download review JSON</button><p id="message"></p>
<p>Export before closing. Draft storage may depend on the browser when opening a local file. Keep the downloaded JSON separately; it never overwrites the historical evaluation.</p>
<script>
const rows=__ROWS__, key='sigmoix-human-review-v1', $=id=>document.getElementById(id), c=$('canvas'),ctx=c.getContext('2d');
let drafts={},position=0,shown=false,start=null,boxes=[],picture=new Image();
try { drafts=JSON.parse(localStorage.getItem(key)||'{}'); } catch(e) {}
for(const r of rows){let o=document.createElement('option');o.value=r.index;o.textContent=`${r.index}: group ${r.group}, frame ${r.frame}${r.excluded?' — excluded':''}`;$('choose').append(o);}
function paint(){ctx.clearRect(0,0,920,350);ctx.drawImage(picture,0,0);if(shown){ctx.strokeStyle='#23ff64';ctx.lineWidth=2;boxes.forEach(b=>ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]));}}
function load(){const r=rows[position],d=drafts[r.index];shown=false;start=null;boxes=structuredClone(d?d.boxes_xyxy:r.boxes_xyxy);$('choose').value=r.index;$('name').value=d?.reviewer_name||$('name').value;$('status').value=d?.human_status||'pending';$('exclude').checked=d?d.excluded:r.excluded;$('note').value=d?.correction_note||'';$('info').textContent=`${position+1}/${rows.length} · ${r.source} · frame ${r.frame} · raw image first`;$('message').textContent='';picture.onload=paint;picture.src=r.image;}
function capture(){const r=rows[position],status=$('status').value,name=$('name').value.trim(),note=$('note').value.trim();
if(status!=='pending'&&!name)throw Error('Enter the actual reviewer name before recording a judgment.');
if(['corrected','uncertain'].includes(status)&&!note)throw Error('Explain the correction or uncertainty.');
if($('exclude').checked&&status!=='pending'&&!note)throw Error('Explain why this image should be excluded.');
if(status==='accepted'&&(JSON.stringify(boxes)!==JSON.stringify(r.boxes_xyxy)||$('exclude').checked!==r.excluded))throw Error('Changed labels must be marked corrected or uncertain.');
drafts[r.index]={index:r.index,source:r.source,source_frame:r.frame,reviewer_name:name,human_status:status,excluded:$('exclude').checked,boxes_xyxy:structuredClone(boxes),correction_note:note,updated_at:new Date().toISOString()};
try{localStorage.setItem(key,JSON.stringify(drafts));}catch(e){$('message').textContent='Browser storage unavailable. Download JSON to preserve your draft.';}}
function save(){try{capture();$('message').textContent='Draft saved; export JSON to keep a separate copy.';return true;}catch(e){$('message').textContent=e.message;return false;}}
$('save').onclick=save;$('prev').onclick=()=>{if(save()){position=Math.max(0,position-1);load();}};$('next').onclick=()=>{if(save()){position=Math.min(rows.length-1,position+1);load();}};
$('choose').onchange=()=>{const n=Number($('choose').value);if(save()){position=rows.findIndex(r=>r.index===n);load();}else $('choose').value=rows[position].index;};
$('reveal').onclick=()=>{shown=!shown;paint();};$('undo').onclick=()=>{if(shown){boxes.pop();paint();}};$('clear').onclick=()=>{if(shown){boxes=[];paint();}};
function point(e){const r=c.getBoundingClientRect();return [Math.max(0,Math.min(920,(e.clientX-r.left)*920/r.width)),Math.max(0,Math.min(350,(e.clientY-r.top)*350/r.height))].map(Math.round);}
c.onpointerdown=e=>{if(shown){start=point(e);c.setPointerCapture(e.pointerId);}};
c.onpointerup=e=>{if(start){const p=point(e),b=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])];if(b[2]>b[0]&&b[3]>b[1])boxes.push(b);start=null;paint();}};c.onpointercancel=()=>{start=null;};
$('export').onclick=()=>{if(!save())return;const data={schema_version:1,coordinate_system:'920x350 aisle crop xyxy',benchmark:'aisle_multisession_review',status:'Human-entered review draft; requires validation and adjudication',rows:rows.map(r=>drafts[r.index]||{index:r.index,source:r.source,source_frame:r.frame,human_status:'pending'})};let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='human_review_draft.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);};load();
</script>'''

if __name__ == '__main__':
    main()
