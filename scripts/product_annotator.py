"""Loopback-only, single-user product box review tool."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse
from products import check_box

HTML = '''<!doctype html><meta charset="utf-8"><title>MERL product review</title>
<style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}button{padding:10px;margin:4px}canvas{width:100%;max-width:1100px;touch-action:none;background:#000}#status{color:#9fe0b6}</style>
<h1>Product bounding-box review</h1><p>Draw tight boxes around clearly visible, individual products, including products held in hands. Label visible shelf products consistently. Do not box hands, shelves or an entire shelf as one product. Skip indistinguishable items. Inspect the full image before saving an empty frame.</p>
<p><button id="prev">Previous</button><button id="next">Next</button><button id="undo">Undo box</button><button id="clear">Clear boxes</button><button id="save">Save and mark reviewed</button></p>
<p id="info"></p><canvas id="canvas"></canvas><p id="status"></p>
<script>
let rows=[],index=0,boxes=[],start=null,img=new Image(),dirty=false;
const c=document.getElementById('canvas'),ctx=c.getContext('2d'),status=document.getElementById('status');
function draw(preview){ctx.drawImage(img,0,0);ctx.strokeStyle='#44ff88';ctx.lineWidth=2;for(let b of [...boxes,...(preview?[preview]:[])]){let [x,y,w,h]=b;ctx.strokeRect((x-w/2)*c.width,(y-h/2)*c.height,w*c.width,h*c.height)}}
function point(e){let r=c.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))]}
function rect(a,b){return [(a[0]+b[0])/2,(a[1]+b[1])/2,Math.abs(a[0]-b[0]),Math.abs(a[1]-b[1])]}
function load(){let r=rows[index];boxes=r.boxes.map(b=>[...b]);dirty=false;start=null;document.getElementById('info').textContent=`${index+1}/${rows.length} · ${r.image} · ${r.time_seconds}s · ${r.reviewed?'Reviewed':'Unreviewed'} · ${rows.filter(r=>r.reviewed).length} reviewed`;status.textContent='';img.onload=()=>{c.width=img.width;c.height=img.height;draw()};img.src='/'+r.image}
function move(d){if(dirty&&!confirm('Discard unsaved boxes?'))return;index=Math.max(0,Math.min(rows.length-1,index+d));load()}
c.onpointerdown=e=>{start=point(e);c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(start)draw(rect(start,point(e)))};
c.onpointerup=e=>{if(!start)return;let b=rect(start,point(e));start=null;if(b[2]*c.width>=2&&b[3]*c.height>=2){boxes.push(b);dirty=true}draw()};c.onpointercancel=()=>{start=null;draw()};
document.getElementById('prev').onclick=()=>move(-1);document.getElementById('next').onclick=()=>move(1);
document.getElementById('undo').onclick=()=>{boxes.pop();dirty=true;draw()};document.getElementById('clear').onclick=()=>{if(confirm('Clear all boxes?')){boxes=[];dirty=true;draw()}};
document.getElementById('save').onclick=async()=>{if(!boxes.length&&!confirm('Confirm you inspected this image and it has no labelable products?'))return;try{let response=await fetch('/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index,boxes})});let result=await response.json();if(!response.ok)throw Error(result.error);rows[index].boxes=boxes.map(b=>[...b]);rows[index].reviewed=true;dirty=false;load();status.textContent='Review saved to disk.'}catch(e){status.textContent=e.message}};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
fetch('/frames.json').then(r=>r.json()).then(r=>{rows=r;load()}).catch(e=>status.textContent=e.message);
</script>'''

def serve(root,port):
    records=json.loads((root/'frames.json').read_text())
    images={ '/'+r['image']:root/r['image'] for r in records }
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data,kind='application/json'):
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/':self.reply(200,HTML.encode(),'text/html; charset=utf-8')
            elif path=='/frames.json':self.reply(200,json.dumps(records).encode())
            elif path in images:self.reply(200,images[path].read_bytes(),'image/jpeg')
            else:self.reply(404,b'{}')
        def do_POST(self):
            origin=self.headers.get('Origin')
            if self.path!='/review' or origin not in (None,f'http://127.0.0.1:{port}',f'http://localhost:{port}') or self.headers.get('Content-Type')!='application/json':
                self.reply(403,b'{"error":"Request rejected"}');return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<100000:raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(size)); i=data['index']; boxes=data['boxes']
                if type(i)!=int or not 0<=i<len(records) or not isinstance(boxes,list):raise ValueError('Invalid review')
                for box in boxes:check_box(box)
                row=records[i];label=root/'labels'/row['split']/(Path(row['image']).stem+'.txt')
                content=''.join('0 '+' '.join(format(v,'.10f') for v in box)+'\n' for box in boxes)
                temp=label.with_suffix('.tmp');temp.write_text(content);temp.replace(label)
                row['boxes']=boxes;row['reviewed']=True
                temp=root/'frames.tmp';temp.write_text(json.dumps(records,indent=2)+'\n');temp.replace(root/'frames.json')
                self.reply(200,b'{"saved":true}')
            except (ValueError,KeyError,TypeError,OSError) as exc:self.reply(400,json.dumps({'error':str(exc)}).encode())
    print(f'Product annotation: http://127.0.0.1:{port} (Ctrl+C to stop)',flush=True)
    HTTPServer(('127.0.0.1',port),Handler).serve_forever()
