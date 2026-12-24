"""Explicit product-class adapter; fixed MERL full+tiles, no hand supervision claim."""
import time
from merl_tiled_inference import SETTINGS,tile_windows,lift_detection,merge_detections

def product_rows(data,product_class,window,width,height,origin):
 """Filter source class BEFORE mapping products to canonical class1 for old merger."""
 rows=[];rejected=[]
 for a,b,c,d,confidence,cls in data:
  if int(cls)!=product_class:continue
  row=lift_detection([a,b,c,d],confidence,1,window,width,height,origin)
  if row is None:rejected.append(dict(box=[a,b,c,d],confidence=confidence,window=list(window),reason='internal_tile_edge_fragment'))
  else:rows.append(row)
 return rows,rejected

def predict_products(model,image,product_class):
 height,width=image.shape[:2];start=time.perf_counter();settings=dict(conf=.25,iou=.45,imgsz=960,device='cpu',verbose=False)
 data=model.predict(image,**settings)[0].boxes.data.tolist();full,_=product_rows(data,product_class,(0,0,width,height),width,height,'full');raw=list(full);rejected=[]
 for window in tile_windows(width,height):
  if window==(0,0,width,height):continue
  x,y,z,t=window;data=model.predict(image[y:t,x:z],**settings)[0].boxes.data.tolist();rows,bad=product_rows(data,product_class,window,width,height,f'tile_{x}_{y}');raw.extend(rows);rejected.extend(bad)
 candidate,suppressed=merge_detections(raw,.45)
 return dict(full=full,candidate=candidate,raw_candidates=raw,edge_rejected=rejected,merge_suppressed=suppressed,seconds=time.perf_counter()-start)

def development_gate(baseline,candidate,strict=True):
 return candidate['tp']>=baseline['tp'] and candidate['fp']<=baseline['fp'] and (not strict or candidate['tp']>baseline['tp'] or candidate['fp']<baseline['fp'])
