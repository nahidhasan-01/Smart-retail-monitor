"""Fixed-weight full-frame plus overlapping detail tiles; no tracking/contact inference."""
import math,time
from report_real_store_video_run import overlap

SETTINGS=dict(tile_size=512,minimum_overlap=.20,input_size=960,confidence=.25,
              model_nms_iou=.45,merge_iou=.45,internal_edge_margin=2.)

def tile_windows(width,height,tile_size=512,minimum_overlap=.20):
 if any(not isinstance(v,int) or v<=0 for v in (width,height,tile_size)) or not 0<=minimum_overlap<1:
  raise ValueError('Invalid image/tile dimensions or overlap')
 def starts(size):
  last=max(0,size-tile_size);count=math.ceil(last/(tile_size*(1-minimum_overlap)))+1
  return [round(i*last/(count-1)) for i in range(count)] if count>1 else [0]
 return [(x,y,min(width,x+tile_size),min(height,y+tile_size)) for y in starts(height) for x in starts(width)]

def lift_detection(box,confidence,class_id,window,width,height,origin):
 """Reject tile-edge fragments; actual image-edge detections may be clipped."""
 x,y,z,t=window;cw,ch=z-x,t-y
 if len(box)!=4 or not all(math.isfinite(v) for v in [*box,confidence]) or class_id not in (0,1) or not 0<=confidence<=1:
  raise ValueError('Invalid detection values/class')
 a,b,c,d=box
 if not 0<=a<c<=cw or not 0<=b<d<=ch:raise ValueError('Detection outside crop')
 margin=SETTINGS['internal_edge_margin']
 if (x>0 and a<=margin) or (y>0 and b<=margin) or (z<width and c>=cw-margin) or (t<height and d>=ch-margin):return None
 return dict(box=[a+x,b+y,c+x,d+y],confidence=float(confidence),class_id=int(class_id),origin=origin)

def merge_detections(rows,iou=.45):
 if not 0<=iou<=1:raise ValueError('Invalid merge threshold')
 ranked=sorted(enumerate(rows),key=lambda item:(-item[1]['confidence'],item[1]['origin']!='full',item[0]));kept=[];suppressed=[]
 for index,row in ranked:
  match=next((i for i,k in enumerate(kept) if k['class_id']==row['class_id'] and overlap(k['box'],row['box'])>iou),None)
  if match is None:kept.append(dict(row,raw_candidate_index=index))
  else:suppressed.append(dict(raw_candidate_index=index,kept_index=match))
 return kept,suppressed

def predict_detail(model,image):
 """Reuse the exact full pass for both baseline and merged candidate."""
 height,width=image.shape[:2];settings=dict(conf=SETTINGS['confidence'],iou=SETTINGS['model_nms_iou'],imgsz=SETTINGS['input_size'],device='cpu',verbose=False)
 start=time.perf_counter();prediction=model.predict(image,**settings)[0];full=[]
 for a,b,c,d,confidence,cls in prediction.boxes.data.tolist():
  row=lift_detection([a,b,c,d],confidence,int(cls),(0,0,width,height),width,height,'full')
  if row is not None:full.append(row)
 full_seconds=time.perf_counter()-start;raw=list(full);rejected=[];start=time.perf_counter();tiles=[]
 for window in tile_windows(width,height,SETTINGS['tile_size'],SETTINGS['minimum_overlap']):
  if window==(0,0,width,height):continue
  x,y,z,t=window;origin=f'tile_{x}_{y}';tiles.append(window);prediction=model.predict(image[y:t,x:z],**settings)[0]
  for a,b,c,d,confidence,cls in prediction.boxes.data.tolist():
   row=lift_detection([a,b,c,d],confidence,int(cls),window,width,height,origin)
   if row is None:rejected.append(dict(box=[a,b,c,d],confidence=confidence,class_id=int(cls),window=list(window),reason='internal_tile_edge_fragment'))
   else:raw.append(row)
 tile_seconds=time.perf_counter()-start;start=time.perf_counter();candidate,suppressed=merge_detections(raw,SETTINGS['merge_iou']);merge_seconds=time.perf_counter()-start
 return dict(full=full,candidate=candidate,raw_candidates=raw,edge_rejected=rejected,merge_suppressed=suppressed,tiles=tiles,timing=dict(full_seconds=full_seconds,tile_seconds=tile_seconds,merge_seconds=merge_seconds,candidate_total_seconds=full_seconds+tile_seconds+merge_seconds))
