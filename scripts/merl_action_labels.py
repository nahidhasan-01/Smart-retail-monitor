"""Read raw MERL tlabs intervals without turning action labels into object boxes."""
import numpy as np
from scipy.io import loadmat

def read_intervals(path,frame_count,index_base=1):
 if index_base not in (0,1):raise ValueError('Index base must be zero or one')
 raw=loadmat(path)['tlabs']
 if raw.size!=5 or raw.dtype!=object:raise ValueError('Expected five tlabs cells')
 rows=[]
 for slot,cell in enumerate(raw.ravel(),1):
  values=np.asarray(cell)
  if values.size==0:continue
  if values.ndim!=2 or values.shape[1]!=2:raise ValueError('Intervals must be K by 2')
  for start,end in values:
   if not np.isfinite([start,end]).all() or start!=int(start) or end!=int(end):raise ValueError('Noninteger/nonfinite interval')
   start,end=int(start),int(end);a,b=start-index_base,end-index_base
   if not 0<=a<=b<frame_count:raise ValueError(f'Out-of-bounds label slot {slot}: {start},{end} for {frame_count} frames')
   rows.append(dict(label_slot=slot,raw_start=start,raw_end=end,start_frame=a,end_frame_inclusive=b))
 return sorted(rows,key=lambda x:(x['start_frame'],x['label_slot'],x['end_frame_inclusive']))

def active_slots(rows,frame):
 return sorted({r['label_slot'] for r in rows if r['start_frame']<=frame<=r['end_frame_inclusive']})
