"""Validate subject separation and exhaustive labels for joint hand/product training."""
import math
from pathlib import Path

def validate(train,checks):
 train_subjects={r['subject'] for r in train};check_subjects={r['subject'] for r in checks}
 if train_subjects & check_subjects:raise ValueError('Subject leakage')
 seen=set();hashes=set()
 for r in train+checks:
  key=(r['source'],r['frame'])
  if key in seen or r['image_sha256'] in hashes:raise ValueError('Duplicate image/frame')
  seen.add(key);hashes.add(r['image_sha256'])
  if Path(r['source']).stem.split('_')[0]!=r['subject']:raise ValueError('Subject/source mismatch')
  if not r['ai_reviewed'] or r['human_verified']:raise ValueError('Invalid review provenance')
  if not isinstance(r['frame'],int) or r['frame']<0:raise ValueError('Bad frame')
  if r in train and not r['joint_complete']:raise ValueError('Partial training labels')
  for kind in ['hands','products']:
   for box in r[kind]:
    if len(box)!=4 or not all(math.isfinite(x) for x in box):raise ValueError('Nonfinite/malformed box')
    a,b,c,d=box
    if not 0<=a<c<=920 or not 0<=b<d<=680:raise ValueError('Out-of-bounds box')
 return dict(training_subjects=sorted(train_subjects),check_subjects=sorted(check_subjects))
