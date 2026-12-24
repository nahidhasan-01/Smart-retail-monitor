"""Validate contact pilot annotations and prevent uncertain labels becoming negatives."""
import math

CONTACT_VALUES={'confirmed_contact','no_contact_visible','unknown','not_applicable'}
SPLITS={'train_pilot','check_pilot'}

def validate_rows(rows):
    seen=set();hashes=set();subjects={s:set() for s in SPLITS}
    for r in rows:
        if r['split'] not in SPLITS:
            raise ValueError('Invalid split')
        if str(r['subject'])!=r['source'].split('/')[-1].split('_')[0]:
            raise ValueError('Subject/source mismatch')
        subjects[r['split']].add(str(r['subject']))
        key=(r['source'],r['frame'])
        if key in seen or r['image_sha256'] in hashes:
            raise ValueError('Duplicate frame/image')
        seen.add(key);hashes.add(r['image_sha256'])
        if not isinstance(r['frame'],int) or r['frame']<0:
            raise ValueError('Invalid frame')
        if not r['ai_reviewed'] or r['human_verified']:
            raise ValueError('Invalid review provenance')
        ids=set()
        for kind in ('hands','products'):
            for obj in r[kind]:
                if obj['id'] in ids:raise ValueError('Duplicate instance ID')
                ids.add(obj['id']);a,b,c,d=obj['box']
                if not all(math.isfinite(x) for x in (a,b,c,d)) or not 0<=a<c<=r['width'] or not 0<=b<d<=r['height']:
                    raise ValueError('Invalid full-frame box')
        state=r['product_shelf_contact']
        if state not in CONTACT_VALUES:
            raise ValueError('Invalid contact state')
        if r['contact_training_eligible']!=(state in ('confirmed_contact','no_contact_visible') and r['product_annotation_complete']):
            raise ValueError('Uncertain contact must not enter supervised training')
        if state in ('confirmed_contact','no_contact_visible') and not r['products']:
            raise ValueError('Contact supervision needs a visible product')
        if state=='confirmed_contact' and (not r.get('contact_evidence') or not r['product_annotation_complete']):
            raise ValueError('Confirmed contact requires direct evidence and complete product labels')
        if r['visible_release']!='not_observed':
            raise ValueError('Pilot has no directly observed release labels')
        if r['product_annotation_complete'] and any(p['status']!='reviewed_visible_extent' for p in r['products']):
            raise ValueError('Uncertain products cannot be treated as exhaustive labels')
    if subjects['train_pilot'] & subjects['check_pilot']:
        raise ValueError('Subject leakage')


def export_objects(row, task):
    """None means exclude image, not an empty/background label."""
    if task not in ('hands','products'):
        raise ValueError('Unknown task')
    key='hand_annotation_complete' if task=='hands' else 'product_annotation_complete'
    return row[task] if row[key] else None
