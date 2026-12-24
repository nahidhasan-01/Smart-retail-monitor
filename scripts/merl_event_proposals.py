"""Conservative shelf-motion proposals; trajectories do not establish pickup/return."""
from collections import deque

SETTINGS = dict(shelf_edge_y=330, near_y=370, far_y=410,
                minimum_observations=6, endpoint_observations=3,
                maximum_gap=3, maximum_duration=90, cooldown=60)

class ShelfMotionProposer:
    def __init__(self):
        self.history = {}
        self.last_frame = -1
        self.last_event = {}

    def step(self, frame, observations):
        """Input only current confirmed continuity/person links. Never fill detection gaps."""
        if frame <= self.last_frame:
            raise ValueError('Frames must strictly increase')
        self.last_frame = frame
        seen = set()
        events = []
        for row in observations:
            cid, person = row['continuity_id'], row['linked_person_id']
            if cid is None or person is None:
                continue
            if cid in seen:
                raise ValueError('Duplicate continuity ID in current frame')
            seen.add(cid)
            box = row['box']
            if len(box) != 4 or not all(__import__('math').isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError('Invalid box')
            y = (box[1] + box[3]) / 2
            key = (cid, person)
            # An actor change invalidates the prior trajectory, even if it changes back.
            for old in list(self.history):
                if old[0] == cid and old != key:
                    del self.history[old]
            h = self.history.setdefault(key, deque())
            if h and frame - h[-1][0] > SETTINGS['maximum_gap']:
                h.clear()
            h.append((frame, y))
            while h and frame - h[0][0] > SETTINGS['maximum_duration']:
                h.popleft()
            if len(h) < SETTINGS['minimum_observations']:
                continue
            n = SETTINGS['endpoint_observations']
            for direction, first, last in [
                ('pickup_candidate', lambda y:y <= SETTINGS['near_y'], lambda y:y >= SETTINGS['far_y']),
                ('shelf_return_candidate', lambda y:y >= SETTINGS['far_y'], lambda y:y <= SETTINGS['near_y'])]:
                if not all(last(y) for _, y in list(h)[-n:]):
                    continue
                origins = list(h)[:-n]
                runs = [origins[i:i+n] for i in range(len(origins)-n+1)
                        if all(first(y) for _, y in origins[i:i+n])]
                if not runs:
                    continue
                start = runs[-1][0][0]
                if frame - self.last_event.get((key, direction), -100000) < SETTINGS['cooldown']:
                    continue
                events.append(dict(kind=direction, start_frame=start, end_frame=frame,
                    continuity_id=cid, linked_person_id=person,
                    status='needs_visual_confirmation', outcome_verified=False,
                    evidence='same linked continuity ID moved between shelf-edge and aisle bands',
                    observation_count=len(h), start_center_y=runs[-1][0][1], end_center_y=y))
                self.last_event[key, direction] = frame
                # Require a fresh reverse movement after a proposal.
                tail=list(h)[-n:];h.clear();h.extend(tail)
                break
        for key in list(self.history):
            if frame - self.history[key][-1][0] > SETTINGS['maximum_gap']:
                del self.history[key]
        return events
