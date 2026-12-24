import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from render_bag_review_alarm import alarm_samples


class AlarmTests(unittest.TestCase):
    def test_no_events_means_silent_cue(self):self.assertFalse(np.any(alarm_samples(10,[])))
    def test_pocket_or_non_audible_events_are_silent(self):
        event=dict(kind='uncertain_pocket_interaction',audible_eligible=False,time_seconds=2)
        self.assertFalse(np.any(alarm_samples(10,[event])))
    def test_sound_is_only_at_the_inferred_event_and_does_not_extend_video(self):
        event=dict(kind='possible_bag_placement',audible_eligible=True,time_seconds=8.875)
        samples=alarm_samples(10,[event]);self.assertEqual(len(samples),480000)
        self.assertFalse(np.any(samples[:426000]));self.assertGreater(np.max(np.abs(samples[426001:435000])),.1)
    def test_invalid_event_time_is_rejected(self):
        with self.assertRaises(ValueError):alarm_samples(10,[dict(kind='possible_bag_placement',audible_eligible=True,time_seconds=11)])


if __name__=='__main__':unittest.main()
