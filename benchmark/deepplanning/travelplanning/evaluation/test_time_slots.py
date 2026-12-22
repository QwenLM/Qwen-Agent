import unittest

from .constraints_commonsense import check_meal_duration_reasonable, check_time_no_overlap
from .utils import slot_to_minutes


class TestTimeSlots(unittest.TestCase):
    def test_meal_ending_at_midnight(self):
        for end in ("24:00", "00:00"):
            with self.subTest(end=end):
                meal = {"type": "meal", "details": {"name": "Cafe"}, "time_slot": f"23:30-{end}"}
                valid, reason = check_meal_duration_reasonable([{"activities": [meal]}])
                self.assertTrue(valid, reason)

    def test_overlap_in_last_minute(self):
        activities = [{"time_slot": "20:00-24:00"}, {"time_slot": "23:59-00:30"}]
        valid, _ = check_time_no_overlap([{"activities": activities}])
        self.assertFalse(valid)

    def test_minute_boundaries(self):
        self.assertEqual(slot_to_minutes("00:00 - 24:00"), (0, 1440))
        self.assertEqual(slot_to_minutes("24:00-00:30"), (1440, 1470))
        self.assertEqual(slot_to_minutes("23:30-23:59"), (1410, 1439))
        self.assertEqual(slot_to_minutes("23:30-00:30"), (1410, 1470))
        self.assertEqual(slot_to_minutes("23:30-24:01"), (None, None))
