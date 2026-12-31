import csv
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

from .constraints_commonsense import eval_commonsense

FIELDS = ["restaurant_name", "price_per_person", "opening_time", "closing_time"]
LUNCH_ROW = ("Cafe", "104", "10:00", "14:00")
DINNER_ROW = ("Cafe", "81", "17:00", "22:00")
LUNCH = "12:00-13:00"
DINNER = "18:00-19:00"


class DuplicateRestaurantsTest(unittest.TestCase):

    def evaluate(self, rows, cost, slot=LUNCH, name="Cafe", fields=FIELDS):
        """Evaluate one meal for every row order, check that the order is irrelevant and return the results."""
        meal = {"type": "meal", "time_slot": slot, "details": {"name": name, "cost": cost}}
        plan = {"daily_plans": [{"current_city": "Dalian", "activities": [meal]}]}
        results = []
        for ordered_rows in permutations(rows):
            with tempfile.TemporaryDirectory() as tmp_dir:
                csv_path = Path(tmp_dir) / "restaurants" / "restaurants.csv"
                csv_path.parent.mkdir()
                with open(csv_path, "w", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerows([fields, *ordered_rows])
                res = eval_commonsense(plan, {"days": 1}, database_dir=Path(tmp_dir))
            results.append((res["validated_meals"], res["dining_within_service_hours"]))
        for result in results:
            self.assertEqual(result, results[0], "result depends on the CSV row order")
        return results[0]

    def assert_passed(self, rows, cost, slot=LUNCH, **kwargs):
        self.assertEqual(self.evaluate(rows, cost, slot, **kwargs), ((True, None), (True, None)))

    def test_single_record(self):
        self.assert_passed([LUNCH_ROW], 104)

        price, hours = self.evaluate([LUNCH_ROW], 81, DINNER)
        self.assertEqual(price, (False, "Restaurant price per person mismatch: ['Cafe: plan has 81 ≠ database 104']"))
        self.assertEqual(
            hours, (False, "Meal time not within business hours: ['Cafe(18:00-19:00 not within 10:00-14:00)']"))

    def test_prices_are_rounded(self):
        rows = [("Cafe", "103.6", "10:00", "14:00"), DINNER_ROW]
        self.assert_passed(rows, 104)
        self.assert_passed(rows, 103.8)
        self.assertFalse(self.evaluate(rows, 103)[0][0])

    def test_different_prices(self):
        rows = [("Cafe", "104"), ("Cafe", "81"), ("Cafe", "81")]
        for cost in (104, 81):
            self.assert_passed(rows, cost, fields=FIELDS[:2])

    def test_different_business_hours(self):
        rows = [("Cafe", "104", "10:00", "14:00"), ("Cafe", "104", "17:00", "22:00")]
        self.assert_passed(rows, 104, LUNCH)
        self.assert_passed(rows, 104, DINNER)

        price, hours = self.evaluate(rows, 104, "15:00-16:00")
        self.assertTrue(price[0])
        self.assertIn("not within 10:00-14:00 or 17:00-22:00", hours[1])

    def test_wrong_price(self):
        # 95 lies between the two prices but belongs to neither record
        price, hours = self.evaluate([LUNCH_ROW, DINNER_ROW], 95)
        self.assertFalse(price[0])
        self.assertIn("plan has 95 ≠ database 81 or 104", price[1])
        # The wrong price is reported once, not again as a business hours failure
        self.assertTrue(hours[0])

    def test_price_and_hours_from_different_records(self):
        rows = [LUNCH_ROW, DINNER_ROW]
        self.assert_passed(rows, 104, LUNCH)
        self.assert_passed(rows, 81, DINNER)
        for cost, slot in ((104, DINNER), (81, LUNCH)):
            price, hours = self.evaluate(rows, cost, slot)
            self.assertTrue(price[0])
            self.assertFalse(hours[0])

    def test_missing_price(self):
        no_price = ("Cafe", "", "10:00", "14:00")
        # Without any usable price the check is skipped, as for a single record
        self.assert_passed([no_price], 50)
        self.assert_passed([no_price, no_price], 50)
        # A record without price must not make an arbitrary price valid
        self.assert_passed([no_price, LUNCH_ROW], 104)
        self.assertFalse(self.evaluate([no_price, LUNCH_ROW], 50)[0][0])

    def test_missing_business_hours(self):
        no_hours = ("Cafe", "104", "", "")
        self.assert_passed([no_hours], 104, DINNER)
        # A record without hours must not disable the check for a record with the same price
        self.assert_passed([no_hours, LUNCH_ROW], 104, LUNCH)
        self.assertFalse(self.evaluate([no_hours, LUNCH_ROW], 104, DINNER)[1][0])

    def test_missing_plan_cost(self):
        price, hours = self.evaluate([LUNCH_ROW, DINNER_ROW], None)
        self.assertIn("plan missing valid cost", price[1])
        self.assertTrue(hours[0])

    def test_branches_are_not_merged(self):
        rows = [("Cafe (North Branch)", "104", "10:00", "14:00"), ("Cafe (South Branch)", "81", "17:00", "22:00")]
        self.assert_passed(rows, 104, name="Cafe (North Branch)")
        price, hours = self.evaluate(rows, 81, DINNER, name="Cafe (North Branch)")
        self.assertFalse(price[0])
        self.assertFalse(hours[0])


if __name__ == "__main__":
    unittest.main()
