import unittest

from .constraints_hard import eval_hard


class BudgetConstraintTest(unittest.TestCase):
    def check_budget(self, limit):
        activities = [
            {"type": "meal", "details": {"cost": 10.01}},
            {"type": "attraction", "details": {"cost": 16.19}},
        ]
        plan = {"daily_plans": [{"activities": activities}]}
        meta = {"hard_constraints": {"budget_constraint": {"max_budget": limit}}}
        return eval_hard(plan, meta)["budget_constraint"]

    def test_cost_exactly_at_limit(self):
        self.assertEqual(self.check_budget(26.20), (True, None))

    def test_one_cent_over_limit(self):
        passed, message = self.check_budget(26.19)
        self.assertFalse(passed)
        self.assertIn("26.20 > 26.19", message)
