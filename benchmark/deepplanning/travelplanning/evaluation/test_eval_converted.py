import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .eval_converted import evaluate_plans


class EvaluationPathsTest(unittest.TestCase):
    def test_explicit_cli_directories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plans = root / 'inputs'
            output = root / 'scores'
            plans.mkdir()
            (plans / 'id_7_converted.json').write_text('{}')
            samples = root / 'test.json'
            samples.write_text('[{"id": 7}]')

            # An empty itinerary can be scored without external data.
            database = root / 'database'
            (database / 'id_7').mkdir(parents=True)
            subprocess.run([
                sys.executable, '-X', 'utf8', '-m', 'evaluation.eval_converted',
                '--plans-dir', str(plans), '--output-dir', str(output),
                '--test-data', str(samples), '--database-dir', str(database),
            ], cwd=Path(__file__).resolve().parents[1], check=True)
            summary = json.loads((output / 'evaluation_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['plan_files_found'], 1)
            self.assertEqual(summary['evaluation_success_count'], 1)
            self.assertTrue((output / 'id_7_score.json').is_file())

    def test_empty_or_unmatched_plans_keep_the_metrics_used_by_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plans = root / 'converted_plans'
            plans.mkdir()
            samples = root / 'test.json'
            for data in ('[{"id": 1}]', '[{"id": 2}]', '[]'):
                with self.subTest(data=data):
                    samples.write_text(data)
                    result = evaluate_plans(root, samples, root)
                    self.assertEqual(result['total'], 0)
                    self.assertEqual(result['average_score'], 0.0)
                    self.assertEqual(result['pass_rate'], 0.0)
                    self.assertEqual(result['metrics']['delivery_rate'], 0.0)
                    summary = root / 'evaluation' / 'evaluation_summary.json'
                    self.assertEqual(json.loads(summary.read_text(encoding='utf-8'))['metrics'], result['metrics'])
                    (plans / 'id_7_converted.json').write_text('{}')
