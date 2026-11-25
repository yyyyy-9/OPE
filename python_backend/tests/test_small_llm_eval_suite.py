"""Regression tests for the 12-task Small-LLM Pure-Simulation Pass@1 Benchmark Suite."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ope_optics.agent_eval import (
    build_eval_tasks,
    format_eval_markdown,
    grade_eval_suite,
    run_oracle_self_test,
    stage_eval_suite,
)


class SmallLLMEvalSuiteTests(unittest.TestCase):
    def test_unsolved_staged_tasks_score_zero(self):
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            manifest = stage_eval_suite(wd)
            self.assertEqual(manifest['task_count'], 12)
            self.assertEqual(len(build_eval_tasks()), 12)
            empty_rep = grade_eval_suite(wd, model_name='unsolved-baseline')
            self.assertEqual(empty_rep['passed'], 0)
            self.assertEqual(empty_rep['total'], 12)
            self.assertEqual(empty_rep['pass_at_1'], 0.0)

    def test_reference_cli_oracle_passes_all_12_tasks(self):
        rep = run_oracle_self_test()
        self.assertEqual(rep['total'], 12)
        self.assertEqual(rep['passed'], 12, msg=rep)
        self.assertEqual(rep['pass_at_1'], 1.0)
        md = format_eval_markdown(rep)
        self.assertIn('12 / 12 (100.0%)', md)


if __name__ == '__main__':
    unittest.main()
