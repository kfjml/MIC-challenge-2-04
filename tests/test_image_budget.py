import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing
from unittest.mock import patch

from pipeline import image_budget as budget


class ImageBudgetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "worker.sqlite3"
        env = patch.dict(os.environ, EDMORE_IMAGE_LEDGER=str(self.path))
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(budget._close_worker_ledger)

    def test_commits_before_capture_and_enforces_limit(self):
        self.assertEqual(budget.account(1), 1)
        with closing(sqlite3.connect(self.path)) as reader:
            self.assertEqual(reader.execute("SELECT used FROM budget").fetchone(), (1,))
            with self.assertRaises(RuntimeError):
                budget.account(budget.LIMIT)
            self.assertEqual(budget.account(budget.LIMIT - 1), budget.LIMIT)
            self.assertEqual(reader.execute("SELECT used FROM budget").fetchone(), (budget.LIMIT,))
        budget._close_worker_ledger()
        self.assertEqual(budget.account(), budget.LIMIT)

    def test_worker_reuses_only_its_own_ledger(self):
        budget.account(2)
        first = budget._worker.db
        self.assertEqual(first.execute("PRAGMA synchronous").fetchone(), (2,))
        self.assertEqual(budget.account(3), 5)
        self.assertIs(budget._worker.db, first)
        other = self.path.with_name("other.sqlite3")
        self.assertEqual(budget.account(7, path=other), 7)
        self.assertEqual(budget.account(), 5)
        os.environ["EDMORE_IMAGE_LEDGER"] = str(other)
        self.assertEqual(budget.account(), 7)
        with self.assertRaises(sqlite3.ProgrammingError):
            first.execute("SELECT 1")
