"""Regression tests for the optional article set. All fixtures live in memory."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import orjson as j

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from hf_read import Dataset, REVIEWED
from continuation_data import evidence, over55, shingles
import export_continuation as ex


class ReleaseTests(unittest.TestCase):
    def test_loader(self):
        ds = Dataset.__new__(Dataset)
        base = "data/articles/original-00000.jsonl"
        optional = f"data/articles_unaudited/{REVIEWED}-00000.jsonl"
        ds.files = [base, optional]
        self.assertEqual(ds.paths("articles"), [base])
        self.assertEqual(ds.paths("articles", True), [base, optional])
        self.assertEqual(ds.paths("articles_unaudited"), [optional])
        ds.shards = lambda *_: [(base, j.dumps({"run": REVIEWED}) + b'\n{"run":"original"}\n')]
        self.assertEqual(list(ds.rows("articles")), [dict(run="original")])
        self.assertEqual(len(list(ds.rows("articles", True))), 2)

    def test_contact_scope(self):
        row = dict(text="Example article.", assignment={"question": "Public evidence"},
                   sources=[dict(source_id="a", source_url="https://example.org/one"),
                            dict(source_id="b", source_url="https://example.org/list@example.org/msg1.html")])
        with patch.multiple(ex, RAW=SimpleNamespace(held=set()), EXCLUDED=set(), VALIDATION=set(),
                            raw_overlap=lambda _: False):
            self.assertEqual(ex.flags(row), set())
            for value in ("list@example.org", "+44 20 7946 0000", "(202) 555-0100"):
                with self.subTest(value=value):
                    self.assertEqual(ex.flags(dict(row, text=value)), {"contact"})
                    self.assertEqual(ex.flags(dict(row, assignment={"question": value})), {"contact"})
                    source = dict(source_id="a", source_url="https://example.org/" + value)
                    self.assertEqual(ex.flags(dict(row, sources=[source])), set())

    def test_url_secret_and_overlap_checks_still_apply(self):
        url = "https://example.org/one/two/three/four/five/six/seven/eight/nine/ten?signature=1234567890"
        row = dict(text="Example", assignment={"question": "Public evidence"},
                   sources=[dict(source_id="a", source_url=url)])
        with patch.multiple(ex, RAW=SimpleNamespace(held=set()), EXCLUDED=set(),
                            VALIDATION=set(ex.grams(url)), raw_overlap=lambda _: False):
            self.assertEqual(ex.flags(row), {"secret", "held_output_overlap"})

    def test_second_parent_screen(self):
        row = dict(text="Example", assignment={"question": "Public evidence"},
                   sources=[dict(source_id=k, source_url=None) for k in ("a", "b")])
        with patch.multiple(ex, RAW=SimpleNamespace(held={"b"}), EXCLUDED={"b"},
                            VALIDATION=set(), raw_overlap=lambda k: k == "b"):
            self.assertEqual(ex.flags(row), {"held_metadata", "held_prior", "held_raw_overlap"})

    def test_comment_order_and_span(self):
        doc = dict(source="s", id="i", record_id="r", url=None, url_kind="none", title="t",
                   body="a test.", comments=[dict(id=k, body=k) for k in ("a", "b")])
        src = dict(source="s", source_id="i", record_id="r", source_url=None, url_kind="none",
                   body_span=[2, 6], comment_ids=["b", "a"], new_ids=["a"])
        self.assertEqual(evidence(src, doc), dict(title="t", body="test",
            comments=[dict(fresh=False, body="b"), dict(fresh=True, body="a")]))
        src["comment_ids"].pop()
        with self.assertRaises(ValueError):
            evidence(src, doc)

    def test_threshold(self):
        self.assertEqual(len(shingles("A a A a a a")), 1)
        self.assertFalse(over55(set(range(20)), set(range(11))))
        self.assertTrue(over55(set(range(20)), set(range(12))))


if __name__ == "__main__":
    unittest.main()
