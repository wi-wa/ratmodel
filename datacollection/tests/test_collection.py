import io, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build import assess, branches, merge_comments, uid, key_of, rec, article_url
from mail import entry, threads, clean, mail_body


class Tests(unittest.TestCase):
    def test_native(self):
        a = key_of("alignment_forum", rec("x", "a", "b"))
        self.assertEqual(a, key_of("lesswrong", rec("x", "c", "d")))
        self.assertEqual(a, key_of("scott_lesswrong", rec("one", "a", "b", lesswrong_post_id="x")))
        self.assertNotEqual(
            a,
            key_of("ea_archive", rec("x", "c", "d", url="https://forum.effectivealtruism.org/posts/x")),
        )
        self.assertNotEqual(uid("A", "1"), uid("B", "1"))

    def test_format(self):
        self.assertEqual(article_url("http://www.a.org/p/b/?utm_medium=test#comments"), "a.org/p/b")
        self.assertNotEqual(article_url("https://a.org/?p=2"), article_url("https://a.org/?p=3"))
        self.assertEqual(
            key_of("anthropic", rec("x", "a", "b", url="https://arxiv.org/pdf/2401.12345v3.pdf")),
            "arxiv:2401.12345",
        )
        self.assertFalse(key_of("hpmor", rec("x", "c", "b", url="https://a.org/the-book.epub")))

    def test_replies(self):
        c = [dict(id=str(i), parent_id=str(i - 1) if i else None, body="word " * 55) for i in range(5)]
        c.append(dict(id="x", parent_id="4", body="extra " * 75))
        result = list(branches(c, {"0", "1", "2"}))
        self.assertEqual(result, [("branch", ["0", "1", "2", "3", "4", "x"], ["3", "4", "x"])])
        self.assertEqual(list(branches(c, {"0", "1", "2", "3", "4"})), [])
        c[2]["karma"] = -1
        self.assertFalse(list(branches(c, {"0", "1"})))

    def test_mirror(self):
        item = dict(body="long reply " * 30, id="1", parent_id=None)
        cs, seen = merge_comments(
            [
                (("a", "1"), rec("1", "", "", [item])),
                (
                    ("b", "1"),
                    rec("1", "", "", [{**item, "id": "2"}, dict(id="3", parent_id="2", body="reply")]),
                ),
            ],
            "cid",
            io.BytesIO(),
            {"2"},
        )
        self.assertEqual(len(cs), 2)
        self.assertEqual(cs[-1]["parent_id"], "1")
        self.assertEqual(seen, {"1"})

    def test_promoted_shortform(self):
        reply = dict(body="this is a substantive comment " * 15, id="a", parent_id="post")
        child = dict(body="second reply " * 18, id="b", parent_id="a")
        for source in ("lw_shortform", "ea_shortform"):
            entries = [((source, "post"), rec("post", "title", "body", [reply, child]))]
            comments, _ = merge_comments(entries, "cid", io.BytesIO(), set())
            self.assertIsNone(comments[0].get("parent_id"))
            self.assertEqual(list(branches(comments, set())), [("branch", ["a", "b"], ["a", "b"])])

    def test_missing(self):
        cs, _ = merge_comments(
            [
                (
                    ("a", "1"),
                    rec(
                        "1",
                        "",
                        "",
                        [
                            dict(id="a", parent_id="b", body="one"),
                            dict(id="b", parent_id="a", body="two"),
                        ],
                    ),
                )
            ],
            "cid",
            io.BytesIO(),
            set(),
        )
        self.assertTrue(any(c.get("missing_parent") for c in cs))
        self.assertFalse(list(branches(cs, set())))

    def test_filters(self):
        a = rec("x", "AI safety", "An essay " * 100)
        self.assertEqual(assess("ea_archive", a)["quality"], "candidate")
        self.assertIn("provider_declined", assess("lesswrong", a, True)["excluded"])
        self.assertIn("announcement", assess("lesswrong", dict(a, title="Seattle Meetup"))["excluded"])
        self.assertIn(
            "abstract_only",
            assess("openreview", dict(a, metadata={"source_type": "abstract"}))["excluded"],
        )

    def test_invalid_pdf_characters(self):
        from extract import valid_text

        self.assertEqual(valid_text("abc\ud800z"), "abc�z")
        self.assertEqual(valid_text("a\ud83d\ude00b"), "a😀b")

    def test_archive_control_character(self):
        _, body = mail_body(
            '<div class="msgBody"><pre>one\x0c<blockquote>old quote</blockquote> two&#12;.</pre></div>'
        )
        self.assertEqual(body, "one two.")

    def test_mail(self):
        b = clean("> old quote\nThe reply is retained. example@example.org\n-- \nSignature")
        self.assertNotIn("@", b)
        self.assertNotIn("old quote", b)
        self.assertNotIn("Signature", b)

        def e(i, p):
            return entry(i, p, "Re: common title", "The reply should be retained here.", "", "", "")

        roots = list(threads("fixture", [e("a", ""), e("b", "a"), e("c", "")]))
        self.assertEqual([len(r["comments"]) for r in roots], [1, 0])


if __name__ == "__main__":
    unittest.main()
