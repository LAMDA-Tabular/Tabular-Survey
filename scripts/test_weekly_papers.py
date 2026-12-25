import datetime as dt
import json
import unittest
from unittest.mock import patch
import weekly_papers as w

NOW = dt.datetime(2026, 12, 22, tzinfo=w.UTC)
LADDER = dict(title="The Supervision Ladder for Tabular Foundation Models", id="2612.28081",
              date=NOW - dt.timedelta(days=5), doi="", abstract="Training targets for tabular foundation models.")
GAUGE = dict(LADDER, id="2612.25964", title="Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners")
GENERAL = """## General Methods

| Date | Name | Paper or report | Publication | Code or weights |
| ---: | :--- | :--- | :--- | :--- |
| 2026 | Old | [Sample](https://example.org) | ICML | |
"""
SPECIAL = """## Specialized Methods

| Date | Name | Paper | Publication | Code |
| -- | ------------ | ---------------------------------------------------------- | ----------------- | ---------------------------------------------------------- |
| 2026 | Example | [Sample](https://example.org) | ICML | |
"""
FEED = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:s="http://a9.com/-/spec/opensearch/1.1/">
<s:totalResults>1</s:totalResults><entry><id>http://arxiv.org/abs/2612.28081v2</id>
<published>2026-12-17T07:23:19Z</published><title>The Supervision Ladder for Tabular Foundation Models</title>
<summary>Training targets for tabular foundation models.</summary></entry></feed>"""


class TestWeekly(unittest.TestCase):
    def test_new_and_existing(self):
        readme = GENERAL + f'\n| 2026 | Tabular-Gauge | [{GAUGE["title"]}](https://example.org) | CoRR | |\n'
        new = list(w.unseen([GAUGE, LADDER, LADDER], readme))
        self.assertEqual(new, [LADDER])
        chosen = w.select(new, None)
        self.assertEqual(chosen, [(LADDER, "general")])
        after = w.render(readme, chosen)
        self.assertEqual(after.replace(w.row(LADDER, "general") + "\n", ""), readme)
        self.assertFalse(list(w.unseen([GAUGE, LADDER], after)))

    def test_doi_and_id(self):
        self.assertFalse(list(w.unseen([LADDER], "https://arxiv.org/pdf/2612.28081v3.pdf")))
        self.assertFalse(list(w.unseen([dict(LADDER, doi="10.1234/TEST")], "https://doi.org/10.1234/test")))

    def test_lists(self):
        for key, name in w.LISTS.items():
            before = f"## Extensions\n\n> **{name}**\n\n- [Old](link)\n"
            self.assertIn(w.row(LADDER, key) + "\n- [Old]", w.render(before, [(LADDER,key)]))

    def test_tables(self):
        for key, title in w.TABLES.items():
            doc = SPECIAL.replace("## Specialized Methods", ("### " if key=="benchmark" else "## ") + title)
            doc = doc.replace("\n", "\r\n")
            after = w.render(doc, [(LADDER,key)])
            self.assertIn("CoRR | |\r\n| 2026 | Example", after)
            self.assertEqual(after.count("\n"), doc.count("\n")+1)

    def test_year_order(self):
        older = dict(LADDER,date=NOW.replace(year=2025))
        self.assertTrue(w.render(GENERAL, [(older, "general")]).startswith(GENERAL))

    def test_malformed_layout(self):
        for bad in (GENERAL+GENERAL, GENERAL.replace("Publication", "Venue"), SPECIAL):
            with self.assertRaises(ValueError):
                w.render(bad, [(LADDER,"general")])

    def test_injection(self):
        row = w.row(dict(LADDER,title="Fake: x](url) | @all\n <img>"), "general")
        self.assertEqual(row.count("|"), 6)
        for s in ["@all", "\n", "](url)", "<img>"]:
            self.assertNotIn(s,row)

    def test_title_scope(self):
        def category(title):
            return w.by_title(dict(LADDER, title=title))
        self.assertEqual(category("Tabular Foundation Models via Prototype Generation"), "general")
        self.assertEqual(category("Tabular Data Generation with TabPFN"), "generation")
        self.assertIsNone(category("Tabular Foundation Models: A Case Study in Finance"))

    def test_empty_and_rl(self):
        self.assertEqual(w.render(GENERAL, []), GENERAL)
        self.assertIsNone(w.by_title(dict(LADDER,title="Tabular Reinforcement Learning with Deep Tabular Models")))

    @patch.object(w, "request", return_value=FEED.encode())
    def test_feed(self, request):
        self.assertEqual(w.fetch(NOW)[0]["id"], LADDER["id"])
        self.assertFalse(w.fetch(NOW + dt.timedelta(days=20)))
        with self.assertRaises(ValueError):
            w.parse_feed(FEED.replace("2612.28081v2","error"))

    @patch.object(w, "request")
    def test_model(self, request):
        for result in ({"2612.28081":"general"}, {"2612.28081":"skip"}, {"untrusted":"general"}, {"2612.28081":"other"}):
            request.return_value = json.dumps({"choices":[{"message":{"content":json.dumps(result)},"finish_reason":"stop"}]})
            if "2612.28081" not in result or "other" in result.values():
                with self.assertRaises(ValueError):
                    w.select([LADDER], "test")
            else:
                self.assertEqual(len(w.select([LADDER], "test")), int("general" in result.values()))

    @patch.object(w, "request")
    def test_batch_schema(self, request):
        assigned = {LADDER["id"]: "general", GAUGE["id"]: "skip"}
        request.return_value = json.dumps({"choices": [
            {"message": {"content": json.dumps(assigned)}, "finish_reason": "stop"}
        ]})
        self.assertEqual(w.select([LADDER, GAUGE], "test"), [(LADDER, "general")])
        fmt = json.loads(request.call_args.args[1])["response_format"]
        self.assertEqual(fmt["type"], "json_schema")
        self.assertTrue(fmt["json_schema"]["strict"])
        schema = fmt["json_schema"]["schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), set(assigned))
        self.assertEqual(set(schema["properties"]), set(assigned))
        for prop in schema["properties"].values():
            self.assertEqual(set(prop["enum"]), set(w.SECTIONS) | {"skip"})

    @patch.object(w, "request")
    def test_incomplete_batch_stops_publication(self, request):
        request.return_value = json.dumps({"choices": [
            {"message": {"content": json.dumps({LADDER["id"]: "general"})}, "finish_reason": "stop"}
        ]})
        with self.assertRaisesRegex(ValueError, "IDs"):
            w.select([LADDER, GAUGE], "test")
        request.return_value = json.dumps({"choices": [
            {"message": {"content": None}, "finish_reason": "length"}
        ]})
        with self.assertRaisesRegex(ValueError, "complete"):
            w.select([LADDER], "test")
