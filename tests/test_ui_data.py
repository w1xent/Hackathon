"""Regression checks for corpus isolation, search, and PDF coordinates."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from app.data_access import Corpus, make_export
from app.pdf_view import display_bounds
from core.contracts import Article, ArticleResult, Decision, Document, Issue, Page, Record, Review, Source
from core.store import Store
from core.submission import HEADERS


class CorpusAccessTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.db = root / "test.sqlite"
        self.corpus = Corpus(self.db, root / "solar")
        self.other = Corpus(self.db, root / "other")
        self.corpus.pdf_dir.mkdir()
        self.other.pdf_dir.mkdir()

    def insert(self, store, corpus, name, heading, *, domain="solar"):
        path = corpus.pdf_dir / f"{name}.pdf"
        path.write_bytes(b"%PDF-1.4 fixture for the SQLite and export contracts")
        document = Document(Article(domain, path), (Page(1, 500, 600),), ())
        records = (Record("results", "R1", {"metric_name": "PCE", "extraction_status": "extracted",
                                           "raw_value": 0, "raw_unit": "%"},
                          (Source(1, "0%", bboxes=((20, 30, 42, 48),)),)),)
        review = Review(records, (Issue("I1", "demo", "Missing conditions", record_ids=("R1",),
                                        status="not_evaluable"),))
        store.replace_article(ArticleResult(document, Decision(True, bibliography={"title": heading}), review),
                              "v1", "test")
        return path

    def test_search_matches_title_id_and_metric_before_pagination(self):
        with Store(self.db) as store:
            self.insert(store, self.corpus, "D001", "Unrelated")
            self.insert(store, self.corpus, "D002", "Солнечные Элементы")
            self.insert(store, self.corpus, "D003", "Солнечные образцы")
            self.insert(store, self.other, "D002", "Солнечные элементы")
            rows = store.list_results("solar", self.corpus.pdf_dir, query=" солнечные ", limit=1)
            self.assertEqual([r["publication_id"] for r in rows], ["D002"])
            rows = store.list_results("solar", self.corpus.pdf_dir, query="СОЛНЕЧНЫЕ", limit=1, offset=1)
            self.assertEqual([r["publication_id"] for r in rows], ["D003"])
            for query in ("d002", "pce"):
                found = store.list_results("solar", self.corpus.pdf_dir, query=query, publication_id="D002")
                self.assertEqual([r["publication_id"] for r in found], ["D002"])
            self.assertEqual(store.list_results("solar", self.corpus.pdf_dir, query="%"), [])
            self.assertEqual(store.count_issues("solar", self.other.pdf_dir), 1)
            self.assertEqual(store.result_filter_options("solar", self.corpus.pdf_dir)["metric_name"], ["PCE"])

    def test_pdf_file_and_export_are_scoped_to_the_corpus(self):
        with Store(self.db) as store:
            path = self.insert(store, self.corpus, "D001", "First")
            wrong = self.insert(store, self.other, "D001", "Second")
            selected = Corpus.connect(str(self.db), str(self.corpus.pdf_dir))
            card = store.get_card("solar", "D001", "R1", pdf_dir=selected.pdf_dir)
            self.assertEqual(card["fields"]["raw_value"], 0)
            self.assertEqual(selected.pdf_for(card["pdf_path"], card["pdf_sha256"]), path.resolve())
            with self.assertRaisesRegex(ValueError, "вне подключённой"):
                selected.pdf_for(str(wrong))
            archive, counts = make_export(store, "solar", selected, ["D001"])
            with ZipFile(BytesIO(archive)) as zipped:
                self.assertEqual(set(zipped.namelist()), {f"{name}.csv" for name in HEADERS["solar"]})
                self.assertIn("First", zipped.read("publications.csv").decode())
            self.assertEqual(counts["issues"], 0)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "PDF изменился"):
                selected.pdf_for(card["pdf_path"], card["pdf_sha256"])
            with self.assertRaisesRegex(ValueError, "PDF changed"):
                make_export(store, "solar", selected, ["D001"])

    def test_rag_entity_ids_are_only_offered_in_publication_scope(self):
        with Store(self.db) as store:
            self.insert(store, self.corpus, "D001", "RAG", domain="rag")
            self.assertNotIn("dataset_id", store.result_filter_options("rag", self.corpus.pdf_dir))
            options = store.result_filter_options("rag", self.corpus.pdf_dir, publication_id="D001")
            self.assertEqual(set(options), {"metric_name", "metric_k", "dataset_id", "config_id"})

    def test_pdf_source_uses_resolved_directory_of_a_demo_corpus(self):
        with Store(self.db) as store:
            path = self.insert(store, self.corpus, "D001", "Example")
            aliased = Corpus(self.db, self.other.pdf_dir / ".." / "solar")
            card = store.get_card("solar", "D001", "R1", pdf_dir=aliased.pdf_dir)
            self.assertEqual(aliased.pdf_for(card["pdf_path"], card["pdf_sha256"]), path.resolve())


class PdfDisplayTest(unittest.TestCase):
    def test_display_bounds_follow_size_and_clip_to_page(self):
        self.assertEqual(display_bounds([25, 40, 75, 80], 200, 100, 800, 400), (100, 160, 300, 320))
        self.assertEqual(display_bounds([-10, 75, 110, 220], 100, 200, 500, 1000), (0, 375, 500, 1000))
        self.assertIsNone(display_bounds([110, 30, 150, 50], 100, 100, 500, 500))
        self.assertIsNone(display_bounds([0, 0, float("inf"), 10], 100, 100, 500, 500))
