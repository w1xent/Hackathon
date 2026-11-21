"""Run the real CLI and SQLite behind uploads with offline extraction stages."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import pymupdf

from app.ingest import UploadEngine, UploadOutcome, UploadQueue, configured_engine, recorded_outcome, upload_id
from core.contracts import Decision, Document, Page, Record, Review, Source
from core.pipeline import Extraction, Stages
from core.store import Store


def pdf_bytes(suffix=b"included"):
    with pymupdf.open() as document:
        document.new_page().insert_text((45, 60), "Synthetic publication")
        return document.tobytes() + b"\n% " + suffix


def fixture_stages(domain, directory):
    def parse(article):
        if article.path.read_bytes().endswith(b"parse failed"):
            raise ValueError("Unreadable test publication")
        return Document(article, (Page(1, 100, 200),), ())

    def screen(document):
        data = document.article.path.read_bytes()
        if data.endswith(b"manual"):
            return Decision(None, "Needs a manual decision")
        if data.endswith(b"excluded"):
            return Decision(False, "Out of scope")
        return Decision(True, bibliography={"title": f"Test publication {domain}"})

    def extract(document, decision):
        filename = document.article.path
        marker = filename.with_suffix(".retried")
        if filename.read_bytes().endswith(b"part fails once") and not marker.exists():
            marker.touch()
            return Extraction(Review(()), {
                "incomplete": True, "passes": {"results": "partial"},
                "parts": [{"stage": "results", "part": 2, "error": "billing_required"}],
                "processing_diagnostics": [], "source_review": [],
            })
        if filename.read_bytes().endswith(b"disputed source"):
            return (Record("results", "R01", {"metric_name": "Recall", "extraction_status": "extracted"},
                           (Source(1, status="needs_review", reasons=("ambiguous_location",)),)),)
        return (Record("results", "R01", {"metric_name": "PCE" if domain == "solar" else "Recall",
                                         "extraction_status": "extracted"},
                       (Source(1, "Synthetic publication", method="native", checker_ok=True, status="verified"),)),)

    return Stages("offline-upload-test", parse, screen, extract,
                  lambda _doc, records: Review(records),
                  lambda _doc, records: records, lambda _doc, _records: ())


class UploadQueueTest(unittest.TestCase):
    def test_failed_part_is_reopenable_and_retried_from_saved_pdf(self):
        saved = self.queue.save("solar", "retry.pdf", pdf_bytes(b"part fails once"))
        failed = self.queue.submit_saved("solar", saved.publication_id).future.result(timeout=15)
        self.assertEqual((failed.status, failed.stage, failed.step, failed.part, failed.error_code),
                         ("incomplete", "extract", "results", 2, "billing_required"))
        corpus = self.queue.corpus("solar")
        self.assertEqual(recorded_outcome(corpus, "solar", saved.publication_id), failed)
        self.assertTrue(corpus.pdf_for(str(corpus.pdf_dir / f"{saved.publication_id}.pdf")).is_file())
        resumed = self.queue.submit_saved("solar", saved.publication_id).future.result(timeout=15)
        self.assertEqual(resumed.status, "ok")

    def test_completed_upload_preserves_source_review_separately(self):
        job = self.queue.submit("rag", "review.pdf", pdf_bytes(b"disputed source"))
        outcome = job.future.result(timeout=15)
        self.assertEqual((outcome.status, outcome.source_review), ("ok", 1))

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.queue = UploadQueue(Path(folder.name), options=("--adapter", "tests.test_ui_ingest:fixture_stages"))
        self.addCleanup(self.queue._pool.shutdown)

    def test_same_filename_isolated_and_processed_content_is_reused(self):
        data = pdf_bytes()
        a = self.queue.submit("solar", "article.pdf", data)
        self.assertEqual(a.future.result(timeout=15), UploadOutcome("ok", "complete", True))
        for domain, blob in (("solar", pdf_bytes(b"excluded")), ("rag", data)):
            job = self.queue.submit(domain, "article.pdf", blob)
            expected = domain == "rag"
            self.assertEqual(job.future.result(timeout=15), UploadOutcome("ok", "complete", expected))
        corpus = self.queue.corpus("solar")
        self.assertEqual((corpus.pdf_dir / f"{a.publication_id}.pdf").read_bytes(), data)
        with Store(corpus.db) as store:
            self.assertEqual(len(store.list_publications("solar", corpus.pdf_dir)), 2)
            self.assertEqual(store.list_results("solar", corpus.pdf_dir, publication_id=a.publication_id)[0]["record_id"],
                             "R01")
        with patch("app.ingest.run_cli") as runner:
            again = self.queue.submit("solar", "different-name.pdf", data)
            self.assertEqual(again.future.result(timeout=15), UploadOutcome("ok", "complete", True))
            runner.assert_not_called()

    def test_failure_and_review_outcomes_are_preserved(self):
        corpus = self.queue.corpus("solar")
        for suffix, outcome in ((b"parse failed", UploadOutcome("failed", "parse")),
                                (b"manual", UploadOutcome("needs_review", "screen"))):
            data = pdf_bytes(suffix)
            job = self.queue.submit("solar", "same-name.pdf", data)
            result = job.future.result(timeout=15)
            self.assertEqual((result.status, result.stage), (outcome.status, outcome.stage))
            self.assertTrue(result.message)
            self.assertEqual(recorded_outcome(corpus, "solar", upload_id(data)), result)
        with Store(corpus.db) as store:
            self.assertEqual(store.list_publications("solar", corpus.pdf_dir), [])

    def test_repeated_click_cannot_start_a_second_job_in_the_same_domain(self):
        started, release = Event(), Event()
        data = pdf_bytes()
        other = pdf_bytes(b"other")

        def process(*args):
            started.set()
            release.wait(timeout=5)
            return UploadOutcome("ok", "complete", True)

        with patch.object(self.queue, "_process", side_effect=process) as worker:
            first = self.queue.submit("solar", "a.pdf", data)
            try:
                self.assertTrue(started.wait(timeout=5))
                self.assertIs(self.queue.submit("solar", "a.pdf", data), first)
                with self.assertRaisesRegex(ValueError, "Дождись завершения"):
                    self.queue.submit("solar", "b.pdf", other)
                self.assertIs(self.queue.latest("solar"), first)
            finally:
                release.set()
            self.assertEqual(first.future.result(timeout=5).status, "ok")
            worker.assert_called_once()

    def test_save_without_engine_then_process_saved_pdf_from_another_session(self):
        viewer = UploadQueue(self.queue.root, engine=None)
        self.addCleanup(viewer._pool.shutdown)
        data = pdf_bytes()
        with patch("app.ingest.run_cli") as runner:
            saved = viewer.save("rag", r"C:\papers\публикация.pdf", data)
            self.assertEqual(saved.name, "публикация.pdf")
            self.assertFalse(viewer.corpus("rag").db.exists())
            with self.assertRaisesRegex(ValueError, "Python"):
                viewer.submit_saved("rag", saved.publication_id)
            runner.assert_not_called()
        self.assertEqual(self.queue.saved("rag"), [saved])
        job = self.queue.submit_saved("rag", saved.publication_id)
        self.assertEqual(job.future.result(timeout=15), UploadOutcome("ok", "complete", True))
        self.assertTrue(self.queue.corpus("rag").db.is_file())

    def test_invalid_upload_is_not_saved_and_modified_file_is_not_processed(self):
        with self.assertRaisesRegex(ValueError, "PDF"):
            self.queue.save("solar", "not.pdf", b"not a pdf")
        self.assertEqual(self.queue.saved("solar"), [])
        saved = self.queue.save("solar", "article.pdf", pdf_bytes())
        path = self.queue.corpus("solar").pdf_dir / f"{saved.publication_id}.pdf"
        path.write_bytes(pdf_bytes(b"changed"))
        with patch("app.ingest.run_cli") as runner:
            job = self.queue.submit_saved("solar", saved.publication_id)
            self.assertEqual(job.future.result(timeout=15), UploadOutcome("local_failed", error_code="file_changed"))
            runner.assert_not_called()

    def test_frozen_app_accepts_an_explicit_external_interpreter(self):
        project = Path(__file__).resolve().parents[1]
        with (patch.object(sys, "frozen", True, create=True),
              patch.dict(os.environ, {"SCIEXTRACT_ENGINE_PROJECT": str(project),
                                      "SCIEXTRACT_ENGINE_PYTHON": sys.executable})):
            self.assertEqual(configured_engine(), UploadEngine(project, Path(sys.executable)))

    def test_two_queues_sharing_a_corpus_do_not_start_parallel_workers(self):
        second = UploadQueue(self.queue.root)
        self.addCleanup(second._pool.shutdown)
        data = pdf_bytes()
        saved = self.queue.save("solar", "article.pdf", data)
        started, release = Event(), Event()

        def run(*_args):
            started.set()
            release.wait(timeout=5)
            return UploadOutcome("ok", "complete", True)

        with patch("app.ingest.run_cli", side_effect=run) as worker:
            first = self.queue.submit_saved("solar", saved.publication_id)
            try:
                self.assertTrue(started.wait(timeout=5))
                duplicate = second.submit_saved("solar", saved.publication_id)
                self.assertEqual(duplicate.future.result(timeout=5).status, "busy")
            finally:
                release.set()
            self.assertEqual(first.future.result(timeout=5).status, "ok")
            worker.assert_called_once()
