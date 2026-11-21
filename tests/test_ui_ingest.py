"""Run the real CLI and SQLite behind uploads with offline extraction stages."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from app.ingest import UploadOutcome, UploadQueue, recorded_outcome, upload_id
from core.contracts import Decision, Document, Page, Record, Review
from core.pipeline import Stages
from core.store import Store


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
        return (Record("results", "R01", {"metric_name": "PCE" if domain == "solar" else "Recall",
                                         "extraction_status": "extracted"}),)

    return Stages("offline-upload-test", parse, screen, extract,
                  lambda _doc, records: Review(records),
                  lambda _doc, records: records, lambda _doc, _records: ())


class UploadQueueTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.queue = UploadQueue(Path(folder.name), options=("--adapter", "tests.test_ui_ingest:fixture_stages"))
        self.addCleanup(self.queue._pool.shutdown)

    def test_same_filename_isolated_and_processed_content_is_reused(self):
        data = b"%PDF-1.4 included"
        a = self.queue.submit("solar", "article.pdf", data)
        self.assertEqual(a.future.result(timeout=15), UploadOutcome("ok", "complete", True))
        for domain, blob in (("solar", b"%PDF-1.4 excluded"), ("rag", data)):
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
            data = b"%PDF-1.4 " + suffix
            job = self.queue.submit("solar", "same-name.pdf", data)
            self.assertEqual(job.future.result(timeout=15), outcome)
            self.assertEqual(recorded_outcome(corpus, "solar", upload_id(data)), outcome)
        with Store(corpus.db) as store:
            self.assertEqual(store.list_publications("solar", corpus.pdf_dir), [])

    def test_repeated_click_cannot_start_a_second_job_in_the_same_domain(self):
        started, release = Event(), Event()

        def process(*args):
            started.set()
            release.wait(timeout=5)
            return UploadOutcome("ok", "complete", True)

        with patch.object(self.queue, "_process", side_effect=process) as worker:
            first = self.queue.submit("solar", "a.pdf", b"same")
            try:
                self.assertTrue(started.wait(timeout=5))
                self.assertIs(self.queue.submit("solar", "a.pdf", b"same"), first)
                with self.assertRaisesRegex(ValueError, "Дождись завершения"):
                    self.queue.submit("solar", "b.pdf", b"different")
                self.assertIs(self.queue.latest("solar"), first)
            finally:
                release.set()
            self.assertEqual(first.future.result(timeout=5).status, "ok")
            worker.assert_called_once()
