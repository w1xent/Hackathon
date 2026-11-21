"""Run the existing CLI for a single upload in a dedicated local corpus."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Lock

from app.data_access import Corpus
from core.filehash import sha256_file
from core.store import Store
from core.submission import HEADERS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = PROJECT_ROOT / "data" / "ui-uploads"
STAGE_LABELS = {
    "parse": "Разбор PDF", "screen": "Отбор публикации", "extract": "Извлечение",
    "verify": "Проверка источников", "normalize": "Нормализация", "validate": "Проверка правил",
    "contract": "Проверка результата", "store": "Запись в SQLite", "complete": "Завершено",
}


@dataclass(frozen=True)
class UploadOutcome:
    status: str
    stage: str | None = None
    in_scope: bool | None = None


@dataclass(frozen=True)
class UploadJob:
    publication_id: str
    name: str
    future: Future[UploadOutcome]


def upload_id(pdf: bytes) -> str:
    return f"upload-{sha256(pdf).hexdigest()}"


def persist_pdf(corpus: Corpus, publication_id: str, pdf: bytes) -> Path:
    path = corpus.pdf_dir / f"{publication_id}.pdf"
    if path.is_file() and sha256_file(path) == publication_id.removeprefix("upload-"):
        return path
    corpus.pdf_dir.mkdir(parents=True, exist_ok=True)
    # A process opening this path either sees the previous file or the complete upload.
    with NamedTemporaryFile(dir=corpus.pdf_dir, suffix=".part", delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(pdf)
            pending.close()
            temporary.replace(path)
        finally:
            pending.close()
            temporary.unlink(missing_ok=True)
    return path


def recorded_outcome(corpus: Corpus, domain: str, publication_id: str) -> UploadOutcome | None:
    if not corpus.db.is_file():
        return None
    with Store(corpus.db) as store, store.snapshot():
        attempt = store.attempts(domain, corpus.pdf_dir).get(publication_id)
        if attempt is None:
            return None
        scope = None
        if attempt["status"] == "ok":
            publication = next((row for row in store.list_publications(domain, corpus.pdf_dir)
                                if row["publication_id"] == publication_id), None)
            if publication is None:
                return None
            scope = publication["fields"].get("in_scope")
        return UploadOutcome(attempt["status"], attempt["stage"], scope)


def run_cli(project_root: Path, corpus: Corpus, domain: str, publication_id: str,
            options: tuple[str, ...]) -> UploadOutcome:
    command = [sys.executable, "-X", "utf8", str(project_root / "cli.py"), "run", domain,
               str(corpus.pdf_dir), "--db", str(corpus.db), "--pdf", publication_id, *options]
    result = subprocess.run(command, cwd=project_root, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8",
                            errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for line in reversed(result.stdout.splitlines()):
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("publication_id") != publication_id or event.get("domain") != domain:
            continue
        status = event.get("status")
        if (status == "ok" and result.returncode == 0
                or status in ("needs_review", "failed") and result.returncode == 1):
            return UploadOutcome(status, event.get("stage"), event.get("in_scope"))
    return UploadOutcome("startup_failed")


class UploadQueue:
    """One active CLI job per domain in the local app process."""

    def __init__(self, root: Path, project_root: Path = PROJECT_ROOT, *,
                 options: tuple[str, ...] = ("--provider", "kie")):
        self.root = root.resolve()
        self.project_root = project_root
        self.options = options
        self._pool = ThreadPoolExecutor(max_workers=len(HEADERS), thread_name_prefix="sciextract")
        self._lock = Lock()
        self._jobs: dict[str, UploadJob] = {}

    def corpus(self, domain: str) -> Corpus:
        if domain not in HEADERS:
            raise ValueError("Выбери Solar или RAG.")
        directory = self.root / domain
        return Corpus(directory / "uploads.sqlite", directory / "pdf")

    def latest(self, domain: str) -> UploadJob | None:
        with self._lock:
            return self._jobs.get(domain)

    def submit(self, domain: str, name: str, pdf: bytes) -> UploadJob:
        corpus = self.corpus(domain)
        publication_id = upload_id(pdf)
        with self._lock:
            current = self._jobs.get(domain)
            if current and not current.future.done():
                if current.publication_id == publication_id:
                    return current
                raise ValueError("Дождись завершения текущей обработки в этом домене.")
            worker = self._pool.submit(self._process, corpus, domain, publication_id, pdf)
            job = UploadJob(publication_id, name, worker)
            self._jobs[domain] = job
            return job

    def _process(self, corpus: Corpus, domain: str, publication_id: str, pdf: bytes) -> UploadOutcome:
        try:
            persist_pdf(corpus, publication_id, pdf)
            previous = recorded_outcome(corpus, domain, publication_id)
            if previous and previous.status == "ok":
                return previous
            return run_cli(self.project_root, corpus, domain, publication_id, self.options)
        except (OSError, ValueError, sqlite3.Error):
            return UploadOutcome("local_failed")
