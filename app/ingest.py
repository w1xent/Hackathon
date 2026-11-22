"""Run the existing CLI for a single upload in a dedicated local corpus."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Lock

from app.data_access import Corpus
from app.pdf_view import open_pdf
from core.export import confirmed_source
from core.filehash import sha256_file
from core.store import Store
from core.submission import HEADERS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = PROJECT_ROOT / "data" / "ui-uploads"
UPLOAD_ID = re.compile(r"upload-[0-9a-f]{64}")
STAGE_LABELS = {
    "parse": "Разбор PDF", "screen": "Отбор публикации", "extract": "Извлечение",
    "verify": "Проверка источников", "normalize": "Нормализация", "validate": "Проверка правил",
    "contract": "Проверка результата", "store": "Запись в SQLite", "complete": "Завершено",
}
ERROR_LABELS = {
    "authorization": "KIE отклонил ключ или доступ. Проверь ключ и права аккаунта KIE.",
    "billing_required": "KIE требует оплату. Пополни баланс или проверь оплату в кабинете KIE.",
    "rate_limit": "Достигнут лимит запросов KIE. Повтори позже.",
    "model_unavailable": "Модель KIE недоступна. Проверь настройки модели.",
    "network_error": "Нет соединения с KIE. Проверь сеть и повтори обработку.",
    "timeout": "KIE не ответил вовремя. Повтори обработку.",
    "service_unavailable": "Сервис KIE временно недоступен. Повтори позже.",
    "parts_incomplete": "Часть данных не обработана. Повтори обработку сохранённого PDF.",
}


@dataclass(frozen=True)
class UploadOutcome:
    status: str
    stage: str | None = None
    in_scope: bool | None = None
    error_code: str | None = None
    message: str | None = None
    incomplete: bool = False
    review_count: int = 0
    pending_count: int = 0
    failed_pass: str | None = None


@dataclass(frozen=True)
class UploadEngine:
    project_root: Path
    python: Path
    settings: Path | None = None


@dataclass(frozen=True)
class SavedPdf:
    publication_id: str
    name: str


@dataclass(frozen=True)
class UploadJob:
    publication_id: str
    name: str
    future: Future[UploadOutcome]


def upload_root() -> Path:
    if directory := os.environ.get("SCIEXTRACT_UPLOADS_DIR"):
        return Path(directory).expanduser()
    if getattr(sys, "frozen", False):
        return desktop_data_root() / "uploads"
    return UPLOAD_ROOT


def desktop_data_root() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "SciExtract"


def configured_engine() -> UploadEngine | None:
    project = os.environ.get("SCIEXTRACT_ENGINE_PROJECT")
    python = os.environ.get("SCIEXTRACT_ENGINE_PYTHON")
    if bool(project) != bool(python):
        raise ValueError("Укажи и папку проекта, и путь к Python для обработки.")
    if project and python:
        root, executable = Path(project).expanduser().absolute(), Path(python).expanduser().absolute()
        if not (root / "cli.py").is_file() or not executable.is_file():
            raise ValueError("Не найден cli.py проекта или указанный исполняемый файл Python.")
        return UploadEngine(root, executable)
    if getattr(sys, "frozen", False):
        runtime = Path(sys.executable).parent / "engine"
        project = runtime / "Lib" / "site-packages"
        python = runtime / "python.exe"
        if python.is_file() and (project / "cli.py").is_file() and (runtime / ".env.example").is_file():
            return UploadEngine(project, python, desktop_data_root() / ".env")
        return None
    return UploadEngine(PROJECT_ROOT, Path(sys.executable))


def upload_id(pdf: bytes) -> str:
    return f"upload-{sha256(pdf).hexdigest()}"


def _write_file(path: Path, data: bytes) -> None:
    pending = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    temporary = Path(pending.name)
    try:
        with pending:
            pending.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_engine_key(engine: UploadEngine, key: str) -> None:
    key = key.strip()
    if not key or not key.isprintable() or any(character.isspace() for character in key):
        raise ValueError("Введи ключ KIE без пробелов.")
    settings = engine.settings
    if settings is None:
        raise ValueError("Ключ настраивается в окружении подключённого проекта.")
    source = settings if settings.is_file() else engine.python.with_name(".env.example")
    config = source.read_text(encoding="utf-8-sig")
    assignment = f"KIE_API_KEY={json.dumps(key, ensure_ascii=False)}"
    config, replaced = re.subn(r"(?m)^KIE_API_KEY[ \t]*=[^\n]*", lambda _: assignment, config)
    if not replaced:
        config = f"{config.rstrip()}\n{assignment}\n"
    settings.parent.mkdir(parents=True, exist_ok=True)
    _write_file(settings, config.encode("utf-8"))


def upload_corpus(root: Path, domain: str) -> Corpus:
    if domain not in HEADERS:
        raise ValueError("Выбери Solar или RAG.")
    directory = root / domain
    return Corpus(directory / "uploads.sqlite", directory / "pdf")


def _saved_pdf(path: Path) -> SavedPdf:
    try:
        name = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["name"]
        name = PureWindowsPath(name).name
    except (OSError, ValueError, TypeError, KeyError):
        name = ""
    return SavedPdf(path.stem, name or path.name)


def _outcome(event, scope=None):
    processing = event.get("processing") or {}
    problems = [part for part in processing.get("parts", []) if part.get("error")]
    problems.extend(processing.get("processing_diagnostics", []))
    reason = next((item for item in problems if (item.get("error") or item.get("code")) in ERROR_LABELS
                   and item.get("code") != "parts_incomplete"),
                  problems[0] if problems else {})
    return UploadOutcome(
        event["status"], event.get("stage"), event.get("in_scope", scope),
        reason.get("error") or reason.get("code"), event.get("message"),
        bool(event.get("incomplete") or processing.get("incomplete") or event["status"] == "incomplete"),
        pending_count=len({block for blocks in processing.get("unprocessed_blocks", {}).values() for block in blocks}),
        failed_pass=reason.get("stage"),
    )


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
        outcome = _outcome(attempt, scope)
        if outcome.status != "ok" or outcome.incomplete or scope is not True:
            return outcome
        results = store.export_rows(domain, publication_id, "results", pdf_dir=corpus.pdf_dir)
        review_count = sum(not confirmed_source(row) for row in results
                           if row["sources"] or row["fields"].get("extraction_status") == "extracted")
        return UploadOutcome("ok", outcome.stage, scope, review_count=review_count)


_SPAWN_LOCK = Lock()


def _start_worker(command, workdir, env):
    options = dict(cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                   stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return subprocess.Popen(command, **options)

    # The external Python must use its own DLLs, rather than the viewer's bundled libraries.
    from ctypes import WinDLL, WinError, c_wchar_p, get_last_error

    bundle = Path(sys._MEIPASS).resolve()
    if "PATH" in env:
        env["PATH"] = os.pathsep.join(
            item for item in env["PATH"].split(os.pathsep)
            if item and not Path(item.strip('"')).resolve().is_relative_to(bundle)
        )
    set_dll_directory = WinDLL("kernel32", use_last_error=True).SetDllDirectoryW
    set_dll_directory.argtypes = (c_wchar_p,)
    with _SPAWN_LOCK:
        if not set_dll_directory(None):
            raise WinError(get_last_error())
        try:
            return subprocess.Popen(command, **options)
        finally:
            set_dll_directory(str(bundle))


def run_cli(engine: UploadEngine, corpus: Corpus, domain: str, publication_id: str,
            options: tuple[str, ...]) -> UploadOutcome:
    env = os.environ.copy()
    workdir = engine.project_root
    command = [str(engine.python)]
    if settings := engine.settings:
        workdir = settings.parent
        workdir.mkdir(parents=True, exist_ok=True)
        config = settings if settings.is_file() else engine.python.with_name(".env.example")
        env["VINITI_ENV_FILE"] = str(config)
        env.setdefault("HF_HOME", str(workdir / "huggingface"))
        models = engine.python.with_name("models")
        if models.is_dir():
            env.setdefault("DOCLING_ARTIFACTS_PATH", str(models))
        command.append("-I")
    command.extend(["-X", "utf8", str(engine.project_root / "cli.py"), "run", domain,
                    str(corpus.pdf_dir), "--db", str(corpus.db), "--pdf", publication_id, *options])
    with _start_worker(command, workdir, env) as worker:
        stdout, stderr = worker.communicate()
    for line in reversed(stdout.splitlines()):
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("publication_id") != publication_id or event.get("domain") != domain:
            continue
        status = event.get("status")
        if status == "ok":
            outcome = _outcome(event)
            # Tolerant runs can persist partial records and still exit with code 1.
            if worker.returncode == int(outcome.incomplete):
                return outcome
        elif status in ("needs_review", "failed", "incomplete") and worker.returncode == 1:
            return _outcome(event)
    for code in ("missing_token", "configuration", "missing_dependency"):
        if re.search(rf"(?m)^viniti: {code}:", stderr):
            return UploadOutcome("startup_failed", error_code=code)
    return UploadOutcome("startup_failed")


class UploadQueue:
    """One active CLI job per domain in the local app process."""

    def __init__(self, root: Path, *,
                 engine: UploadEngine | None = UploadEngine(PROJECT_ROOT, Path(sys.executable)),
                 options: tuple[str, ...] = ("--provider", "kie")):
        self.root = root.resolve()
        self.engine = engine
        self.options = options
        self._pool = ThreadPoolExecutor(max_workers=len(HEADERS), thread_name_prefix="sciextract")
        self._lock = Lock()
        self._jobs: dict[str, UploadJob] = {}

    def corpus(self, domain: str) -> Corpus:
        return upload_corpus(self.root, domain)

    def latest(self, domain: str) -> UploadJob | None:
        with self._lock:
            return self._jobs.get(domain)

    def save(self, domain: str, name: str, pdf: bytes) -> SavedPdf:
        corpus = self.corpus(domain)
        with open_pdf(pdf):
            pass
        publication_id = upload_id(pdf)
        path = corpus.pdf_dir / f"{publication_id}.pdf"
        with self._lock:
            corpus.pdf_dir.mkdir(parents=True, exist_ok=True)
            if not path.is_file() or sha256_file(path) != publication_id.removeprefix("upload-"):
                _write_file(path, pdf)
            metadata = path.with_suffix(".json")
            if not metadata.is_file():
                display_name = PureWindowsPath(name).name or path.name
                _write_file(metadata, json.dumps({"name": display_name}, ensure_ascii=False).encode("utf-8"))
        return _saved_pdf(path)

    def saved(self, domain: str) -> list[SavedPdf]:
        directory = self.corpus(domain).pdf_dir
        files = (_saved_pdf(path) for path in directory.glob("upload-*.pdf")
                 if path.is_file() and UPLOAD_ID.fullmatch(path.stem))
        return sorted(files, key=lambda item: (item.name.casefold(), item.publication_id))

    def submit(self, domain: str, name: str, pdf: bytes) -> UploadJob:
        return self.submit_saved(domain, self.save(domain, name, pdf).publication_id)

    def submit_saved(self, domain: str, publication_id: str) -> UploadJob:
        engine = self.engine
        if engine is None:
            raise ValueError("Подключи Python-окружение для обработки PDF.")
        corpus = self.corpus(domain)
        if not UPLOAD_ID.fullmatch(publication_id):
            raise ValueError("Неизвестный идентификатор PDF.")
        path = corpus.pdf_dir / f"{publication_id}.pdf"
        if not path.is_file():
            raise ValueError("Сохранённый PDF недоступен.")
        with self._lock:
            current = self._jobs.get(domain)
            if current and not current.future.done():
                if current.publication_id == publication_id:
                    return current
                raise ValueError("Дождись завершения текущей обработки в этом домене.")
            worker = self._pool.submit(self._process, corpus, domain, publication_id, path, engine)
            job = UploadJob(publication_id, _saved_pdf(path).name, worker)
            self._jobs[domain] = job
            return job

    def _process(self, corpus: Corpus, domain: str, publication_id: str, path: Path,
                 engine: UploadEngine) -> UploadOutcome:
        try:
            # Coordinate separate viewer processes without locking the results database used by the CLI.
            with closing(sqlite3.connect(corpus.db.with_name(".upload-worker.sqlite"), timeout=0)) as guard:
                try:
                    guard.execute("BEGIN EXCLUSIVE")
                except sqlite3.OperationalError as error:
                    if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                        return UploadOutcome("busy")
                    raise
                if sha256_file(path) != publication_id.removeprefix("upload-"):
                    return UploadOutcome("local_failed", error_code="file_changed")
                previous = recorded_outcome(corpus, domain, publication_id)
                if previous and previous.status == "ok" and not previous.incomplete:
                    return previous
                outcome = run_cli(engine, corpus, domain, publication_id, self.options)
                if outcome.status == "ok":
                    return recorded_outcome(corpus, domain, publication_id) or outcome
                return outcome
        except (OSError, ValueError, sqlite3.Error):
            return UploadOutcome("local_failed")
