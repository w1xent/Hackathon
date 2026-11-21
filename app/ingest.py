"""Run the existing CLI for a single upload in a dedicated local corpus."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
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
EXTRACTION_STAGES = {
    "publication_materials": "Публикация и материалы", "devices_layers": "Приборы и слои",
    "measurements": "Условия измерений", "publication_datasets_tasks": "Публикация, датасеты и задачи",
    "configurations": "Конфигурации", "experiments": "Эксперименты", "results": "Результаты",
}
ERROR_LABELS = {
    "authorization": "KIE отклонил ключ или доступ к модели. Проверь ключ и права доступа.",
    "billing_required": "KIE требует оплату. Проверь баланс и пополни кредиты.",
    "missing_token": "Сохрани ключ KIE и повтори обработку.",
    "missing_dependency": "Движок не смог загрузить зависимость. Проверь, что ZIP распакован целиком.",
    "configuration": "Проверь настройки KIE и название модели.",
    "model_unavailable": "KIE не нашёл выбранную модель. Проверь настройки модели.",
    "rate_limit": "KIE ограничил частоту запросов. Повтори обработку позже.",
    "timeout": "Ответ KIE не пришёл вовремя. Повтори обработку.",
    "service_unavailable": "KIE временно недоступен. Повтори обработку позже.",
    "network_error": "Не удалось подключиться к KIE. Проверь интернет и повтори обработку.",
    "part_error": "Движок не смог обработать одну из частей.",
    "output_limit": "Ответ модели оборвался на лимите вывода.",
    "invalid_json": "Модель вернула неполный или некорректный JSON.",
    "invalid_cache": "Сохранённый ответ части повреждён.",
}


@dataclass(frozen=True)
class UploadOutcome:
    status: str
    stage: str | None = None
    in_scope: bool | None = None
    error_code: str | None = None
    step: str | None = None
    part: int | None = None
    message: str | None = None
    source_review: int = 0


@dataclass(frozen=True)
class UploadEngine:
    project_root: Path
    python: Path
    bundled: bool = False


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
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "SciExtract" / "uploads"
    return UPLOAD_ROOT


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
        folder = Path(sys.executable).resolve().parent / "engine"
        root, executable = folder / "project", folder / "python" / "python.exe"
        if (root / "cli.py").is_file() and executable.is_file():
            return UploadEngine(root, executable, bundled=True)
        raise ValueError("Встроенный движок не найден. Распакуй ZIP целиком и запусти SciExtract.exe из папки приложения.")
    return UploadEngine(PROJECT_ROOT, Path(sys.executable))


def outcome_from_status(event: dict, in_scope: bool | None = None) -> UploadOutcome:
    processing = event.get("processing") or {}
    failure = next((part for part in processing.get("parts", []) if part.get("error")), {})
    diagnostic = next(iter(processing.get("processing_diagnostics", [])), {})
    status = "incomplete" if event.get("incomplete") or processing.get("incomplete") else event["status"]
    return UploadOutcome(
        status, event.get("stage"), event.get("in_scope", in_scope),
        failure.get("error") or diagnostic.get("code"),
        failure.get("stage") or diagnostic.get("stage"),
        failure.get("part") or failure.get("number"),
        event.get("message"), len(processing.get("source_review", [])),
    )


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


def _saved_pdf(path: Path) -> SavedPdf:
    try:
        name = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["name"]
        name = PureWindowsPath(name).name
    except (OSError, ValueError, TypeError, KeyError):
        name = ""
    return SavedPdf(path.stem, name or path.name)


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
        outcome = outcome_from_status(attempt, scope)
        if scope:
            results = store.export_rows(domain, publication_id, "results", pdf_dir=corpus.pdf_dir)
            review = sum(not any(source["status"] == "verified" and source.get("checker_ok") is not False
                                 for source in row["sources"]) for row in results)
            outcome = replace(outcome, source_review=review)
        return outcome


_SPAWN_LOCK = Lock()


def _start_worker(command, project_root, env=None):
    env = os.environ.copy() if env is None else env
    options = dict(cwd=project_root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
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
            options: tuple[str, ...], *, key_file: Path | None = None) -> UploadOutcome:
    cache = corpus.db.parent / "cache"
    command = [str(engine.python), "-X", "utf8", str(engine.project_root / "cli.py"), "run", domain,
               str(corpus.pdf_dir), "--db", str(corpus.db), "--pdf", publication_id,
               "--cache-dir", str(cache), *options]
    env = {**os.environ, "VINITI_TESSERACT_CACHE": str(cache / "tesseract")}
    if key_file is not None:
        env["SCIEXTRACT_KIE_SETTINGS"] = str(key_file)
        env.setdefault("KIE_MODEL", "deepseek-v4-1-flash")
    with _start_worker(command, engine.project_root, env) as worker:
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
        if (status == "ok" and worker.returncode == 0
                or status in ("needs_review", "failed", "incomplete") and worker.returncode == 1):
            return outcome_from_status(event)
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

    @property
    def key_file(self) -> Path:
        return self.root / "kie.env"

    def save_key(self, token: str) -> None:
        token = token.strip()
        if not token or not token.isascii() or any(not ch.isprintable() or ch.isspace() for ch in token):
            raise ValueError("Введи ключ KIE без пробелов.")
        self.root.mkdir(parents=True, exist_ok=True)
        _write_file(self.key_file, f"KIE_API_KEY={json.dumps(token)}\n".encode("utf-8"))

    def corpus(self, domain: str) -> Corpus:
        if domain not in HEADERS:
            raise ValueError("Выбери Solar или RAG.")
        directory = self.root / domain
        return Corpus(directory / "uploads.sqlite", directory / "pdf")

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
                if previous and previous.status == "ok":
                    return previous
                if engine.bundled:
                    outcome = run_cli(engine, corpus, domain, publication_id, self.options, key_file=self.key_file)
                else:
                    outcome = run_cli(engine, corpus, domain, publication_id, self.options)
                if outcome.status == "ok" and outcome.in_scope:
                    return recorded_outcome(corpus, domain, publication_id) or outcome
                return outcome
        except (OSError, ValueError, sqlite3.Error):
            return UploadOutcome("local_failed")
