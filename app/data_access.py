"""Data and path handling for the local interface."""

from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from core.export import check_template, export_csv
from core.filehash import sha256_file
from core.pipeline import select_pdfs
from core.store import Store


@dataclass(frozen=True)
class Corpus:
    db: Path
    pdf_dir: Path

    @classmethod
    def connect(cls, db_path: str, directory: str) -> "Corpus":
        if not db_path.strip() or not directory.strip():
            raise ValueError("Укажи файл SQLite и папку с PDF.")
        db = Path(db_path.strip().strip('"')).expanduser().resolve()
        pdf_dir = Path(directory.strip().strip('"')).expanduser().resolve()
        if not db.is_file():
            raise ValueError("Файл SQLite по указанному пути не найден.")
        if not pdf_dir.is_dir():
            raise ValueError("Папка с PDF по указанному пути не найдена.")
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
            tables = {name for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
        if not {"publications", "records", "attempts"} <= tables:
            raise ValueError("В SQLite нет таблиц обработанного корпуса SciExtract.")
        return cls(db, pdf_dir)

    def pdf_for(self, stored_path: str, expected_hash: str | None = None) -> Path:
        path = Path(stored_path).resolve()
        if not path.is_relative_to(self.pdf_dir.resolve()) or path.suffix.lower() != ".pdf":
            raise ValueError("Источник находится вне подключённой папки PDF.")
        if not path.is_file():
            raise ValueError("PDF источника больше не доступен по сохранённому пути.")
        if expected_hash and sha256_file(path) != expected_hash:
            raise ValueError("PDF изменился после обработки. Повтори обработку статьи.")
        return path


def publication_labels(publications: list[dict]) -> dict[str, str]:
    return {row["publication_id"]: row["fields"].get("title") or row["publication_id"]
            for row in publications}


def comparison_input(card: dict) -> dict:
    fields = card["fields"]
    entities = card["entities"]
    context = fields.get("validation_context")
    linked_fields = {}
    for entity in entities.values():
        linked_fields.update({key: value for key, value in entity.items() if key != "record_id"})
    return {
        **linked_fields,
        **fields,
        **(fields.get("normalization_input") or {}),
        "context": context or {},
        "publication_id": card["publication_id"],
        "record_id": card["record_id"],
        "sources": card["sources"],
    }


def make_export(store: Store, domain: str, corpus: Corpus, selected: list[str] | None, *, review=None):
    if selected == []:
        raise ValueError("Выбери хотя бы одну публикацию.")
    pdfs = select_pdfs(corpus.pdf_dir, selected or ())
    template = corpus.pdf_dir.parent / "submission_template"
    if template.is_dir():
        check_template(domain, template)
    with TemporaryDirectory(prefix="sciextract-") as temp:
        target = Path(temp) / "csv"
        counts = export_csv(store, domain, corpus.pdf_dir, pdfs, target, review=review)
        result = BytesIO()
        with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
            for csv_file in sorted(target.glob("*.csv")):
                archive.write(csv_file, csv_file.name)
    return result.getvalue(), counts
