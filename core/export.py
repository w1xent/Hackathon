"""Project a consistent SQLite snapshot into the participant CSV format."""

import csv
import json
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory, mkdtemp

from core.filehash import sha256_file
from core.store import Store
from core.submission import HEADERS, key_column


def check_template(domain: str, directory: Path):
    headers = HEADERS[domain]
    files = {path.stem for path in directory.glob("*.csv")}
    if files != headers.keys():
        raise ValueError(
            f"{directory}: missing CSVs {sorted(headers.keys() - files)}, "
            f"unexpected CSVs {sorted(files - headers.keys())}"
        )
    for table, columns in headers.items():
        with (directory / f"{table}.csv").open(encoding="utf-8-sig", newline="") as handle:
            if tuple(next(csv.reader(handle), ())) != columns:
                raise ValueError(f"{table}.csv headers differ from the {domain} contract")
    schema = directory / "schema.json"
    if schema.is_file():
        with schema.open(encoding="utf-8") as handle:
            external = json.load(handle)
        if external["tables"] != {name: list(columns) for name, columns in headers.items()}:
            raise ValueError(f"{schema}: columns differ from the {domain} contract")
        if external["keys"] != {name: key_column(domain, name) for name in headers}:
            raise ValueError(f"{schema}: keys differ from the {domain} contract")


def _csv_value(value):
    if type(value) is bool:
        return "true" if value else "false"
    return value


def _source_cells(source):
    return {f"source_{column}": source.get(column)
            for column in ("page", "section", "table", "figure", "fragment")} if source else {}


def _row(table, key, value):
    if table == "issues":
        sources = value["sources"]
        source = sources[0] if sources else None
        return {
            key: value["issue_id"], "record_ids": ";".join(value["record_ids"]),
            "check_name": value["check_name"], "description": value["description"],
            **_source_cells(source),
        }
    return {key: value["record_id"], **value["fields"], **_source_cells(value["source"])}


def _select_results(rows, publication_id, review):
    included = {}
    for row in rows:
        record_id = row["record_id"]
        confirmed = next((source for source in row["sources"]
                          if source.get("status") == "verified" and source.get("checker_ok") is not False), None)
        if confirmed:
            included[record_id] = {**row, "source": confirmed}
            continue
        sources = [
            {key: source.get(key) for key in ("page", "status", "checker_ok", "reasons", "detail")}
            for source in row["sources"]
        ]
        review.append({"table": "results", "publication_id": publication_id, "result_id": record_id,
                       "reason": "source_unconfirmed" if sources else "source_missing", "sources": sources})
    for row in included.values():
        target = str(row["fields"].get("duplicate_of") or "").strip()
        if target and target not in included:
            row["fields"]["duplicate_of"] = None
    return included


def _submission_issues(rows, publication_id, results, review):
    for row in rows:
        if row["status"] != "violation":
            continue
        removed = [record_id for record_id in row["record_ids"] if record_id not in results]
        if removed:
            review.append({"table": "issues", "publication_id": publication_id, "issue_id": row["issue_id"],
                           "reason": "linked_results_excluded", "result_ids": removed})
        else:
            yield row


def ready_publications(publications, attempts, pdfs):
    ready = {}
    pending = []
    for path in pdfs:
        pid = path.stem
        record, attempt = publications.get(pid), attempts.get(pid, {})
        if (record and record["pdf_path"] == str(path.resolve()) and attempt.get("status") == "ok"
                and not attempt.get("incomplete")):
            ready[pid] = record
        else:
            pending.append(pid)
    return ready, pending


def export_csv(store: Store, domain: str, pdf_dir: Path, pdfs: list[Path], output: Path, *, review=None):
    """Export current results and optionally collect RAG rows requiring source review."""
    expected = {path.stem: path for path in pdfs}
    if not expected:
        raise ValueError("Cannot export an empty selection")
    headers = HEADERS[domain]
    output = output.resolve()
    if output == pdf_dir.resolve():
        raise ValueError("Use a separate CSV output directory")
    rejected = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".viniti-export-") as temporary:
        staging = Path(temporary) / "csv"
        staging.mkdir()
        with store.snapshot():
            publications = {p["publication_id"]: p for p in store.list_publications(domain, pdf_dir)}
            attempts = store.attempts(domain, pdf_dir)
            ready, pending = ready_publications(publications, attempts, pdfs)
            if pending:
                raise ValueError(f"Missing or failed current results: {', '.join(sorted(pending))}")
            versions = {(p["mode"], p["pipeline_version"]) for p in ready.values()}
            if len(versions) != 1:
                raise ValueError("Selected publications have mixed modes or pipeline versions")
            mode, _ = next(iter(versions))
            if pdf_dir.name == "test" and mode != "pipeline":
                raise ValueError("Test export requires pipeline results")
            # The RAG submission filters on source status. The replay mirrors dev_gold.
            confirmed = {
                pid: _select_results(store.export_rows(domain, pid, "results", pdf_dir=pdf_dir), pid, rejected)
                for pid in ready
            } if domain == "rag" and mode == "pipeline" else {}
            counts = {}
            for table, columns in headers.items():
                count = 0
                with (staging / f"{table}.csv").open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(columns)
                    for pid, publication in ready.items():
                        if table == "publications":
                            rows = (publication["fields"],)
                        else:
                            key = key_column(domain, table)
                            values = store.export_rows(domain, pid, table, pdf_dir=pdf_dir)
                            if table == "results" and pid in confirmed:
                                values = confirmed[pid].values()
                            if table == "issues":
                                values = (_submission_issues(values, pid, confirmed[pid], rejected)
                                          if pid in confirmed else (row for row in values if row["status"] == "violation"))
                            rows = (_row(table, key, value) for value in values)
                        for row in rows:
                            row = {**row, "publication_id": pid}
                            writer.writerow([_csv_value(row.get(column)) for column in columns])
                            count += 1
                counts[table] = count
        stale = [pid for pid, publication in ready.items()
                 if publication["pdf_sha256"] is None or sha256_file(expected[pid]) != publication["pdf_sha256"]]
        if stale:
            identifiers = ", ".join(sorted(stale))
            raise ValueError(f"PDF changed or has no stored SHA-256: {identifiers}. Reprocess these PDFs with run.")
        _publish(staging, output, headers)
    if review is not None:
        review.extend(rejected)
    return counts


def _publish(staging: Path, output: Path, headers):
    if not output.exists():
        staging.rename(output)
        return
    allowed = {f"{table}.csv" for table in headers}
    if not output.is_dir() or any(
        path.name not in allowed or not path.is_file() or path.is_symlink() for path in output.iterdir()
    ):
        raise ValueError(f"Use a dedicated CSV output directory: {output}")
    backup_root = Path(mkdtemp(dir=output.parent, prefix=f".{output.name}-previous-"))
    backup = backup_root / output.name
    try:
        output.rename(backup)
        try:
            staging.rename(output)
        except BaseException:
            if not output.exists():
                backup.rename(output)
            raise
    except BaseException:
        if not backup.exists():
            backup_root.rmdir()
        raise
    rmtree(backup_root)
