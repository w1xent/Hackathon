"""Transactional SQLite storage shared by the CLI and the interface."""

import json
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from core.contracts import Article, ArticleResult
from core.filehash import sha256_file
from core.submission import HEADERS, REFERENCES

SCHEMA = """
CREATE TABLE IF NOT EXISTS publications (
    domain TEXT NOT NULL,
    publication_id TEXT NOT NULL,
    pdf_dir TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    pages TEXT NOT NULL,
    fields TEXT NOT NULL,
    decision_blocks TEXT NOT NULL,
    pipeline_version TEXT NOT NULL,
    mode TEXT NOT NULL,
    pdf_sha256 TEXT,
    PRIMARY KEY (domain, pdf_dir, publication_id)
);
CREATE TABLE IF NOT EXISTS records (
    domain TEXT NOT NULL,
    pdf_dir TEXT NOT NULL,
    publication_id TEXT NOT NULL,
    table_name TEXT NOT NULL,
    record_id TEXT NOT NULL,
    fields TEXT NOT NULL,
    field_status TEXT NOT NULL,
    PRIMARY KEY (domain, pdf_dir, publication_id, table_name, record_id),
    FOREIGN KEY (domain, pdf_dir, publication_id)
        REFERENCES publications ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS issues (
    domain TEXT NOT NULL,
    pdf_dir TEXT NOT NULL,
    publication_id TEXT NOT NULL,
    issue_id TEXT NOT NULL,
    check_name TEXT NOT NULL,
    description TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL,
    details TEXT NOT NULL,
    rule_source TEXT,
    PRIMARY KEY (domain, pdf_dir, publication_id, issue_id),
    FOREIGN KEY (domain, pdf_dir, publication_id)
        REFERENCES publications ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS issue_records (
    domain TEXT NOT NULL,
    pdf_dir TEXT NOT NULL,
    publication_id TEXT NOT NULL,
    issue_id TEXT NOT NULL,
    table_name TEXT NOT NULL DEFAULT 'results' CHECK (table_name = 'results'),
    record_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY (domain, pdf_dir, publication_id, issue_id, position),
    FOREIGN KEY (domain, pdf_dir, publication_id, issue_id) REFERENCES issues ON DELETE CASCADE,
    FOREIGN KEY (domain, pdf_dir, publication_id, table_name, record_id)
        REFERENCES records ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS sources (
    domain TEXT NOT NULL,
    pdf_dir TEXT NOT NULL,
    publication_id TEXT NOT NULL,
    table_name TEXT,
    record_id TEXT,
    issue_id TEXT,
    position INTEGER NOT NULL,
    page INTEGER CHECK (page >= 1),
    payload TEXT NOT NULL,
    CHECK ((table_name IS NOT NULL AND record_id IS NOT NULL AND issue_id IS NULL)
        OR (table_name IS NULL AND record_id IS NULL AND issue_id IS NOT NULL)),
    FOREIGN KEY (domain, pdf_dir, publication_id, table_name, record_id)
        REFERENCES records ON DELETE CASCADE,
    FOREIGN KEY (domain, pdf_dir, publication_id, issue_id) REFERENCES issues ON DELETE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS source_record
    ON sources(domain, pdf_dir, publication_id, table_name, record_id, position)
    WHERE record_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS source_issue
    ON sources(domain, pdf_dir, publication_id, issue_id, position)
    WHERE issue_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS issues_by_record
    ON issue_records(domain, pdf_dir, publication_id, table_name, record_id);
CREATE INDEX IF NOT EXISTS publications_by_id
    ON publications(domain, publication_id);
CREATE TABLE IF NOT EXISTS attempts (
    domain TEXT NOT NULL,
    pdf_dir TEXT NOT NULL,
    publication_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'failed', 'needs_review')),
    stage TEXT NOT NULL,
    message TEXT,
    mode TEXT NOT NULL,
    pipeline_version TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    processing TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (domain, pdf_dir, publication_id)
);
"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Store:
    def __init__(self, path: Path):
        if path != Path(":memory:"):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=30)
        try:
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._initialize()
        except BaseException:
            self.close()
            raise

    def _initialize(self):
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version == 2:
                self._db.execute("ALTER TABLE publications ADD COLUMN pdf_sha256 TEXT")
            if version in {2, 3, 4}:
                columns = {row["name"] for row in self._db.execute("PRAGMA table_info(attempts)")}
                if "processing" not in columns:
                    self._db.execute("ALTER TABLE attempts ADD COLUMN processing TEXT NOT NULL DEFAULT '{}'")
                self._db.execute("PRAGMA user_version = 4")
                return
            if version != 0:
                raise ValueError(f"Unsupported database schema version: {version}")
            legacy = self._db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='publications'"
            ).fetchone()
            tables = ("publications", "records", "issues", "issue_records", "sources", "attempts")
            if legacy:
                for index in ("source_record", "source_issue", "issues_by_record", "publications_by_corpus"):
                    self._db.execute(f"DROP INDEX IF EXISTS {index}")
                for table in tables:
                    self._db.execute(f"ALTER TABLE {table} RENAME TO legacy_{table}")
            for statement in SCHEMA.strip().rstrip(";").split(";"):
                self._db.execute(statement)
            if legacy:
                self._db.execute("""
                    INSERT INTO publications (
                        domain, publication_id, pdf_dir, pdf_path, pages, fields,
                        decision_blocks, pipeline_version, mode
                    )
                    SELECT domain, publication_id, pdf_dir, pdf_path, pages, fields,
                           decision_blocks, pipeline_version, mode
                    FROM legacy_publications
                """)
                projections = {
                    "records": "table_name, record_id, old.fields, field_status",
                    "issues": "issue_id, check_name, description, severity, 'violation', '{}', NULL",
                    "issue_records": "issue_id, table_name, record_id, position",
                    "sources": "table_name, record_id, issue_id, position, page, payload",
                }
                for table, columns in projections.items():
                    self._db.execute(
                        f"INSERT INTO {table} SELECT domain, p.pdf_dir, publication_id, {columns} "
                        f"FROM legacy_{table} old JOIN legacy_publications p USING (domain, publication_id)"
                    )
                columns = "domain, pdf_dir, publication_id, status, stage, message, mode, pipeline_version, finished_at"
                self._db.execute(f"INSERT INTO attempts ({columns}) SELECT {columns} FROM legacy_attempts")
                for table in reversed(tables):
                    self._db.execute(f"DROP TABLE legacy_{table}")
            self._db.execute("PRAGMA user_version = 4")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._db.close()

    @contextmanager
    def snapshot(self):
        """Keep a consistent read across several query operations."""
        with self._db:
            self._db.execute("BEGIN")
            yield

    def replace_article(self, result: ArticleResult, version: str, mode: str, *,
                        expected_pdf_sha256: str | None = None, processing=None):
        article = result.document.article
        pdf_sha256 = sha256_file(article.path)
        if expected_pdf_sha256 is not None and pdf_sha256 != expected_pdf_sha256:
            raise ValueError(f"{article.publication_id}: PDF changed during processing; run it again")
        key = (article.domain, str(article.path.parent.resolve()), article.publication_id)
        decision = result.decision
        publication = {
            **decision.bibliography,
            "in_scope": decision.in_scope,
            "exclusion_reason": decision.reason,
        }
        if decision.review_reason is not None:
            publication["review_reason"] = decision.review_reason
        with self._db:
            self._db.execute(
                "DELETE FROM publications WHERE domain = ? AND pdf_dir = ? AND publication_id = ?", key
            )
            self._db.execute(
                """INSERT INTO publications (
                       domain, publication_id, pdf_dir, pdf_path, pages, fields,
                       decision_blocks, pipeline_version, mode, pdf_sha256
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (key[0], key[2], key[1], str(article.path.resolve()),
                 _json([asdict(page) for page in result.document.pages]), _json(publication),
                 _json(decision.evidence_block_ids), version, mode, pdf_sha256),
            )
            for record in result.review.records:
                record_key = (*key, record.table, record.record_id)
                self._db.execute(
                    "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (*record_key, _json(dict(record.fields)), _json(dict(record.field_status))),
                )
                self._write_sources(key, record.sources, record.table, record.record_id)
            for issue in result.review.issues:
                self._db.execute(
                    "INSERT INTO issues VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (*key, issue.issue_id, issue.check_name, issue.description, issue.severity,
                     issue.status, _json(dict(issue.details)), issue.rule_source),
                )
                self._db.executemany(
                    """INSERT INTO issue_records
                       (domain, pdf_dir, publication_id, issue_id, record_id, position)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    ((*key, issue.issue_id, record_id, position)
                     for position, record_id in enumerate(issue.record_ids)),
                )
                self._write_sources(key, issue.sources, issue_id=issue.issue_id)
            self._write_attempt(article, "ok", "complete", None, version, mode, processing)

    def _write_sources(self, key, sources, table=None, record_id=None, issue_id=None):
        self._db.executemany(
            """INSERT INTO sources
               (domain, pdf_dir, publication_id, table_name, record_id, issue_id, position, page, payload)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ((*key, table, record_id, issue_id, position, source.page, _json(asdict(source)))
             for position, source in enumerate(sources)),
        )

    def _write_attempt(self, article, status, stage, message, version, mode, processing):
        self._db.execute(
            """INSERT INTO attempts (domain, pdf_dir, publication_id, status, stage, message, mode,
                                       pipeline_version, finished_at, processing)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?)
               ON CONFLICT(domain, pdf_dir, publication_id) DO UPDATE SET
                 status=excluded.status, stage=excluded.stage, message=excluded.message,
                 mode=excluded.mode, pipeline_version=excluded.pipeline_version,
                 finished_at=excluded.finished_at, processing=excluded.processing""",
            (article.domain, str(article.path.parent.resolve()), article.publication_id,
             status, stage, message, mode, version, _json(processing or {})),
        )

    def record_failure(self, article: Article, stage: str, message: str, version: str, mode: str, *,
                       status="failed", processing=None):
        with self._db:
            self._write_attempt(article, status, stage, message, version, mode, processing)

    def attempts(self, domain: str, pdf_dir: Path):
        attempts = {}
        for row in self._db.execute(
            "SELECT * FROM attempts WHERE domain = ? AND pdf_dir = ? ORDER BY publication_id",
            (domain, str(pdf_dir.resolve())),
        ):
            processing = json.loads(row["processing"])
            attempts[row["publication_id"]] = {**dict(row), "processing": processing,
                                                "incomplete": processing.get("incomplete", False)}
        return attempts

    def list_publications(self, domain: str, pdf_dir: Path):
        rows = self._db.execute(
            """SELECT * FROM publications WHERE domain = ? AND pdf_dir = ?
               ORDER BY publication_id""",
            (domain, str(pdf_dir.resolve())),
        )
        return [
            {**dict(row), "fields": json.loads(row["fields"]),
             "pages": json.loads(row["pages"]),
             "decision_blocks": json.loads(row["decision_blocks"])}
            for row in rows
        ]

    def list_results(
        self, domain: str, pdf_dir: Path, *, publication_id=None, metric=None,
        extraction_status=None, has_issues=None, material_class=None, architecture=None,
        dataset_id=None, config_id=None, metric_k=None, check_name=None, severity=None,
        query=None, limit=100, offset=0,
    ):
        """Return a page of result summaries, with optional domain and issue filters."""
        if limit < 1 or offset < 0:
            raise ValueError("limit must be positive and offset nonnegative")
        if domain != "solar" and (material_class is not None or architecture is not None):
            raise ValueError("material_class and architecture apply to solar")
        if domain != "rag" and any(value is not None for value in (dataset_id, config_id, metric_k)):
            raise ValueError("dataset_id, config_id and metric_k apply to rag")
        clauses = ["r.domain = ?", "p.pdf_dir = ?", "r.table_name = 'results'"]
        params = [domain, str(pdf_dir.resolve())]
        if publication_id is not None:
            clauses.append("r.publication_id = ?")
            params.append(publication_id)
        if query and query.strip():
            self._db.create_function("casefold", 1, str.casefold, deterministic=True)
            clauses.append("""
                (instr(casefold(r.publication_id), ?) > 0
                 OR instr(casefold(COALESCE(CAST(json_extract(p.fields, '$.title') AS TEXT), '')), ?) > 0
                 OR instr(casefold(COALESCE(CAST(json_extract(r.fields, '$.metric_name') AS TEXT), '')), ?) > 0)
            """)
            params.extend([query.strip().casefold()] * 3)
        for field, value in (
            ("metric_name", metric), ("extraction_status", extraction_status),
            ("dataset_id", dataset_id), ("config_id", config_id), ("metric_k", metric_k),
        ):
            if value is not None:
                clauses.append("CAST(json_extract(r.fields, ?) AS TEXT) = ?")
                params.extend((f"$.{field}", str(value)))
        if material_class is not None:
            clauses.append("""
                EXISTS (SELECT 1 FROM records m
                        WHERE m.domain=r.domain AND m.pdf_dir=r.pdf_dir AND m.publication_id=r.publication_id
                          AND m.table_name='materials'
                          AND m.record_id=COALESCE(NULLIF(json_extract(r.fields, '$.material_id'), ''),
                              (SELECT json_extract(d.fields, '$.absorber_material_id') FROM records d
                               WHERE d.domain=r.domain AND d.pdf_dir=r.pdf_dir AND d.publication_id=r.publication_id
                                 AND d.table_name='devices'
                                 AND d.record_id=json_extract(r.fields, '$.device_id')))
                          AND json_extract(m.fields, '$.material_class')=?)
            """)
            params.append(material_class)
        if architecture is not None:
            clauses.append("""
                EXISTS (SELECT 1 FROM records d
                        WHERE d.domain=r.domain AND d.pdf_dir=r.pdf_dir AND d.publication_id=r.publication_id
                          AND d.table_name='devices'
                          AND d.record_id=json_extract(r.fields, '$.device_id')
                          AND json_extract(d.fields, '$.architecture')=?)
            """)
            params.append(architecture)
        issue_match = """
            SELECT 1 FROM issue_records ir JOIN issues i USING (domain, pdf_dir, publication_id, issue_id)
            WHERE ir.domain=r.domain AND ir.pdf_dir=r.pdf_dir AND ir.publication_id=r.publication_id
              AND ir.table_name=r.table_name AND ir.record_id=r.record_id
        """
        if has_issues is not None:
            prefix = "EXISTS" if has_issues else "NOT EXISTS"
            clauses.append(f"{prefix} ({issue_match})")
        if check_name is not None or severity is not None:
            for column, value in (("check_name", check_name), ("severity", severity)):
                if value is not None:
                    issue_match += f" AND i.{column} = ?"
                    params.append(value)
            clauses.append(f"EXISTS ({issue_match})")
        where = " AND ".join(clauses)
        rows = self._db.execute(
            f"""SELECT r.publication_id, r.record_id, r.fields, r.field_status FROM records r
                JOIN publications p USING (domain, pdf_dir, publication_id) WHERE {where}
                ORDER BY r.publication_id, r.record_id LIMIT ? OFFSET ?""",
            (*params, limit, offset),
        )
        return [
            {**dict(row), "fields": json.loads(row["fields"]),
             "field_status": json.loads(row["field_status"])}
            for row in rows
        ]

    def result_filter_options(self, domain: str, pdf_dir: Path, *, publication_id=None):
        """Return distinct filter values; RAG entity identifiers are scoped to a publication."""
        fields = {"metric_name": "results"}
        if domain == "solar":
            fields.update(material_class="materials", architecture="devices")
        if domain == "rag":
            fields["metric_k"] = "results"
            if publication_id is not None:
                fields.update(dataset_id="datasets", config_id="configurations")
        query = """
            SELECT DISTINCT CAST(json_extract(fields, ?) AS TEXT) AS value
            FROM records WHERE domain=? AND pdf_dir=? AND table_name=?
        """
        corpus = (domain, str(pdf_dir.resolve()))
        options = {}
        for field, table in fields.items():
            args = (f"$.{field}", *corpus, table)
            sql = query
            if publication_id is not None:
                sql += " AND publication_id=?"
                args = (*args, publication_id)
            options[field] = [
                row["value"] for row in self._db.execute(sql + " ORDER BY value", args)
                if row["value"] not in (None, "")
            ]
        return options

    def _publication_key(self, domain, publication_id, pdf_dir):
        if pdf_dir is not None:
            return domain, str(Path(pdf_dir).resolve()), publication_id
        rows = self._db.execute(
            "SELECT pdf_dir FROM publications WHERE domain=? AND publication_id=? LIMIT 2",
            (domain, publication_id),
        ).fetchall()
        if len(rows) > 1:
            raise ValueError(f"{domain}/{publication_id} exists in multiple corpora; specify pdf_dir")
        return domain, rows[0]["pdf_dir"] if rows else None, publication_id

    def get_card(self, domain: str, publication_id: str, result_id: str, *, pdf_dir=None):
        """Return a result, source boxes, linked entities and issues, or None."""
        with self.snapshot():
            key = self._publication_key(domain, publication_id, pdf_dir)
            row = self._db.execute(
                """SELECT r.fields, r.field_status, p.pdf_path, p.pdf_sha256, p.pages, p.fields AS publication_fields
                   FROM records r JOIN publications p USING (domain, pdf_dir, publication_id)
                   WHERE r.domain=? AND r.pdf_dir=? AND r.publication_id=?
                     AND r.table_name='results' AND r.record_id=?""",
                (*key, result_id),
            ).fetchone()
            if row is None:
                return None
            fields = json.loads(row["fields"])
            source_rows = self._db.execute(
                """SELECT payload FROM sources WHERE domain=? AND pdf_dir=? AND publication_id=?
                   AND table_name='results' AND record_id=? ORDER BY position""",
                (*key, result_id),
            )
            sources = [json.loads(source["payload"]) for source in source_rows]
            entities = {}
            for field, table, _ in REFERENCES[domain].get("results", ()):
                if fields.get(field) and field != "duplicate_of":
                    target = self._db.execute(
                        """SELECT fields FROM records
                           WHERE domain=? AND pdf_dir=? AND publication_id=? AND table_name=? AND record_id=?""",
                        (*key, table, fields[field]),
                    ).fetchone()
                    if target:
                        entities[field] = {"record_id": fields[field], **json.loads(target["fields"])}
            issues = self._issues_for_publication(*key, record_id=result_id)
        return {
            "domain": domain, "publication_id": publication_id, "record_id": result_id,
            "pdf_path": row["pdf_path"], "pdf_sha256": row["pdf_sha256"], "pages": json.loads(row["pages"]),
            "publication": json.loads(row["publication_fields"]), "fields": fields,
            "field_status": json.loads(row["field_status"]), "sources": sources,
            "entities": entities, "issues": issues,
        }

    def list_issues(self, domain: str, publication_id: str, *, check_name=None, severity=None, pdf_dir=None):
        """Read publication issues, including issues without result links."""
        with self.snapshot():
            issues = self._issues_for_publication(*self._publication_key(domain, publication_id, pdf_dir))
        return [issue for issue in issues
                if (check_name is None or issue["check_name"] == check_name)
                and (severity is None or issue["severity"] == severity)]

    def count_issues(self, domain: str, pdf_dir: Path) -> int:
        row = self._db.execute(
            "SELECT count(*) FROM issues WHERE domain=? AND pdf_dir=?", (domain, str(pdf_dir.resolve())),
        ).fetchone()
        return row[0]

    def _issues_for_publication(self, domain, pdf_dir, publication_id, record_id=None):
        key = (domain, pdf_dir, publication_id)
        condition = ""
        params = key
        if record_id is not None:
            condition = """AND EXISTS (SELECT 1 FROM issue_records ir
              WHERE ir.domain=i.domain AND ir.pdf_dir=i.pdf_dir AND ir.publication_id=i.publication_id
                AND ir.issue_id=i.issue_id AND ir.record_id=?)"""
            params = (*key, record_id)
        issue_rows = list(self._db.execute(
            f"""SELECT issue_id, check_name, description, severity, status, details, rule_source FROM issues i
                WHERE domain=? AND pdf_dir=? AND publication_id=? {condition} ORDER BY issue_id""",
            params,
        ))
        if not issue_rows:
            return []
        linked = defaultdict(list)
        sources = defaultdict(list)
        for row in self._db.execute(
            """SELECT issue_id, record_id FROM issue_records
               WHERE domain=? AND pdf_dir=? AND publication_id=? ORDER BY issue_id, position""", key,
        ):
            linked[row["issue_id"]].append(row["record_id"])
        for row in self._db.execute(
            """SELECT issue_id, payload FROM sources
               WHERE domain=? AND pdf_dir=? AND publication_id=? AND issue_id IS NOT NULL
               ORDER BY issue_id, position""", key,
        ):
            sources[row["issue_id"]].append(json.loads(row["payload"]))
        return [
            {**dict(row), "details": json.loads(row["details"]), "record_ids": linked[row["issue_id"]], "sources": sources[row["issue_id"]]}
            for row in issue_rows
        ]

    def export_rows(self, domain, publication_id, table, *, pdf_dir=None):
        """Read records of one publication for an export snapshot."""
        key = self._publication_key(domain, publication_id, pdf_dir)
        if table == "issues":
            yield from self._issues_for_publication(*key)
            return
        sources = defaultdict(list)
        for row in self._db.execute(
            """SELECT record_id, payload FROM sources
               WHERE domain=? AND pdf_dir=? AND publication_id=? AND table_name=? AND record_id IS NOT NULL
               ORDER BY record_id, position""",
            (*key, table),
        ):
            sources[row["record_id"]].append(json.loads(row["payload"]))
        for row in self._db.execute(
            """SELECT record_id, fields
                FROM records WHERE domain=? AND pdf_dir=? AND publication_id=? AND table_name=?
                ORDER BY record_id""",
            (*key, table),
        ):
            evidence = sources[row["record_id"]]
            yield {"record_id": row["record_id"], "fields": json.loads(row["fields"]),
                   "source": evidence[0] if evidence else None, "sources": evidence}
