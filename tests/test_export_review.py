import csv
import json

from cli import main
from core.contracts import Article, ArticleResult, Decision, Document, Issue, Page, Record, Review, Source
from core.store import Store


def test_d016_selects_confirmed_results_and_reports_the_other_nine(tmp_path, capsys):
    pdf = tmp_path / "D016.pdf"
    pdf.touch()
    db = tmp_path / "data.sqlite"
    output = tmp_path / "csv"
    article = Article("rag", pdf)
    document = Document(article, (Page(1, 100, 100),), ())
    verified = Source(1, "Recall 0.75", status="verified", method="native", checker_ok=True)
    uncertain = Source(1, status="needs_review", reasons=("value_not_found",), checker_ok=False)
    figure = Source(1, "Figure 3", status="visual_only", method="visual", checker_ok=True,
                    reasons=("figure_visual_only",))

    def result(index, *sources, **fields):
        return Record("results", f"R{index:02}", {"metric_name": "Recall", "raw_value": "0.75",
                                                  "extraction_status": "extracted", **fields}, sources)

    records = (
        result(1, uncertain, verified, duplicate_of="R54"),
        *(result(index, verified) for index in range(2, 54)),
        *(result(index, uncertain) for index in range(54, 61)),
        result(61, figure), result(62),
    )
    issues = (Issue("I1", "confirmed", "Confirmed pair", record_ids=("R01", "R02")),
              Issue("I2", "pending", "Pair needs review", record_ids=("R01", "R54")))
    with Store(db) as store:
        store.replace_article(ArticleResult(document, Decision(True), Review(records, issues)), "v", "pipeline")

    assert main(["export", "rag", str(tmp_path), str(output), "--pdf", "D016", "--db", str(db)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["results"], report["results_for_review"]) == (53, 9)
    exclusions = {row["result_id"]: row for row in report["review"] if row["table"] == "results"}
    assert set(exclusions) == {f"R{index:02}" for index in range(54, 63)}
    assert exclusions["R54"]["sources"][0]["reasons"] == ["value_not_found"]
    assert exclusions["R61"]["sources"][0]["reasons"] == ["figure_visual_only"]
    assert exclusions["R62"]["reason"] == "source_missing"
    assert report["review"][-1]["reason"] == "linked_results_excluded"

    with (output / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["result_id"] for row in rows} == {f"R{index:02}" for index in range(1, 54)}
    assert rows[0]["source_fragment"] == "Recall 0.75" and rows[0]["duplicate_of"] == ""
    with (output / "issues.csv").open(encoding="utf-8", newline="") as handle:
        issue, = csv.DictReader(handle)
    assert issue["issue_id"] == "I1" and issue["record_ids"] == "R01;R02"

    with Store(db) as store:
        assert store.get_card("rag", "D016", "R54", pdf_dir=tmp_path)["sources"][0]["reasons"] == ["value_not_found"]
        assert store.get_card("rag", "D016", "R01", pdf_dir=tmp_path)["fields"]["duplicate_of"] == "R54"
