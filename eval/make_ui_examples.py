"""Примеры подсветки для интерфейса (роль 5): по одному на каждый вид источника.

    python -m eval.make_ui_examples   ->  docs/examples/highlight_examples.json

Каждый пример: PDF, страница, размер страницы, статус и режим привязки, прямоугольники
фрагмента (`rects`), числа (`value_rects`), области блока (`region`) и те же
прямоугольники в формате streamlit-pdf-viewer (`annotations`).
"""
from __future__ import annotations

import json
from pathlib import Path

from core.batch import Grounder

CASES = [
    ("text", "Число в абзаце", "rag", "dev",
     {"publication_id": "D009", "source_page": 8, "source_fragment": "+9.5 F1", "raw_value": "9.5"}),
    ("table_cell", "Ячейка таблицы по ID ячейки (цитата подобрана автоматически)", "rag", "dev",
     {"publication_id": "D001", "source_page": 6, "source_fragment": "", "raw_value": ".204",
      "source_block_ids": "p6_t1_r4c1"}),
    ("table_locator", "Локатор Solar «Table 2, строка …»", "solar", "dev",
     {"publication_id": "D005", "source_page": 6, "source_fragment": "Table 2, строка Spiro-OMeTAD Reverse",
      "raw_value": "25.51", "source_table": "Table 2"}),
    ("figure", "Значение с графика: только рамка рисунка, нужна визуальная проверка", "rag", "dev",
     {"publication_id": "D003", "source_page": 6, "source_fragment": "Figure 6:", "raw_value": "≈59.9",
      "source_figure": "Figure 6"}),
    ("scan_ocr", "Скан: координаты строк OCR", "rag", "dev",
     {"publication_id": "D002", "source_page": 8, "source_fragment": "", "raw_value": "0.77",
      "source_table": "Table II"}),
    ("rotated_page", "Повёрнутая страница (альбомная таблица)", "solar", "test",
     {"publication_id": "P020", "source_page": 9, "source_fragment": "", "raw_value": "", "source_block_ids": "p9_t1"}),
    ("needs_review", "Неверное число: запись сохраняется с причиной", "rag", "dev",
     {"publication_id": "D001", "source_page": 6, "source_fragment": "RA-CoT .204", "raw_value": ".999"}),
]


def to_annotations(rects: list[dict], color: str) -> list[dict]:
    return [{"page": r["page"], "x": r["x0"], "y": r["y0"], "width": r["x1"] - r["x0"],
             "height": r["y1"] - r["y0"], "color": color} for r in rects]


def main() -> int:
    out, groundres = [], {}
    for name, title, domain, set_name, rec in CASES:
        key = (domain, set_name)
        if key not in groundres:
            groundres[key] = Grounder(domain, set_name)
        gr = groundres[key]
        pdf = gr.pdf_dir / f"{rec['publication_id']}.pdf"
        if not pdf.exists():
            print(f"пропуск {name}: нет {pdf}")
            continue
        r = gr.ground_record(rec)
        g = r["_ground"]
        if name == "rotated_page":  # без числа: подсвечиваем область таблицы
            parsed = gr.parsed(rec["publication_id"])
            t = next(b for b in parsed["blocks"] if b["block_id"] == "p9_t1")
            g = {"status": "region_only", "mode": "table",
                 "region": {"page": 9, "x0": t["bbox"][0], "y0": t["bbox"][1], "x1": t["bbox"][2], "y1": t["bbox"][3]},
                 "rects": [], "value_rects": []}
        page = gr.parsed(rec["publication_id"])["pages"][int(rec["source_page"]) - 1]
        ann = to_annotations(g.get("rects", []), "#EF9F27") + to_annotations(g.get("value_rects", []), "#E24B4A")
        if g.get("region"):
            ann += to_annotations([g["region"]], "#378ADD")
        out.append({
            "case": name, "title": title, "domain": domain, "set": set_name,
            "pdf": str(pdf).replace("\\", "/"), "page": int(rec["source_page"]),
            "page_size": {"width": page["width"], "height": page["height"]},
            "record": {k: v for k, v in rec.items()},
            "fragment": g.get("fragment") or rec.get("source_fragment"),
            "status": g.get("status"), "mode": g.get("mode"), "reasons": g.get("reasons", []),
            "rects": g.get("rects", []), "value_rects": g.get("value_rects", []), "region": g.get("region"),
            "annotations": ann,
        })
    for gr in groundres.values():
        gr.close()
    dst = Path("docs/examples/highlight_examples.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for e in out:
        print(f"{e['case']:14} {e['status']:13} {e['mode']:7} rects={len(e['rects'])} value={len(e['value_rects'])} "
              f"region={'да' if e['region'] else 'нет'}  {e['reasons']}")
    print("->", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
