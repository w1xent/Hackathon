"""Пилот: чтение значений с графиков моделью со зрением (KIE, Responses API, input_image).

Рисунок вырезается из PDF по рамке разбора (вместе с подписью), модель возвращает все значения
JSON-ом; затем значения сравниваются с dev-эталоном (results.csv, строки с source_figure).
Ответы кэшируются в --out: повторный запуск без новых запросов.

    python -m eval.vision_pilot --out data/runs/vision_pilot            # запросы к KIE (платно)
    python -m eval.vision_pilot --out data/runs/vision_pilot --offline  # только сравнение по кэшу
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import pymupdf

from core.parse import find_block, find_labeled, load_parsed

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-v4-1-flash"
DPI = 200

# (домен, статья, страница, подписи рисунка в эталоне)
FIGURES = [
    ("rag", "D010", 3, ["Figure 1"]),
    ("rag", "D010", 11, ["Figure 3"]),
    ("rag", "D021", 9, ["Figure 2"]),
    ("rag", "D011", 20, ["Figure 6"]),
    ("rag", "D008", 8, ["Figure 7"]),
    ("rag", "D005", 11, ["Figure 6"]),
    ("rag", "D009", 8, ["Figure 4"]),
    ("rag", "D015", 8, ["Figure 5"]),
    ("solar", "D008", 5, ["Fig. 3a"]),
    ("solar", "D018", 6, ["FIGURE 6A"]),
    ("solar", "D019", 8, ["Fig. 8a", "Fig. 8b"]),
    ("solar", "D005", 8, ["Fig. 5A", "Fig. 5B"]),
    ("solar", "D003", 6, ["FIGURE 5C", "FIGURE 5D", "FIGURE 5E"]),
]

PROMPT = """You read quantitative data from a figure of a scientific paper. The image shows the figure and its caption.
Caption text (from the PDF): {caption}

Return ONLY a JSON object: {{"values": [{{"panel": str|null, "series": str|null, "x": str|null, "metric": str|null,
"value": number, "unit": str|null, "printed": bool}}]}}.
Rules:
- One entry per data value: every bar, every plotted point/marker, every number printed inside the plot or legend
  (e.g. PCE, Voc, Jsc, FF in a J-V legend), every pie/segment value.
- "printed": true if the number is written in the image; then copy it exactly. Otherwise estimate it from the axes
  (3 significant digits) and set "printed": false.
- "series" = legend entry / line / bar group; "x" = category or x-axis position; "panel" = panel letter if any.
- Do not include axis tick labels, figure numbers, or values you cannot see. Do not explain."""


def crop_png(pdf: Path, page: int, bbox: list[float]) -> bytes:
    with pymupdf.open(pdf) as doc:
        pg = doc[page - 1]
        x0, y0, x1, y1 = bbox
        rect = pymupdf.Rect(x0 - 4, y0 - 4, x1 + 4, y1 + 4) * pg.derotation_matrix & pg.rect
        return pg.get_pixmap(dpi=DPI, clip=rect).tobytes("png")


def figure_region(parsed: dict, page: int, labels: list[str]):
    blk = next((b for lab in labels if (b := find_labeled(parsed, page, lab, "f"))), None)
    if blk is None:  # нет рамки рисунка — берём всю страницу
        return None, "", [0, 0, *(lambda p: (p["width"], p["height"]))(parsed["pages"][page - 1])]
    boxes = [blk["bbox"]]
    caption = ""
    for cid in blk.get("caption_ids", []):
        cap = find_block(parsed, cid)
        if cap:
            boxes.append(cap["bbox"])
            caption += " " + (cap.get("text_pdf") or cap.get("text") or "")
    union = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    return blk["block_id"], caption.strip(), union


def ask(client, image: bytes, caption: str) -> tuple[dict, dict, float]:
    t0 = time.time()
    # Как в core/llm.py: без stream=False KIE отдаёт поток, и SDK возвращает строку вместо объекта.
    body = client.responses.with_raw_response.create(
        model=MODEL, stream=False, reasoning={"effort": "low"},
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": PROMPT.format(caption=caption[:1500] or "(none)")},
            {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(image).decode()},
        ]}],
    ).http_response.json()
    if not isinstance(body, dict) or body.get("status") != "completed":
        raise RuntimeError(f"KIE: {json.dumps(body, ensure_ascii=False)[:300]}")
    text = "".join(part.get("text", "") for item in body.get("output", []) if item.get("type") == "message"
                   for part in item.get("content", []) if part.get("type") == "output_text")
    m = re.search(r"\{.*\}", text, re.S)
    data = json.loads(m.group()) if m else {"values": [], "raw": text[:2000]}
    usage = {**(body.get("usage") or {}), "credits_consumed": body.get("credits_consumed")}
    return data, usage, round(time.time() - t0, 1)


def num(v) -> float | None:
    m = re.search(r"[-+−]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(v or "").replace("−", "-").replace(",", ""))
    return float(m.group()) if m else None


def gold_values(domain: str, pid: str, page: int, labels: list[str]) -> list[dict]:
    with open(ROOT / f"data/packs/{domain}/dev_gold/results.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["publication_id"] == pid and r["source_page"] == str(page)
                and r["source_figure"] in labels and not r["source_table"]]
    out = []
    for r in rows:
        raw = r.get("raw_value") or r.get("metric_value")
        v = num(raw)
        if v is not None:
            out.append({"value": v, "approx": bool(re.search(r"[~≈]|approx", str(raw), re.I)), "raw": raw,
                        "metric": r["metric_name"]})
    return out


def compare(gold: list[dict], read: list[dict]) -> dict:
    vals = [g["value"] for g in gold]
    span = (max(vals) - min(vals)) if len(vals) > 1 else abs(vals[0]) if vals else 1.0
    span = span or max(abs(v) for v in vals) or 1.0
    tol_abs = 0.03 * span  # 3% размаха значений рисунка: точность чтения «на глаз»
    pred = [(num(r.get("value")), bool(r.get("printed"))) for r in read if num(r.get("value")) is not None]
    used, hits, exact, errs = set(), 0, 0, []
    for g in sorted(gold, key=lambda g: g["approx"]):  # сначала напечатанные — им нужна точность
        best = None
        for i, (p, printed) in enumerate(pred):
            if i in used:
                continue
            d = abs(p - g["value"])
            if (d <= tol_abs or d <= 0.03 * abs(g["value"])) and (best is None or d < best[1]):
                best = (i, d)
        if best:
            used.add(best[0])
            hits += 1
            errs.append(best[1] / span)
            exact += abs(pred[best[0]][0] - g["value"]) <= 1e-9 + 1e-6 * abs(g["value"])
    printed_gold = [g for g in gold if not g["approx"]]
    return {"gold": len(gold), "gold_printed": len(printed_gold), "read": len(pred), "matched": hits,
            "exact": exact, "recall": round(hits / len(gold), 3) if gold else None,
            "precision": round(len(used) / len(pred), 3) if pred else None,
            "mean_err_of_span": round(sum(errs) / len(errs), 4) if errs else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/runs/vision_pilot")
    ap.add_argument("--offline", action="store_true", help="не отправлять запросы, только кэш")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = None
    if not args.offline:
        from dotenv import dotenv_values
        from openai import OpenAI
        cfg = dotenv_values(ROOT / ".env", interpolate=False, encoding="utf-8-sig")
        client = OpenAI(api_key=cfg["KIE_API_KEY"], base_url="https://api.kie.ai/openai/v1", timeout=300)
    rows, total = [], {"gold": 0, "matched": 0, "exact": 0, "gold_printed": 0, "read": 0, "credits": 0.0, "seconds": 0.0}
    for domain, pid, page, labels in FIGURES:
        parsed = load_parsed(domain, "dev", pid)
        block_id, caption, bbox = figure_region(parsed, page, labels)
        pdf = ROOT / f"data/packs/{domain}/dev/{pid}.pdf"
        png = crop_png(pdf, page, bbox)
        key = hashlib.sha256(png + caption.encode() + PROMPT.encode() + MODEL.encode()).hexdigest()[:16]
        cache = args.out / f"{domain}_{pid}_p{page}_{key}.json"
        (args.out / f"{domain}_{pid}_p{page}.png").write_bytes(png)
        entry = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None
        if entry is not None and not entry.get("error"):
            pass  # готовый ответ из кэша
        elif client is None:
            print(f"{pid} p{page}: нет в кэше, пропуск")
            continue
        else:
            try:
                data, usage, sec = ask(client, png, caption)
                entry = {"data": data, "usage": usage, "seconds": sec}
            except Exception as exc:  # noqa: BLE001 — пилот: фиксируем ошибку и идём дальше
                entry = {"data": {"values": []}, "error": f"{type(exc).__name__}: {exc}"[:300], "usage": {}, "seconds": 0}
            cache.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
        gold = gold_values(domain, pid, page, labels)
        res = compare(gold, entry["data"].get("values", []))
        credits = float((entry.get("usage") or {}).get("credits_consumed") or 0)
        rows.append({"figure": f"{domain} {pid} p{page} {'/'.join(labels)}", "block": block_id,
                     **res, "credits": credits, "seconds": entry.get("seconds"), "error": entry.get("error")})
        for k in ("gold", "matched", "exact", "gold_printed", "read"):
            total[k] += res[k]
        total["credits"] += credits
        total["seconds"] += entry.get("seconds") or 0
    (args.out / "summary.json").write_text(json.dumps({"figures": rows, "total": total}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    print("TOTAL", json.dumps(total, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
