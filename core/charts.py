"""Чтение значений с графиков моделью со зрением (роль 2).

Рисунок вырезается из PDF по рамке разбора вместе с подписью; модель (KIE, Responses API, `input_image`)
возвращает значения JSON-ом. Результат сохраняется у блока рисунка в `chart_values`:

    {"series": "SLIC RAG", "x": "Topic Questions", "panel": null, "metric": "% Correct",
     "value": "92.00", "unit": "%", "printed": true}

`printed=true` — число напечатано на рисунке (переписано как есть); `false` — оценено по осям.
Значения с графиков никогда не становятся `verified`: привязка к источнику даёт им `visual_only`.

Режим задаётся переменной окружения `VINITI_CHARTS` (или аргументом `mode`):

* `off` (по умолчанию) — графики не читаются, разбор и запросы извлечения не меняются;
* `cache` — только уже прочитанные (кэш `data/cache/charts`), без запросов;
* `on` — недостающие читаются через KIE (платно, ≈0,05–1,6 кредита на рисунок).

Предварительное чтение набора (заполнить кэш, потом запускать конвейер с `VINITI_CHARTS=cache`):

    python -m core.charts data/packs/rag/dev --domain rag --set dev --mode on
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "charts"
MODES = ("off", "cache", "on")
DPI = 200
MIN_AREA = 4000.0  # pt²: мельче — значки и логотипы
MAX_VALUES = 300
# Схемы и иллюстрации без данных: не читаем, если на рисунке нет чисел в слое PDF
_NO_DATA = re.compile(r"\b(overview|architecture|pipeline|framework|illustration|schematic|diagram|workflow|"
                      r"example|prompt|template|screenshot|interface|flow ?chart|structure of|sem image|"
                      r"tem image|photograph|cross[- ]section)", re.I)

_COMMON = """Return ONLY a JSON object: {{"values": [{{"panel": str|null, "series": str|null, "x": str|null,
"metric": str|null, "value": str, "unit": str|null, "printed": bool}}]}}.
- "value" is a string: if the number is written in the image, copy it exactly and set "printed": true;
  otherwise estimate it from the axes (3 significant digits) and set "printed": false.
- "series" = legend entry / line / bar group; "x" = category or x-axis position; "panel" = panel letter if any.
- Do not include axis tick labels, figure numbers, reference numbers or values you cannot see. No explanations."""

PROMPTS = {
    "rag": """You read quantitative data from a figure of a scientific paper. The image shows the figure and its caption.
Caption text (from the PDF): {caption}

Include one entry per data value: every bar, every plotted point/marker, every number printed inside the plot
or legend, every pie/segment value.
""" + _COMMON,
    "solar": """You read device results from a figure of a solar-cell paper. The image shows the figure and its caption.
Caption text (from the PDF): {caption}

Include ONLY reported device parameters: PCE / efficiency, Voc, Jsc, FF, Jsc from EQE (integrated current),
stabilized / steady-state PCE, retained or normalized PCE after a stability test (e.g. "retains 90%" at a stated
time), certified values. Take them from legends, inset tables, annotations and clearly marked points.
Do NOT list points of J-V, EQE, spectra or time curves, histogram bins or axis values.
""" + _COMMON,
}


def mode_from_env(mode: str | None = None) -> str:
    mode = (mode or os.environ.get("VINITI_CHARTS") or "off").strip().lower()
    if mode not in MODES:
        raise ValueError(f"VINITI_CHARTS: {mode!r} not in {MODES}")
    return mode


def candidates(parsed: dict) -> list[dict]:
    """Рисунки, которые стоит читать: с меткой, не крошечные, не схемы без чисел."""
    by_id = {b["block_id"]: b for b in parsed["blocks"]}
    out = []
    for b in parsed["blocks"]:
        if b.get("kind") not in ("picture", "chart") or not b.get("label") or not b.get("bbox"):
            continue
        x0, y0, x1, y1 = b["bbox"]
        if (x1 - x0) * (y1 - y0) < MIN_AREA:
            continue
        caption = caption_text(b, by_id)
        if _NO_DATA.search(caption) and not b.get("chart_numbers"):
            continue
        out.append(b)
    return out


def caption_text(block: dict, by_id: dict) -> str:
    return " ".join((by_id[c].get("text_pdf") or by_id[c].get("text") or "")
                    for c in block.get("caption_ids", []) if c in by_id).strip()


def crop_png(pdf: Path, page: int, boxes: list[list[float]]) -> bytes:
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    with pymupdf.open(pdf) as doc:
        pg = doc[page - 1]
        rect = pymupdf.Rect(x0 - 4, y0 - 4, x1 + 4, y1 + 4) * pg.derotation_matrix & pg.rect
        return pg.get_pixmap(dpi=DPI, clip=rect).tobytes("png")


def _settings() -> dict:
    from dotenv import dotenv_values
    cfg = dotenv_values(os.environ.get("VINITI_ENV_FILE") or ROOT / ".env", interpolate=False, encoding="utf-8-sig")
    get = lambda name, default="": (os.environ.get(name, cfg.get(name)) or default).strip()  # noqa: E731
    return {"key": get("KIE_API_KEY"), "base_url": get("KIE_BASE_URL", "https://api.kie.ai/openai/v1").rstrip("/"),
            "model": get("CHART_MODEL") or get("KIE_MODEL"), "timeout": float(get("CHART_TIMEOUT", "300"))}


Reader = Callable[[bytes, str], dict]  # (png, prompt) -> {"values": [...], "usage": {...}}


def kie_reader() -> tuple[Reader, str]:
    """Чтение через KIE Responses API (как core/llm.py: stream=False, разбор «сырого» JSON)."""
    from openai import OpenAI
    s = _settings()
    if not s["key"] or not s["model"]:
        raise RuntimeError("Задайте KIE_API_KEY и KIE_MODEL (или CHART_MODEL) в .env")
    client = OpenAI(api_key=s["key"], base_url=s["base_url"], timeout=s["timeout"], max_retries=0)

    stream = os.environ.get("KIE_STREAM", "1") != "0"

    def send(params) -> dict:
        raw = client.responses.with_raw_response.create(**params).http_response
        if stream and "text/event-stream" in raw.headers.get("content-type", ""):
            from .llm import _collect_kie_stream
            try:
                return _collect_kie_stream(raw.iter_lines())
            finally:
                raw.close()
        return raw.json()

    def read(png: bytes, prompt: str) -> dict:
        # Поток, как в core/llm.py: без него шлюз KIE обрывает долгое чтение на ≈125 с (HTTP 524), а большие
        # рисунки читаются 100+ с (RAG D008, рис. 3: 96 значений, 106 с) — без потока они молча пропадали.
        params = {"model": s["model"], "stream": stream, "input": [{"role": "user", "content": [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode()}]}]}
        if s["model"].startswith("deepseek"):
            params["reasoning"] = {"effort": "low"}
        try:
            body = send(params)
        except Exception:  # noqa: BLE001 — один повтор при сбое сети/шлюза
            body = send(params)
        if not isinstance(body, dict) or body.get("status") != "completed":
            raise RuntimeError("KIE: " + json.dumps(body, ensure_ascii=False)[:300].replace(s["key"], "[redacted]"))
        text = "".join(part.get("text", "") for item in body.get("output", []) if item.get("type") == "message"
                       for part in item.get("content", []) if part.get("type") == "output_text")
        return {"values": parse_values(text),
                "usage": {**(body.get("usage") or {}), "credits_consumed": body.get("credits_consumed")}}

    return read, s["model"]


def parse_values(text: str) -> list[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group())
    except ValueError:
        return []
    out = []
    for v in (data.get("values") or [])[:MAX_VALUES]:
        if not isinstance(v, dict) or v.get("value") in (None, ""):
            continue
        value = str(v["value"]).strip()
        if not re.search(r"\d", value):
            continue
        out.append({"panel": _s(v.get("panel")), "series": _s(v.get("series")), "x": _s(v.get("x")),
                    "metric": _s(v.get("metric")), "value": value, "unit": _s(v.get("unit")),
                    "printed": bool(v.get("printed"))})
    return out


def _s(v) -> str | None:
    return str(v).strip()[:120] if v not in (None, "") else None


def enrich(parsed: dict, pdf: Path | str | None = None, *, domain: str | None = None, mode: str | None = None,
           reader: Reader | None = None, model: str | None = None, cache_dir: Path = CACHE_DIR,
           log: Callable[[str], None] | None = None) -> dict:
    """Добавить `chart_values` рисункам. off — ничего не делает; cache — только кэш; on — читать недостающее.
    Возвращает сводку {read, cached, missing, failed, credits}."""
    mode = mode_from_env(mode)
    stats = {"mode": mode, "figures": 0, "cached": 0, "read": 0, "missing": 0, "failed": 0, "credits": 0.0}
    if mode == "off":
        return stats
    domain = domain or parsed.get("domain")
    if domain not in PROMPTS:
        return stats
    pdf = Path(pdf or parsed["pdf"])
    if reader is None and mode == "on":
        reader, model = kie_reader()
    model = model or _settings()["model"]
    by_id = {b["block_id"]: b for b in parsed["blocks"]}
    for b in candidates(parsed):
        stats["figures"] += 1
        caption = caption_text(b, by_id)
        boxes = [b["bbox"]] + [by_id[c]["bbox"] for c in b.get("caption_ids", []) if c in by_id and by_id[c].get("bbox")]
        png = crop_png(pdf, b["page"], boxes)
        prompt = PROMPTS[domain].format(caption=caption[:1500] or "(none)")
        key = hashlib.sha256(png + prompt.encode() + model.encode()).hexdigest()[:24]
        path = cache_dir / domain / f"{key}.json"
        entry = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if entry is not None:
            stats["cached"] += 1
        elif mode == "cache":
            stats["missing"] += 1
            continue
        else:
            t0 = time.time()
            try:
                got = reader(png, prompt)
            except Exception as exc:  # noqa: BLE001 — сбой одного рисунка не останавливает разбор
                stats["failed"] += 1
                b["chart_read_failed"] = type(exc).__name__  # видно в разборе и отчёте, а не молча
                message = f"{parsed.get('publication_id')} {b['block_id']}: {type(exc).__name__}: {str(exc)[:200]}"
                (log or (lambda m: print("charts:", m, file=sys.stderr)))(message)
                continue
            entry = {"model": model, "block_id": b["block_id"], "page": b["page"], "label": b.get("label"),
                     "values": got["values"], "usage": got.get("usage") or {}, "seconds": round(time.time() - t0, 1)}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(path)
            stats["read"] += 1
            stats["credits"] += float((entry["usage"] or {}).get("credits_consumed") or 0)
        values = entry["values"]
        if domain in COMPLETE_DOMAINS and len(values) >= DENSE_VALUES and os.environ.get("VINITI_CHART_COMPLETE", "1") != "0":
            values = values + _complete(png, prompt, values, model, reader, mode, cache_dir / domain, stats, log,
                                        f"{parsed.get('publication_id')} {b['block_id']}")
        if domain in PRINTED_ONLY_DOMAINS and os.environ.get("VINITI_CHART_ESTIMATES") != "1":
            # Solar: только напечатанные на рисунке числа. В эталоне нет ни одной оценки по осям, а оценки
            # нестабильны между прочтениями (D022, рис. 3: 0 и 20 отсчётов) и меняют запросы этапа results.
            values = [v for v in values if v.get("printed")]
        b["chart_values"] = values
        b["chart_read"] = {"model": entry["model"], "key": key}
    stats["credits"] = round(stats["credits"], 2)
    return stats


PRINTED_ONLY_DOMAINS = {"solar"}  # VINITI_CHART_ESTIMATES=1 — передавать и оценки по осям
DENSE_VALUES = 20  # столько значений и больше — рисунок плотный, первое чтение часто неполное
COMPLETE_DOMAINS = {"rag"}
_COMPLETE = """

Values ALREADY listed from this figure (panel | series | x | value):
{listed}

List ONLY the data values that are missing from this list: every remaining bar, every segment of a stacked bar and
its total, every point or number in any panel. Use the same JSON format. Return {{"values": []}} if nothing is missing."""


def _value_key(v: dict) -> tuple:
    return tuple(str(v.get(k) or "").strip().casefold() for k in ("panel", "series", "x", "value"))


def _complete(png, prompt, values, model, reader, mode, cache_dir, stats, log, label) -> list[dict]:
    """Второй проход «дочитать» для плотного рисунка (RAG D010, рис. 4: прочитано 43 значения из 78 —
    пропущены сегменты составных столбцов). Модели показывают уже прочитанные значения; новые добавляются без повторов."""
    listed = "\n".join(" | ".join(str(v.get(k) or "-") for k in ("panel", "series", "x", "value")) for v in values)
    full = prompt + _COMPLETE.format(listed=listed[:6000])
    key = hashlib.sha256(png + full.encode() + model.encode()).hexdigest()[:24]
    path = cache_dir / f"{key}.complete.json"
    if path.exists():
        got = json.loads(path.read_text(encoding="utf-8"))
    elif mode != "on" or reader is None:
        return []
    else:
        t0 = time.time()
        try:
            got = reader(png, full)
        except Exception as exc:  # noqa: BLE001 — сбой дочитывания не мешает первому чтению
            stats["failed"] += 1
            if log:
                log(f"{label} (дочитывание): {type(exc).__name__}: {str(exc)[:200]}")
            return []
        got = {"model": model, "values": got["values"], "usage": got.get("usage") or {},
               "seconds": round(time.time() - t0, 1)}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        stats["credits"] += float((got["usage"] or {}).get("credits_consumed") or 0)
    seen = {_value_key(v) for v in values}
    out = []
    for v in got.get("values") or []:
        k = _value_key(v)
        if k not in seen:
            seen.add(k)
            out.append({**v, "completion": True})
    stats["completed_values"] = stats.get("completed_values", 0) + len(out)
    return out


def main(argv=None) -> int:
    from .parse import load_parsed
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("--domain", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--mode", choices=MODES, default="cache")
    ap.add_argument("--pdf", action="append", help="ID статьи; можно несколько раз")
    ap.add_argument("--parsed-root", type=Path, default=ROOT / "data" / "parsed")
    args = ap.parse_args(argv)
    total = {"figures": 0, "cached": 0, "read": 0, "missing": 0, "failed": 0, "credits": 0.0}
    for pdf in sorted(args.pdf_dir.glob("*.pdf")):
        if args.pdf and pdf.stem not in args.pdf:
            continue
        parsed = load_parsed(args.domain, args.set_name, pdf.stem, args.parsed_root)
        if parsed is None:
            print(f"{pdf.stem}: нет кэша разбора, пропуск", file=sys.stderr)
            continue
        st = enrich(parsed, pdf, domain=args.domain, mode=args.mode, log=lambda m: print(m, file=sys.stderr))
        values = sum(len(b.get("chart_values", [])) for b in parsed["blocks"])
        print(f"{pdf.stem}: рисунков {st['figures']}, из кэша {st['cached']}, прочитано {st['read']}, "
              f"нет в кэше {st['missing']}, сбоев {st['failed']}, значений {values}, кредитов {st['credits']}",
              flush=True)
        for k in total:
            total[k] += st[k]
    print("ИТОГО", json.dumps({**total, "credits": round(total["credits"], 2)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
