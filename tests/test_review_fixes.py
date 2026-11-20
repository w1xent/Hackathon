"""Регрессионные тесты по замечаниям ревью ветки main-maksim."""
import pymupdf
import pytest

from core import tesseract
from core.ground import PdfDoc, ground
from core.quote import suggest_fragment


def _pdf(tmp_path, lines: list[str], name="synthetic.pdf"):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for text in lines:
        page.insert_text((72, y), text, fontsize=11)
        y += 18
    path = tmp_path / name
    doc.save(path)
    return path


# ---------------------------------------------------------------- 1. пустой результат RapidOCR

@pytest.mark.skipif(not tesseract.available(), reason="Tesseract не установлен")
@pytest.mark.parametrize("ocr_pages", [None, {9: {"width": 595, "height": 842, "words": []}}],
                         ids=["ocr_not_run", "rapidocr_empty_page"])
def test_scan_with_empty_rapidocr_uses_tesseract(rag_dev, ocr_pages):
    """Страница-скан без слов RapidOCR не должна выходить с no_text_layer до вызова Tesseract."""
    doc = PdfDoc(rag_dev / "D002.pdf", ocr_pages)
    r = ground(doc, 9, "0.70\nfor correctness", "0.70")
    assert "no_text_layer" not in r.reasons
    assert r.status == "verified" and r.engine == "tesseract" and r.checker_ok is True
    assert r.bbox_source == "tesseract_words" and r.bbox_precision == "word"
    s = suggest_fragment(doc, 9, "0.70")
    assert s["status"] == "ok" and s["checker_ok"] is True


def test_scan_without_any_ocr_is_still_no_text_layer(rag_dev, monkeypatch):
    monkeypatch.setattr(tesseract, "available", lambda: False)
    r = ground(PdfDoc(rag_dev / "D002.pdf"), 9, "0.70 for correctness", "0.70")
    assert r.reasons == ["no_text_layer"] and r.status == "needs_review"


# ---------------------------------------------------------------- 2. номер рисунка/таблицы — не значение

def test_figure_number_is_not_a_measured_value(rag_dev):
    r = ground(PdfDoc(rag_dev / "D003.pdf"), 6, "Figure 6:", "6", kind="figure")
    assert r.status == "visual_only" and r.value_in_fragment is False


@pytest.mark.parametrize("frag,raw,kind", [
    ("Figure 2:", "2", "figure"), ("Fig. 3a", "3", None), ("Table 4.", "4", "table"), ("TABLE II", "2", "table"),
])
def test_caption_label_numbers_never_verified(tmp_path, frag, raw, kind):
    path = _pdf(tmp_path, [f"{frag} Device characteristics under illumination"])
    r = ground(PdfDoc(path), 1, frag, raw, kind=kind)
    assert r.status != "verified"


def test_measurement_written_in_caption_is_verified(tmp_path):
    path = _pdf(tmp_path, ["Figure 2: J-V curve of the champion device with PCE of 21.3% under AM1.5G."])
    r = ground(PdfDoc(path), 1, "Figure 2: J-V curve of the champion device with PCE of 21.3%", "21.3", kind="figure")
    assert r.status == "verified" and r.value_in_fragment


def test_suggest_fragment_skips_label_number(tmp_path):
    path = _pdf(tmp_path, ["Figure 6: Stability test.", "The device retained 6 % after aging."])
    s = suggest_fragment(PdfDoc(path), 1, "6")
    assert s["status"] == "ok" and not s["fragment"].lower().startswith("figure")


# ---------------------------------------------------------------- 3. нормализация чекера Solar

def test_solar_checker_rejects_superscript_quote(tmp_path):
    """В PDF «R² of 0.88». Чекер Solar (без NFKC) не найдёт «R2 of 0.88» — не verified."""
    path = _pdf(tmp_path, ["The linear fit gives R² of 0.88 for all devices."])
    doc = PdfDoc(path, checker="alnum")
    r = ground(doc, 1, "R2 of 0.88", "0.88")
    assert r.checker_ok is False and r.status == "needs_review" and "checker_mismatch" in r.reasons
    s = suggest_fragment(doc, 1, "0.88")  # подобранная цитата — дословная, чекер её засчитает
    assert s["status"] == "ok" and doc.checker_engines(1, s["fragment"])


def test_alnum_norm_is_identical_to_solar_checker():
    import importlib.util
    from pathlib import Path

    from core.textnorm import alnum_checker_norm
    path = Path(__file__).resolve().parents[1] / "data" / "packs" / "solar" / "tools" / "check_submission.py"
    if not path.exists():
        pytest.skip("нет чекера Solar")
    spec = importlib.util.spec_from_file_location("solar_ck", path)
    ck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ck)
    for s in ["R² of 0.88", "ﬁll factor ﬂ ﬀ", "−0.5 V – 1", "cm⁻²", "Å µm", "Ｆullwidth", "2.45 ± 0.39 (3.85)",
              "Jsc = 24.89 mA/cm 2", "η = 21.3%", "Voc (V)\nFF (%)"]:
        assert alnum_checker_norm(s) == ck.norm(s), s
