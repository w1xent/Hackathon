import pytest

from core.textnorm import main_number, norm_text, number_regex, number_variants, to_float


def test_norm_text_hyphen_ligature_spaces():
    assert norm_text("retrie-\nval  aug­mented ﬁle") == "retrieval augmented file"
    assert norm_text("retrie-\nval", join_hyphens=False) == "retrie- val"


@pytest.mark.parametrize("raw,expected", [
    ("≈53.4", "53.4"), ("~0.0000", "0.0000"), ("≤0.26", "0.26"), ("around US$30", "30"),
    ("3.91%", "3.91"), (".204", ".204"), ("−0.038", "−0.038"), ("+9.5 F1", "+9.5"),
])
def test_main_number(raw, expected):
    assert main_number(raw) == expected


def test_variants_decimal_comma_minus_leading_zero():
    v = number_variants("−0.038")
    assert {"-0.038", "−0.038", "-.038", "−0,038"} <= v
    assert {"0.204", ".204"} <= number_variants(".204")
    assert "12345" in number_variants("12,345")


@pytest.mark.parametrize("text,ok", [
    ("EM .318 F1", True), ("value 0.318.", True), ("0,318", True),
    ("10.318", False), ("0.3180", False), ("0.31", False), ("1.318", False), ("−.318", False), ("0.2-.318", True),
])
def test_number_regex_whole_number(text, ok):
    assert bool(number_regex(".318").search(text)) is ok


@pytest.mark.parametrize("tok,val", [("−8.80", -8.8), ("1,467.53", 1467.53), ("0,5", 0.5), (".204", 0.204)])
def test_to_float(tok, val):
    assert to_float(tok) == pytest.approx(val)
