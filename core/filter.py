"""Deterministic scope decisions over the blocks returned by the PDF parser."""

from collections.abc import Mapping
from pathlib import Path
import re
from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
import yaml

from core.models import DOMAINS_DIR, Identifier


class FilterConfigError(ValueError):
    """A domain has no filter configuration, or its configuration is invalid."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class FilterResult(_StrictModel):
    domain: Identifier
    publication_id: Identifier
    in_scope: bool | None
    reason: Identifier
    matched_criteria: list[Identifier]
    source_block_ids: list[Identifier]
    decision_status: Literal["included", "excluded", "needs_review"]

    @model_validator(mode="after")
    def check_decision(self):
        expected = {True: "included", False: "excluded", None: "needs_review"}
        if self.decision_status != expected[self.in_scope]:
            raise ValueError("decision_status must agree with in_scope")
        if self.in_scope is not None and not (self.matched_criteria and self.source_block_ids):
            raise ValueError("a final decision requires matched criteria and source blocks")
        return self


class _ManualReview(_StrictModel):
    in_scope: bool
    reason: Identifier
    source_block_ids: Annotated[list[Identifier], Field(min_length=1)]


def load_reviews(path: Path) -> dict[str, dict]:
    reviews = TypeAdapter(dict[Identifier, _ManualReview]).validate_json(path.read_bytes())
    return {publication_id: review.model_dump() for publication_id, review in reviews.items()}


def resolve_review(parsed: Mapping[str, object], decision: FilterResult, *, in_scope: bool,
                   reason: str, source_block_ids: list[str]) -> FilterResult:
    """Apply an explicit, auditable human decision to an unresolved publication."""
    if decision.decision_status != "needs_review":
        raise ValueError("Only a needs_review decision may be resolved manually")
    if (parsed.get("publication_id") != decision.publication_id
            or parsed.get("domain", decision.domain) != decision.domain):
        raise ValueError("Manual review must refer to the same publication")
    known = {block.get("block_id") for block in parsed["blocks"]}
    if not source_block_ids or any(block_id not in known for block_id in source_block_ids):
        raise ValueError("Manual review requires existing block IDs from the publication")
    return FilterResult(
        domain=decision.domain, publication_id=decision.publication_id, in_scope=in_scope,
        decision_status="included" if in_scope else "excluded", reason=reason,
        matched_criteria=[*decision.matched_criteria, "manual_review"],
        source_block_ids=list(dict.fromkeys(source_block_ids)),
    )


Patterns = Annotated[list[Identifier], Field(min_length=1)]


class _Criterion(_StrictModel):
    id: Identifier
    effect: Literal["positive", "negative"]
    required: bool = False
    reason: Identifier
    patterns: Patterns
    adjacent_methods: Annotated[list[Identifier], Field(min_length=2, max_length=2)] | None = None
    conflicts_with: list[Identifier] = Field(default_factory=list)
    # Обязательный признак «по умолчанию»: если не найден только он (и такие же), а остальные обязательные найдены
    # и отрицательных признаков нет, статья принимается с пометкой в причине. На dev Solar без этого 10 из 19
    # статей в теме уходили на ручную проверку из-за формулировок «изготовлен прибор» / «однопереходный».
    presumed: bool = False


class _FilterConfig(_StrictModel):
    domain: Identifier
    sections: dict[Identifier, Patterns]
    preferred_sections: list[Identifier]
    ignored_sections: list[Identifier]
    criteria: Annotated[list[_Criterion], Field(min_length=1)]

    @model_validator(mode="after")
    def check_config(self):
        preferred, ignored = set(self.preferred_sections), set(self.ignored_sections)
        if preferred & ignored or (preferred | ignored) - self.sections.keys():
            raise ValueError("preferred and ignored sections must be distinct, declared sections")
        positives = {c.id for c in self.criteria if c.effect == "positive"}
        if len({c.id for c in self.criteria}) != len(self.criteria):
            raise ValueError("criterion IDs must be unique")
        if not any(c.required and c.effect == "positive" for c in self.criteria):
            raise ValueError("at least one positive criterion must be required")
        for criterion in self.criteria:
            if criterion.effect == "negative" and criterion.required:
                raise ValueError("negative criteria cannot be required")
            if criterion.presumed and not (criterion.required and criterion.effect == "positive"):
                raise ValueError("only required positive criteria can be presumed")
        if all(c.presumed for c in self.criteria if c.required):
            raise ValueError("at least one required criterion must not be presumed")
            if set(criterion.conflicts_with) - positives or (
                criterion.effect == "positive" and criterion.conflicts_with
            ):
                raise ValueError("only negative criteria can declare conflicts with positives")
        return self


def _compile(patterns: list[str]) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


def load_filter(domain: str, *, domains_dir: Path = DOMAINS_DIR) -> "PublicationFilter":
    """Load the rules for one domain. The returned filter can be reused for a corpus."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", domain):
        raise FilterConfigError(f"Invalid domain name: {domain!r}")
    path = domains_dir / domain / "filter.yaml"
    try:
        config = _FilterConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        if config.domain != domain:
            raise FilterConfigError(f"Expected domain {domain!r}, got {config.domain!r}")
        return PublicationFilter(config)
    except FileNotFoundError as exc:
        raise FilterConfigError(f"No filter configuration for domain {domain!r}: {path}") from exc
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, re.error) as exc:
        raise FilterConfigError(f"Invalid filter configuration at {path}: {exc}") from exc


def _text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = normalize("NFKC", value).replace("\u00ad", "")
    value = value.translate(str.maketrans("–—−", "---"))
    value = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=[a-z])", "", value)
    return " ".join(value.split())


class PublicationFilter:
    """Classify parsed JSON mappings statelessly, without opening a PDF."""

    def __init__(self, config: _FilterConfig):
        self._config = config
        self._sections = {name: _compile(patterns) for name, patterns in config.sections.items()}
        self._criteria = [(c, _compile(c.patterns)) for c in config.criteria]
        self._adjacent_methods = {c.id: _compile(c.adjacent_methods) for c in config.criteria if c.adjacent_methods}
        self._priority = {name: i for i, name in enumerate(config.preferred_sections)}

    def _section(self, value: str) -> str:
        for name, patterns in self._sections.items():
            if any(pattern.search(value) for pattern in patterns):
                return name
        return ""

    def classify(self, parsed: Mapping[str, object]) -> FilterResult:
        """Use publication_id and blocks from the parser JSON; other keys are optional.

        Each block may provide section, kind, page, text and text_pdf. When section
        is absent, recognize headings in the parser's reading order.
        """
        publication_id = parsed["publication_id"]
        if parsed.get("domain", self._config.domain) != self._config.domain:
            raise ValueError("Parsed document domain does not match the filter")
        blocks = parsed.get("blocks", [])
        if not isinstance(blocks, list) or any(not isinstance(block, Mapping) for block in blocks):
            raise ValueError("Parsed document blocks must be a list of mappings")
        candidates = self._candidates(blocks)
        hits = {}
        for criterion, patterns in self._criteria:
            for _, block_id, texts, _ in candidates:
                if any(pattern.search(text) for text in texts for pattern in patterns):
                    hits[criterion.id] = (block_id,)
                    break
            if criterion.id not in hits and criterion.id in self._adjacent_methods:
                first, second = self._adjacent_methods[criterion.id]
                for left, right in zip(candidates, candidates[1:]):
                    if (left[3] == right[3] == "methods" and left[0][1] == right[0][1]
                            and left[0][1] != float("inf")
                            and any(first.search(text) for text in left[2])
                            and any(second.search(text) for text in right[2])):
                        hits[criterion.id] = (left[1], right[1])
                        break

        negative = [c for c, _ in self._criteria if c.effect == "negative" and c.id in hits]
        missing = [c.id for c, _ in self._criteria if c.required and c.id not in hits]
        conflict = any(set(c.conflicts_with) & hits.keys() for c in negative)
        if negative and (conflict or not missing):
            status, reason = "needs_review", "Найдены противоречивые признаки. " + " ".join(
                c.reason for c, _ in self._criteria if c.id in hits
            )
        elif negative:
            status, reason = "excluded", " ".join(c.reason for c in negative)
        elif not missing:
            status, reason = "included", " ".join(
                c.reason for c, _ in self._criteria if c.id in hits
            )
        else:
            status = "needs_review"
            reason = "Недостаточно подтверждений: " + ", ".join(missing) + "."
        return FilterResult(
            domain=self._config.domain,
            publication_id=publication_id,
            in_scope={"included": True, "excluded": False, "needs_review": None}[status],
            reason=reason,
            matched_criteria=list(hits),
            source_block_ids=list(dict.fromkeys(block_id for ids in hits.values() for block_id in ids)),
            decision_status=status,
        )

    def presumption(self, decision: FilterResult) -> str | None:
        """Причина принять статью «по умолчанию», если `needs_review` вызван только отсутствием признаков с
        `presumed: true`, остальные обязательные признаки найдены и отрицательных нет; иначе None.

        Сам `classify` не меняется (неопределённость остаётся видимой); решение оформляется через
        `resolve_review` (core/adapter.py, флаг VINITI_PRESUME_SCOPE=1)."""
        if decision.decision_status != "needs_review" or not decision.source_block_ids:
            return None
        hits = set(decision.matched_criteria)
        if any(c.effect == "negative" and c.id in hits for c, _ in self._criteria):
            return None
        missing = [c for c, _ in self._criteria if c.required and c.id not in hits]
        if not missing or not all(c.presumed for c in missing):
            return None
        return ("Принято по умолчанию: тема подтверждена, противоречащих признаков нет; явно не найдены: "
                + ", ".join(c.id for c in missing) + ".")

    def _candidates(self, blocks):
        # Ambiguous or missing IDs cannot serve as auditable evidence.
        ids = [block.get("block_id") for block in blocks]
        seen, duplicates = set(), set()
        for block_id in ids:
            if isinstance(block_id, str) and block_id.strip():
                if block_id in seen:
                    duplicates.add(block_id)
                seen.add(block_id)

        candidates = []
        heading_section = ""
        for block in blocks:
            block_id = block.get("block_id")
            kind = block.get("kind")
            texts = tuple(filter(None, (_text(block.get("text")), _text(block.get("text_pdf")))))
            explicit = _text(block.get("section"))
            if kind in ("heading", "section_header", "h") or (
                isinstance(block_id, str) and re.fullmatch(r"p\d+_h\d+", block_id)
            ):
                heading_section = next(
                    (section for text in texts if (section := self._section(text))), heading_section
                )
                continue
            section = (self._section(explicit) or explicit.lower()) if explicit else heading_section
            if (
                kind in ("page_header", "page_footer", "n")
                or section in self._config.ignored_sections
                or not texts
                or not isinstance(block_id, str)
                or not block_id.strip()
                or block_id in duplicates
            ):
                continue
            page = block.get("page")
            page_order = page if type(page) is int and page > 0 else float("inf")
            priority = (self._priority.get(section, len(self._priority)), page_order)
            candidates.append((priority, block_id, texts, section))
        return sorted(candidates, key=lambda item: item[0])
