"""Load domain schemas and validate extracted records within their publications."""

from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    WithJsonSchema,
    create_model,
    model_validator,
)
import yaml


DOMAINS_DIR = Path(__file__).resolve().parents[1] / "domains"
Identifier = Annotated[str, StringConstraints(pattern=r"\S")]
Token = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]
FIELD_TYPES = {
    "id": Identifier,
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
}


class SchemaError(ValueError):
    """The selected domain schema is missing or invalid."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ValidationEvidence(_StrictModel):
    metric_canonical: str | None = None
    metric_definition_kind: Literal["text", "header"] | None = None
    metric_definition_text: str | None = None
    tokenizer: str | None = None
    query_set_id: str | None = None
    relevance_definition: str | None = None
    scale: Literal["fraction", "percent"] | None = None
    scale_evidence_kind: Literal["text", "header"] | None = None
    scale_evidence_text: str | None = None


class Provenance(_StrictModel):
    """Internal evidence for a record, separate from the CSV columns."""

    source_block_ids: list[Identifier] = Field(default_factory=list)
    context: list[Identifier] = Field(default_factory=list)
    source_fragment: str | None = None
    source_page: Annotated[int, Field(ge=1)] | None = None
    source_table: str | None = None
    source_figure: str | None = None
    raw_value: str | None = None
    raw_unit: str | None = None
    missing_reason: Literal["not_reported"] | None = None
    grounding_status: Annotated[
        Literal["verified", "visual_only", "needs_review"],
        WithJsonSchema({"enum": ["verified", "needs_review"], "type": "string"}),
    ] | None = None
    result_origin: Literal["primary", "cited"] | None = None
    validation: ValidationEvidence | None = None


class _Record(_StrictModel):
    provenance: Provenance | None = None


class ReferenceSpec(_StrictModel):
    entity: Token
    many: bool = False
    separator: Annotated[str, StringConstraints(min_length=1)] | None = None

    @model_validator(mode="after")
    def check_separator(self):
        if self.separator is not None and not self.many:
            raise ValueError("separator requires a multiple reference")
        return self


class FieldSpec(_StrictModel):
    type: Literal["id", "string", "integer", "number", "boolean"]
    required: bool
    nullable: bool
    csv_name: Identifier | None = None
    internal: bool = False
    enum: Annotated[list[str], Field(min_length=1)] | None = None
    reference: ReferenceSpec | None = None
    description: str | None = None

    @model_validator(mode="after")
    def check_type_options(self):
        if self.enum is not None and (
            self.type != "string" or len(set(self.enum)) != len(self.enum)
        ):
            raise ValueError("enum requires a string field and distinct values")
        if self.reference is not None and self.type != "id":
            raise ValueError("reference requires an id field")
        if self.internal and self.csv_name is not None:
            raise ValueError("an internal field cannot have a CSV name")
        return self


class EntitySpec(_StrictModel):
    csv_file: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+\.csv$")]
    id_field: Token
    fields: dict[Token, FieldSpec]

    def csv_fields(self) -> dict[str, str]:
        return {name: spec.csv_name or name for name, spec in self.fields.items() if not spec.internal}

    def csv_columns(self) -> tuple[str, ...]:
        """Return official CSV names in declaration order."""
        return tuple(self.csv_fields().values())


class DomainSchema(_StrictModel):
    domain: str
    publication_entity: Token
    entities: dict[Token, EntitySpec]

    @model_validator(mode="after")
    def check_entities(self):
        publication = self.entities.get(self.publication_entity)
        if publication is None or publication.id_field != "publication_id":
            raise ValueError("publication_entity must use publication_id as its ID")
        csv_files = {entity.csv_file for entity in self.entities.values()}
        if len(csv_files) != len(self.entities):
            raise ValueError("CSV filenames must be unique")
        for name, entity in self.entities.items():
            for key in {"publication_id", entity.id_field}:
                spec = entity.fields.get(key)
                if (
                    spec is None
                    or spec.type != "id"
                    or not spec.required
                    or spec.nullable
                    or spec.internal
                    or spec.reference is not None
                ):
                    raise ValueError(f"{name}.{key} must be a required, non-null ID")
            columns = entity.csv_columns()
            if len(set(columns)) != len(columns):
                raise ValueError(f"{name} has duplicate CSV columns")
            for field, spec in entity.fields.items():
                if field in _Record.model_fields or hasattr(_Record, field):
                    raise ValueError(f"{name}.{field} is a reserved field name")
                if spec.reference and spec.reference.entity not in self.entities:
                    raise ValueError(f"{name}.{field} refers to an unknown entity")
        return self


def validate_schema(config: object) -> DomainSchema:
    """Validate a decoded YAML configuration and its entity declarations."""
    try:
        return DomainSchema.model_validate(config)
    except ValidationError as exc:
        raise SchemaError(f"Invalid schema configuration: {exc}") from exc


class _SchemaLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # SafeLoader otherwise silently keeps the last of duplicate field names.
        self.flatten_mapping(node)
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise yaml.constructor.ConstructorError(
                None, None, "duplicate mapping key", node.start_mark
            )
        return mapping


def load_schema(domain: str, *, domains_dir: Path = DOMAINS_DIR) -> DomainSchema:
    """Load and validate `<domains_dir>/<domain>/schema.yaml`."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", domain):
        raise SchemaError(f"Invalid domain name: {domain!r}")
    path = domains_dir / domain / "schema.yaml"
    try:
        config = yaml.load(path.read_text(encoding="utf-8"), Loader=_SchemaLoader)
    except FileNotFoundError as exc:
        raise SchemaError(f"Unknown domain {domain!r}: no schema at {path}") from exc
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SchemaError(f"Cannot read schema for {domain!r}: {exc}") from exc
    schema = validate_schema(config)
    if schema.domain != domain:
        raise SchemaError(f"Expected domain {domain!r}, got {schema.domain!r}")
    return schema


def _split_reference(value: object, *, separator: str) -> object:
    if isinstance(value, str):
        return [part.strip() for part in value.split(separator)]
    return value


def create_models(schema: DomainSchema) -> dict[str, type[BaseModel]]:
    """Generate one strict Pydantic model per YAML entity."""
    models = {}
    for name, entity in schema.entities.items():
        fields = {}
        for field, spec in entity.fields.items():
            annotation = FIELD_TYPES[spec.type]
            if spec.enum is not None:
                annotation = Literal[tuple(spec.enum)]
            if spec.reference and spec.reference.many:
                annotation = list[Identifier]
                if spec.reference.separator is not None:
                    annotation = Annotated[
                        annotation,
                        BeforeValidator(
                            partial(_split_reference, separator=spec.reference.separator),
                            json_schema_input_type=str | list[Identifier],
                        ),
                    ]
            if spec.nullable:
                annotation = annotation | None
            if spec.required:
                definition = Field(description=spec.description)
            else:
                # Omission is independent of nullability. model_fields_set tracks it.
                definition = Field(default_factory=lambda: None, description=spec.description)
            fields[field] = (annotation, definition)
        models[name] = create_model(name, __base__=_Record, **fields)
    return models


class DomainModels:
    """Validate typed JSON records and resolve IDs scoped to this domain."""

    def __init__(self, domain: str, *, domains_dir: Path = DOMAINS_DIR):
        self.schema = load_schema(domain, domains_dir=domains_dir)
        self.models = create_models(self.schema)

    def json_schema(self, entity: str) -> dict:
        return self.models[entity].model_json_schema()

    def validate_record(
        self, entity: str, data: Mapping[str, object] | str | bytes
    ) -> BaseModel:
        """Accept a decoded JSON object or JSON text, without CSV type coercion."""
        model = self.models[entity]
        if isinstance(data, (str, bytes)):
            return model.model_validate_json(data)
        return model.model_validate(data)

    def validate_records(
        self, data: Mapping[str, Iterable[Mapping[str, object]]]
    ) -> dict[str, list[BaseModel]]:
        """Validate a complete batch, including publication and entity references."""
        records = {
            entity: [self.validate_record(entity, row) for row in rows]
            for entity, rows in data.items()
        }
        ids: dict[str, set[tuple[str, str, str]]] = {
            entity: set() for entity in self.schema.entities
        }
        domain = self.schema.domain
        for entity, rows in records.items():
            id_field = self.schema.entities[entity].id_field
            for row in rows:
                key = (domain, row.publication_id, getattr(row, id_field))
                if key in ids[entity]:
                    raise ValueError(f"Duplicate {entity} ID: {key!r}")
                ids[entity].add(key)

        publication_entity = self.schema.publication_entity
        for entity, rows in records.items():
            entity_spec = self.schema.entities[entity]
            references = [
                (field, spec.reference)
                for field, spec in entity_spec.fields.items()
                if spec.reference is not None
            ]
            for row in rows:
                pub = row.publication_id
                if (domain, pub, pub) not in ids[publication_entity]:
                    raise ValueError(f"{entity} refers to missing publication {pub!r}")
                for field, ref in references:
                    value = getattr(row, field)
                    if value is None:
                        continue
                    targets = value if ref.many else (value,)
                    for target_id in targets:
                        if (domain, pub, target_id) not in ids[ref.entity]:
                            raise ValueError(
                                f"{entity}.{field} in {pub!r} refers to missing "
                                f"{ref.entity} ID {target_id!r}"
                            )
        return records
