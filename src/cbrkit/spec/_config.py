"""The sidecar configuration of a case base and its binding to the functions of the host.

The measures and the phases of the cycle are the classes of `cbrkit.sim`, `cbrkit.adapt`, and `cbrkit.retrieve` to `cbrkit.maintain`,
serialized by their fields and the `kind` of their family,
so this module only adds what the sidecar needs beyond them.
"""

from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    RootModel,
    SerializerFunctionWrapHandler,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from .._phase import Ranking
from .._shared.canonical import canonical_json
from .._shared.files import atomic_write
from .._shared.models import check_python_only
from ..io import Source, companion
from ..limits import Limits
from ..maintain import Maintainer
from ..retain import Retainer
from ..retrieve import RETRIEVERS, Retriever
from ..reuse import Reuser
from ..revise import Reviser
from ..schema import Model, kind_of
from ..sim import Measure
from ..sim.embed import Embedder, EmbeddingCache
from ..sim.llm import LanguageModel
from ..typing import (
    CbrFunc,
    EmbeddingFunc,
    FilePath,
    Float,
    GenerationFunc,
    NumpyArray,
)

__all__ = [
    "Config",
    "Embedders",
    "Limits",
    "MeasureModel",
    "Models",
    "Provenance",
    "Providers",
    "bind",
    "build",
    "dumps",
    "providers",
    "read",
    "write",
]


class Provenance(Model):
    """Who decided on the measure at a JSON pointer of the similarity, and why.

    Args:
        source: Who took the decision.
        model: Identifier of the language model for decisions of an `llm`.
        reason: Short justification.
        element: JSON pointer of the compared element in the profile of the case base,
            such as `/attributes/price`.
        absent: Set when the element no longer occurs in the case base.
    """

    source: Literal["heuristic", "llm", "user"] = "heuristic"
    model: str | None = None
    reason: str = ""
    element: str = ""
    absent: bool = False


type ModelName = Annotated[str, Field(pattern=r"^[\w.-]+(/[\w.-]+)?:.+$")]
"""A Pydantic AI model identifier of a provider and a model, such as `openai:text-embedding-3-small`."""


class Providers(Model):
    """Models of the host by the names the measures refer to, without any secrets.

    Keys and endpoints come from the environment variables of the providers.

    Args:
        embedders: Pydantic AI embedding model of every embedder name of the measures,
            such as `openai:text-embedding-3-small` or `sentence-transformers:all-MiniLM-L6-v2`.
        models: Pydantic AI model of every language model name of the measures and adaptations,
            such as `anthropic:claude-sonnet-4-6`.
        cache: Keep the embeddings of the cases in the cache companion of the case base (`<name>.cbrkit.sqlite`),
            and those of queries only in memory, see `cbrkit.sim.embed.EmbeddingCache`.
    """

    embedders: Mapping[str, ModelName] = Field(default_factory=dict)
    models: Mapping[str, ModelName] = Field(default_factory=dict)
    cache: bool = False


_PROBLEM_PHASES = ("retrieve", "reuse", "retain", "maintain")
_PROBLEM_PHASE_TYPES = (Retriever, Reuser, Retainer, Maintainer)


class Config(Model):
    """Root of a sidecar file with every decision needed for the CBR cycle of a case base.

    Retrieve, reuse, retain and maintain inherit the problem measure unless the section supplies its own.
    Revise always supplies its own measure of solution quality.
    A `cbrkit.system.System` runs the phases.
    Its JSON Schema is `Config.model_json_schema()`,
    and `cbrkit.schema.extend(Config, ...)` gives the model of sidecars with custom kinds.

    Args:
        version: Version of the sidecar format, which cbrkit reads it by.
        schema_ref: URI of the JSON Schema that editors validate the sidecar with,
            stored as `$schema` and kept as given.
        source: How the case base is stored.
        fingerprint: Hash of the shape of the case base the decisions were last merged with.
        measure: The similarity measure of the cases, any measure of `cbrkit.sim` by its kind.
        provenance: Provenance of the measures in `measure` by their JSON pointer,
            `""` for the whole measure and for example `/attributes/price` for an attribute.
        retrieve: How cases are retrieved, any of `cbrkit.retrieve.RETRIEVERS` by its kind,
            a `cbrkit.retrieve.Retriever` of `measure` for up to ten cases by default.
        reuse: How retrieved cases are adapted, see `cbrkit.reuse.Reuser`, no reuse if None.
        revise: How solutions are repaired and assessed, see `cbrkit.revise.Reviser`,
            every solution is accepted if None.
        retain: How accepted solutions are stored, see `cbrkit.retain.Retainer`, never if None.
        maintain: How the case base is maintained outside the cycle, see `cbrkit.maintain.Maintainer`, never if None.
        limits: Bounds of what a request may cost and change.
        providers: Models of the host by the names the measures refer to.
    """

    model_config = ConfigDict(serialize_by_alias=True)

    version: Literal[2] = 2
    schema_ref: str | None = Field(
        default=None, alias="$schema", exclude_if=lambda value: value is None
    )
    source: Source
    fingerprint: str
    measure: Measure[Any, Float]
    provenance: Mapping[str, Provenance] = Field(default_factory=dict)
    retrieve: Annotated[CbrFunc[Any, Any, Any], RETRIEVERS] = Field(
        default_factory=lambda data: Retriever(measure=data["measure"], limit=10)
    )
    # unparametrized, so that JSON Schemas name the sections by their classes
    reuse: Reuser | None = None
    revise: Reviser | None = None
    retain: Retainer | None = None
    maintain: Maintainer | None = None
    limits: Limits = Limits()
    providers: Providers = Providers()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (
            self.retain is not None or self.maintain is not None
        ) and not self.source.writable:
            raise ValueError(f"Cases cannot be written to {self.source.format} files")

        if (
            isinstance(self.retrieve, Ranking)
            and (self.retrieve.limit or 0) > self.limits.max_limit
        ):
            raise ValueError("The limit exceeds the maximal limit")

        return self

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """Only in a sidecar can a phase omit the problem measure."""
        result = handler(schema)
        fields = handler.resolve_ref_schema(result)["properties"]

        # Restrict inheritance to these sections, leaving nested retrievers unchanged.
        for name in ("retrieve", "reuse", "maintain"):
            union = "oneOf" if name == "retrieve" else "anyOf"
            section = handler.resolve_ref_schema(fields[name])
            choices = list(section[union])

            for index, choice in enumerate(choices):
                phase = handler.resolve_ref_schema(choice)
                required = phase.get("required", ())

                if "measure" not in required:
                    continue

                if name == "retrieve" and (
                    phase["properties"]["kind"]["const"] != kind_of(Retriever)
                ):
                    continue

                keys = [key for key in required if key != "measure"]

                if name == "retrieve":
                    keys.append("kind")

                choices[index] = {**phase, "required": keys}

            fields[name] = {**fields[name], union: choices}
            fields[name].pop("$ref", None)

        return result

    @field_validator(*_PROBLEM_PHASES, mode="before")
    @classmethod
    def _inherit(cls, section: Any, info: ValidationInfo) -> Any:
        if (
            isinstance(section, Mapping)
            and "measure" not in section
            and "measure" in info.data
            and (
                info.field_name != "retrieve"
                or section.get("kind") == kind_of(Retriever)
            )
        ):
            return {**section, "measure": info.data["measure"]}

        return section

    @field_serializer(*_PROBLEM_PHASES, mode="wrap")
    def _overrides(self, section: Any, serialize: SerializerFunctionWrapHandler):
        # A return annotation would replace each phase's serialization schema.
        data: dict[str, Any] | None = serialize(section)

        if (
            data is not None
            and isinstance(section, _PROBLEM_PHASE_TYPES)
            and (
                not isinstance(section, Retriever)
                or data.get("kind") == kind_of(Retriever)
            )
            and section.measure is self.measure
        ):
            data.pop("measure", None)

        return data

    def with_measure(self, measure: Measure[Any, Float]) -> Self:
        """Replace the shared measure and keep overrides, even those equal to it.

        In Python a phase inherits by sharing the same measure instance.
        In a sidecar it inherits by omitting the measure.
        """
        updates = {
            name: replace(phase, measure=measure)
            for name in _PROBLEM_PHASES
            if isinstance(phase := getattr(self, name), _PROBLEM_PHASE_TYPES)
            and phase.measure is self.measure
        }

        return self.model_copy(update={"measure": measure, **updates})


def dumps(config: Config) -> str:
    """Serializes a configuration deterministically with sorted keys."""
    return canonical_json(config.model_dump(mode="json"), indent=2).decode() + "\n"


def read(path: FilePath, model: type[Config] = Config) -> Config:
    """Reads a sidecar file.

    Args:
        path: Path of the sidecar.
        model: The configuration model, such as one extended by custom kinds with `cbrkit.schema.extend`.

    Raises:
        pydantic.ValidationError: If the sidecar is invalid, such as one of another version of cbrkit,
            with a note on writing it again.
    """
    try:
        return model.model_validate_json(Path(path).read_bytes())
    except ValidationError as error:
        error.add_note(
            f"{path} is no valid specification, such as one of another version of cbrkit, "
            "delete it and infer it again, such as with `cbrkit infer <casebase>`"
        )
        raise


def write(path: FilePath, config: Config) -> None:
    """Writes a sidecar file atomically."""
    atomic_write(Path(path), dumps(config))


type Embedders = Mapping[str, EmbeddingFunc[str, Any]]
"""Embedding functions of the host by the names that `cbrkit.sim.embed.Embedder` refers to."""

type Models = Mapping[str, GenerationFunc]
"""Language models of the host by the names that `cbrkit.sim.llm.LanguageModel` refers to."""


class MeasureModel(RootModel[Measure[Any, Any]]):
    """Any similarity measure, serialized by its kind if it is one of `cbrkit.sim.MEASURES`."""


def _check_bindings(value: object) -> None:
    """Refuses custom Python values that rebinding the configuration would drop."""
    children: Iterable[object]

    if isinstance(value, BaseModel):
        children = (getattr(value, name) for name in type(value).model_fields)
    elif is_dataclass(value) and not isinstance(value, type):
        omitted = check_python_only(value)
        children = (
            getattr(value, f.name) for f in fields(value) if f.name not in omitted
        )
    elif isinstance(value, Mapping):
        children = value.values()
    elif isinstance(value, list | tuple | set | frozenset):
        children = value
    else:
        return

    for child in children:
        _check_bindings(child)


def _bind[M: BaseModel](model: M, embedders: Embedders, models: Models) -> M:
    """Validates a model again with the embedders and language models of the host, which every name it refers to needs.

    Raises:
        cbrkit.errors.Unbound: If an embedder or language model is bound to no function.
        ValueError: If a field that only Python code sets, such as a `partition`, holds a custom value that validating again would drop.
    """
    _check_bindings(model)
    context = {Embedder: embedders, LanguageModel: models}

    return type(model).model_validate(model.model_dump(), context=context)


def providers(
    config: Config,
    embedders: Embedders | None = None,
    models: Models | None = None,
    *,
    casebase: FilePath | None = None,
) -> tuple[Embedders, Models]:
    """The functions of the host completed by the providers section for the names that the host passes no function for.

    Embedders are bound to `cbrkit.sim.embed.PydanticAI`, cached next to the case base if `cache` is set,
    and language models to `cbrkit.sim.llm.PydanticAI`, which needs the `pydantic-ai` extra
    and takes the keys from the environment variables of the providers,
    so only a host that trusts the sidecar uses it.
    Pass the result to `bind` or `cbrkit.system.System`.

    Args:
        config: The configuration.
        embedders: Embedding functions of the host by name, which take precedence over the providers section.
        models: Language models of the host by name, which take precedence over the providers section.
        casebase: Path of the case base, next to which the providers cache the embeddings.

    Raises:
        AttributeError: If a name needs Pydantic AI but the `pydantic-ai` extra is missing.
    """
    bound_embedders: dict[str, EmbeddingFunc[str, Any]] = dict(embedders or {})
    bound_models: dict[str, GenerationFunc] = dict(models or {})

    for name, model in config.providers.embedders.items():
        if name in bound_embedders:
            continue

        from pydantic_ai import embeddings

        from ..sim.embed import PydanticAI as PydanticAIEmbedder

        func: EmbeddingFunc[str, NumpyArray] = PydanticAIEmbedder(
            embeddings.Embedder(model)
        )

        if config.providers.cache and casebase is not None:
            from ..sim.embed import SQLiteStore

            func = EmbeddingCache(
                embedder=func, store=SQLiteStore(companion(casebase, "cache"), model)
            )

        bound_embedders[name] = func

    for name, model in config.providers.models.items():
        if name not in bound_models:
            from ..sim.llm import PydanticAI

            bound_models[name] = PydanticAI(model)

    return bound_embedders, bound_models


def bind(
    config: Config, embedders: Embedders | None = None, models: Models | None = None
) -> Config:
    """Returns a configuration whose embedders and language models are bound to functions.

    Every name that the configuration refers to must be bound by the arguments,
    also one bound before, so a missing provider fails here instead of in the middle of a request.
    Complete the functions of the host by the providers section with `providers` first.

    Args:
        config: The configuration.
        embedders: Embedding functions referenced by `cbrkit.sim.embed.Embedder` names.
            Wrap them in `cbrkit.sim.embed.EmbeddingCache` to embed every text only once.
        models: Language models referenced by `cbrkit.sim.llm.LanguageModel` names.

    Raises:
        cbrkit.errors.Unbound: If an embedder or language model of the configuration is bound to no function.

    Examples:
        >>> from cbrkit.sim import AttributeValue
        >>> from cbrkit.sim.embed import Cosine, Embedder, Embedding
        >>> measure = AttributeValue(attributes={"text": Embedding(embedder=Embedder("e"), metric=Cosine())})
        >>> config = Config(source=Source(format="json"), fingerprint="", measure=measure)
        >>> bind(config, {"e": print}).measure.attributes["text"].embedder.func is print
        True
    """
    return _bind(config, embedders or {}, models or {})


def build(measure: Measure[Any, Any], embedders: Embedders) -> Measure[Any, Float]:
    """A measure with the embedders of the host bound, see `bind`."""
    return _bind(MeasureModel(measure), embedders, {}).root
