"""Pack 5–15 documents per call and split the reply back out by document ID."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit

from jsonschema import Draft3Validator, Draft202012Validator
from jsonschema.validators import validator_for
from referencing.jsonschema import DRAFT3, DRAFT4, DRAFT6, DRAFT7, DRAFT201909, specification_with

from mi.llm.prompt import coerce_documents, schema_version
from mi.llm.types import Document, LLMError, LLMResult, Provenance

MIN_BATCH = 5
MAX_BATCH = 15
BATCH_INSTRUCTION = (
    'Process every document independently. Return {"results": [...]} with exactly one entry '
    "per document, where `doc_id` is the document's id and `result` is that document's output."
)


class LLM(Protocol):
    def preflight(self, task: str) -> LLM:
        """Return a usable provider/route for one batch, or raise before sending documents."""
        ...

    def complete(
        self,
        task: str,
        prompt: str,
        json_schema: Mapping[str, Any],
        documents: Sequence[Document | Mapping[str, Any]] | None = None,
    ) -> LLMResult: ...


class BatchSplitError(LLMError):
    """The reply did not map one-to-one onto the batch's document IDs."""


@dataclass(frozen=True)
class BatchItem:
    doc_id: str
    data: Any
    provenance: Provenance


def pack(
    documents: Sequence[Document], min_size: int = MIN_BATCH, max_size: int = MAX_BATCH
) -> list[list[Document]]:
    """Split into the fewest batches of at most `max_size`, sized as evenly as possible.

    Every batch has at least `min_size` documents whenever there are that many in total.
    """
    if not 1 <= min_size <= max_size:
        raise ValueError("need 1 <= min_size <= max_size")
    if max_size < 2 * min_size - 1:
        raise ValueError("max_size must be >= 2 * min_size - 1 so even packing can meet min_size")
    n = len(documents)
    if n == 0:
        return []
    count = math.ceil(n / max_size)
    base, extra = divmod(n, count)
    batches, start = [], 0
    for i in range(count):
        size = base + (1 if i < extra else 0)
        batches.append(list(documents[start : start + size]))
        start += size
    return batches


def batch_schema(item_schema: Mapping[str, Any] | bool, doc_ids: Sequence[str]) -> dict[str, Any]:
    """The schema of a batch reply: one {doc_id, result} per document, each result valid
    against `item_schema` exactly as on its own, in the item schema's dialect."""
    item, defs, dialect = _nest(item_schema)
    schema: dict[str, Any] = {
        "$id": f"mi.llm.batch/1:{schema_version(item_schema)}",
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "minItems": len(doc_ids),
                "maxItems": len(doc_ids),
                "items": {
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string", "enum": list(doc_ids)},
                        "result": item,
                    },
                    "required": ["doc_id", "result"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    }
    if dialect is not None:  # these keywords mean the same in every dialect from draft-04 on
        schema = {"$schema": dialect, **schema}
    return {**schema, **defs}


# Where the item schema sits inside the batch schema, as a JSON pointer.
_ITEM_POINTER = "/properties/results/items/properties/result"
_DEFS_KEYWORDS = ("$defs", "definitions")
_DATA_KEYWORDS = frozenset({"const", "enum", "default", "examples"})  # instances, not schemas
# Keywords whose value maps names (property names, ...) to subschemas: a property may be
# called "const" or "$ref" and is a schema all the same.
_SCHEMA_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
)
# Base for relative $ids, which would otherwise resolve against the batch's (relative) $id and
# the validator could not find them. An absolute path: never fetched, unlike an http(s) URI.
_LOCAL_BASE = "/mi.llm.batch/item/"
# Batch-root definition holding the item under its own URI, for nested resources that refer
# to it by that URI (see _nest).
_ITEM_BY_URI = "mi.llm.batch.item"


def drop_root_id(json_schema: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """`json_schema` without its root `$id` and `$schema`, accepting exactly what it accepts in
    its own dialect, and that dialect: references through the `$id` become pointers (see
    _nest). Raises ValueError for what cannot be rewritten so, as batch_schema does."""
    schema, defs, dialect = _nest(json_schema, at="")
    return {**schema, **defs}, dialect


def _nest(
    item_schema: Mapping[str, Any] | bool, at: str = _ITEM_POINTER
) -> tuple[Any, dict[str, Any], str | None]:
    """Make `item_schema` valid at the JSON pointer `at` of another document (by default where
    a batch keeps it): (item, root-level definitions, dialect).

    The item is no longer the document root, so references relative to it (`#/$defs/X`, `#`,
    `#/properties/...`, `#anchor`, its own `$id`) would resolve against the batch instead.
    Definitions are hoisted to the batch root (keeping `#/$defs/X` valid, which strict
    structured-output APIs require) and every other such reference is re-pointed into the nested
    copy. Nested schema resources (`$id`) keep their references, which resolve against them, and
    values that are data (`const`, `enum`, ...) are left alone. The dialect moves to the root.

    A nested resource may still refer to the item by its URI (`https://x/root#/$defs/s`), which
    nothing in the batch has any more; the item is then also kept, unchanged, as a batch-root
    definition under that URI: it is only ever reached through such references.
    """
    if not isinstance(item_schema, Mapping):
        return item_schema, {}, None  # true/false
    validator = validator_for(item_schema, default=Draft202012Validator)  # as validation will
    if validator is Draft3Validator:
        raise ValueError("draft-03 item schemas cannot be batched; use draft-04 or later")
    rebase = _Rebase(item_schema, specification_with(validator.META_SCHEMA["$schema"]), at)
    defs = {k: rebase.schema_map(item_schema[k], (k,)) for k in rebase.hoisted}
    dropped = {"$schema", *rebase.hoisted}
    if rebase.spec.id_of(item_schema) is not None:
        dropped.add(rebase.id_keyword)
    item = rebase.keywords({k: v for k, v in item_schema.items() if k not in dropped}, ())
    rebase.finish()
    if rebase.refers_to_item:
        container = "definitions" if rebase.spec in (DRAFT4, DRAFT6, DRAFT7) else "$defs"
        names = defs.setdefault(container, {})
        name = _ITEM_BY_URI
        while name in names:
            name += "_"
        by_uri = {k: v for k, v in item_schema.items() if k != "$schema"}  # the root's dialect
        names[name] = {**by_uri, rebase.id_keyword: rebase.absolute_base}
    return item, defs, item_schema.get("$schema")


class _Rebase:
    """Rewrites the references of the item's root resource for its place `at` in the batch."""

    def __init__(self, item: Mapping[str, Any], spec: Any, at: str) -> None:
        self.spec = spec
        self.at = at
        self.id_keyword = "id" if spec in (DRAFT3, DRAFT4) else "$id"
        self.hoisted = [k for k in _DEFS_KEYWORDS if k in item]
        own = spec.id_of(item) or ""
        self.base = own  # what the validator resolves the item's references against
        self.own_uris = {own, urljoin(own, own)}  # it registers a root under both
        self.absolute_base = own if urlsplit(own).scheme else urljoin(_LOCAL_BASE, own)
        self.anchors: dict[str, str] = {}  # anchor name -> its pointer in the batch
        self.anchor_refs: list[tuple[dict[str, Any], str, str]] = []  # (node, keyword, name)
        self.dynamic_anchors = item.get("$recursiveAnchor") is True and spec is DRAFT201909
        self.nested_dynamic_refs = False
        self.refers_to_item = False  # a nested resource refers to the item by its URI

    def schema(self, node: Any, path: tuple[str, ...]) -> Any:
        if not isinstance(node, Mapping):
            return node  # true/false
        if (nested_id := self.spec.id_of(node)) is not None:
            # Its own resource: references inside resolve against it, not the item.
            self.nested_dynamic_refs |= _mentions(node, ("$dynamicRef", "$recursiveRef"))
            self.refers_to_item |= _refers_to(node, self.absolute_base, self.spec)
            if urlsplit(nested_id).scheme:
                return dict(node)
            return {**node, self.id_keyword: urljoin(self.absolute_base, nested_id)}
        return self.keywords(node, path)

    def schema_map(self, value: Any, path: tuple[str, ...]) -> Any:
        if not isinstance(value, Mapping):
            return value
        return {name: self.schema(sub, (*path, name)) for name, sub in value.items()}

    def keywords(self, node: Mapping[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
        for anchor in self.spec.anchors_in(node):
            self.anchors.setdefault(anchor.name, self.pointer(path))
            self.dynamic_anchors |= "$dynamicAnchor" in node
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in ("$ref", "$dynamicRef") and isinstance(value, str):
                out[key] = self.ref(value)
                if out[key][:1] == "#" and out[key][1:2] not in ("", "/"):  # "#name"
                    self.anchor_refs.append((out, key, out[key][1:]))
            elif key == "$recursiveRef" and self.spec is DRAFT201909:
                continue  # replaced below
            elif key in _DATA_KEYWORDS:
                out[key] = value
            elif key in _SCHEMA_MAPS:
                out[key] = self.schema_map(value, (*path, key))
            else:
                out[key] = self.subschemas(value, (*path, key))
        if "$recursiveRef" in node and self.spec is DRAFT201909:
            # Always "#", the resource root: once nested that would be the batch. Standing
            # alone the item has no outer dynamic scope, so this is the same as a $ref to it.
            out["allOf"] = [*out.get("allOf", []), {"$ref": f"#{self.at}"}]
        return out

    def subschemas(self, value: Any, path: tuple[str, ...]) -> Any:
        if isinstance(value, list):
            return [self.subschemas(v, (*path, str(i))) for i, v in enumerate(value)]
        if isinstance(value, Mapping):
            return self.schema(value, path)
        return value

    def ref(self, ref: str) -> str:
        uri, fragment = urldefrag(ref)
        if uri and urljoin(self.base, uri) not in self.own_uris:  # another resource
            return ref if urlsplit(uri).scheme else urljoin(self.absolute_base, ref)
        if fragment and not fragment.startswith("/"):
            return f"#{fragment}"  # a plain-name anchor: see finish()
        if fragment and unquote(fragment).split("/")[1] in self.hoisted:
            return f"#{fragment}"  # hoisted to the batch root under the same keyword
        return f"#{self.at}{fragment}"

    def pointer(self, path: tuple[str, ...]) -> str:
        """Where the item's node at `path` is in the batch schema."""
        escaped = "".join("/" + quote(p.replace("~", "~0").replace("/", "~1")) for p in path)
        return escaped if path and path[0] in self.hoisted else self.at + escaped

    def finish(self) -> None:
        # The batch's own relative $id keeps a validator from finding anchors at its root, so
        # anchor references become pointers. That is exact for $ref, and for a $dynamicRef too:
        # the item is the outermost dynamic scope its anchors can be found in.
        for node, keyword, name in self.anchor_refs:
            if name in self.anchors:
                node[keyword] = f"#{self.anchors[name]}"
        if self.dynamic_anchors and self.nested_dynamic_refs:
            raise ValueError(
                "cannot batch an item schema whose nested $id resources make dynamic references "
                "($dynamicRef/$recursiveRef) that may resolve to the item's own dynamic anchors"
            )


def _refers_to(resource: Mapping[str, Any], item: str, spec: Any) -> bool:
    """Whether a reference in `resource`, a nested resource of the item at URI `item`, leads to
    the item's document (rather than into `resource` or another document). Schemas with a
    `$schema` of their own are read in that dialect: a draft-07 one has `dependencies`."""

    def walk(node: Any, base: str, spec: Any) -> bool:
        if not isinstance(node, Mapping):
            return False
        if isinstance(dialect := node.get("$schema"), str):
            spec = specification_with(dialect, default=spec)
        if isinstance(nested_id := spec.id_of(node), str):
            base = urljoin(base, nested_id)
        for keyword in ("$ref", "$dynamicRef"):
            ref = node.get(keyword)
            if isinstance(ref, str) and urldefrag(urljoin(base, ref))[0] == item:
                return True
        return any(walk(sub, base, spec) for sub in spec.subresources_of(node))

    return walk(resource, item, spec)


def _mentions(node: Any, keys: tuple[str, ...]) -> bool:
    if isinstance(node, Mapping):
        return any(k in node for k in keys) or any(_mentions(v, keys) for v in node.values())
    if isinstance(node, list):
        return any(_mentions(v, keys) for v in node)
    return False


def split(result: LLMResult, doc_ids: Sequence[str]) -> dict[str, BatchItem]:
    items: dict[str, BatchItem] = {}
    for entry in result.data["results"]:
        doc_id = entry["doc_id"]
        if doc_id in items:
            raise BatchSplitError(f"duplicate result for document {doc_id!r}")
        if doc_id not in doc_ids:
            raise BatchSplitError(f"result for unknown document {doc_id!r}")
        items[doc_id] = BatchItem(doc_id, entry["result"], result.provenance)
    missing = [d for d in doc_ids if d not in items]
    if missing:
        raise BatchSplitError(f"no result for documents {missing}")
    return items


def complete_batched(
    llm: LLM,
    task: str,
    prompt: str,
    item_schema: Mapping[str, Any],
    documents: Sequence[Document | Mapping[str, Any]],
    *,
    min_size: int = MIN_BATCH,
    max_size: int = MAX_BATCH,
) -> dict[str, BatchItem]:
    """Preflight before each batch, then run 5–15 documents per call and split by ID."""
    docs = coerce_documents(documents)
    out: dict[str, BatchItem] = {}
    for batch in pack(docs, min_size, max_size):
        ids = [d.id for d in batch]
        schema = batch_schema(item_schema, ids)
        selected = llm.preflight(task)
        result = selected.complete(task, f"{prompt.strip()}\n\n{BATCH_INSTRUCTION}", schema, batch)
        out.update(split(result, ids))
    return out
