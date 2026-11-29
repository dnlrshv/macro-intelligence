"""Extract JSON from model text and validate it against a JSON Schema."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any

from jsonschema import (
    Draft3Validator,
    Draft4Validator,
    Draft6Validator,
    Draft7Validator,
    Draft202012Validator,
)
from jsonschema.exceptions import SchemaError
from jsonschema.protocols import Validator
from jsonschema.validators import validator_for
from jsonschema_specifications import REGISTRY as SPECIFICATIONS
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import specification_with

_FENCE = re.compile(r"^```(?:json)?\s*\n(.*?)\n?```\s*$", re.DOTALL)
# Dialects in which a $ref makes the validator ignore the keywords next to it.
_REF_OVERRIDES_SIBLINGS = (Draft3Validator, Draft4Validator, Draft6Validator, Draft7Validator)
# References resolve within the schema and the bundled meta-schemas (which jsonschema adds to
# this registry) only. Nothing is fetched: jsonschema's default registry would download any
# unknown http(s) URI while validating a reply.
_OFFLINE = Registry()
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def normalize_reply_text(text: str) -> str:
    """Replace lone surrogates, which cannot be encoded as UTF-8, with U+FFFD."""
    return _SURROGATE.sub("\ufffd", text)


def _normalize_reply_value(value: Any) -> Any:
    if isinstance(value, str):
        return normalize_reply_text(value)
    if isinstance(value, list):
        return [_normalize_reply_value(item) for item in value]
    if isinstance(value, dict):
        normalized = {
            normalize_reply_text(key): _normalize_reply_value(item) for key, item in value.items()
        }
        if len(normalized) != len(value):
            raise ValueError("reply has duplicate object keys after Unicode normalization")
        return normalized
    return value


def _reject_nonfinite(value: str) -> Any:
    raise ValueError("reply is not valid JSON")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        _reject_nonfinite(value)
    return parsed


def _load_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_nonfinite, parse_float=_finite_float)


def extract_json(text: str) -> Any:
    """Parse the reply as JSON, tolerating code fences and prose around one object/array."""
    stripped = text.strip()
    if fenced := _FENCE.match(stripped):
        stripped = fenced.group(1).strip()
    try:
        return _load_json(stripped)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = stripped.find(open_ch), stripped.rfind(close_ch)
        if 0 <= start < end:
            try:
                return _load_json(stripped[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("reply is not valid JSON")


def check_schema(json_schema: Mapping[str, Any]) -> None:
    """Raise SchemaError for a schema that is invalid in its dialect or has a reference that
    points nowhere in it: found now, not by validating a reply a call was already spent on."""
    validator_for(json_schema, default=Draft202012Validator).check_schema(json_schema)
    if broken := [ref for ref, elsewhere in _unresolvable(json_schema) if not elsewhere]:
        raise SchemaError(f"unresolvable references: {', '.join(broken)}")


def check_self_contained(json_schema: Mapping[str, Any]) -> None:
    """Raise SchemaError for a reference to a document other than the schema itself (or a
    bundled meta-schema). Validation never fetches one, so it could only fail while validating
    a reply a call was already spent on."""
    if elsewhere := [ref for ref, other in _unresolvable(json_schema) if other]:
        raise SchemaError(
            f"references to documents outside the schema, never fetched: {', '.join(elsewhere)}"
        )


def unresolvable_references(json_schema: Mapping[str, Any]) -> list[str]:
    """`$ref`s (and `$dynamicRef`s) that resolve to no location, as validation resolves them:
    in the schema itself or a bundled meta-schema, never by fetching another document."""
    return [ref for ref, _ in _unresolvable(json_schema)]


def _unresolvable(json_schema: Mapping[str, Any]) -> list[tuple[str, bool]]:
    """(reference, whether it is to another document) for each unresolvable reference."""
    _, broken = _walk(json_schema, evaluated_only=True)
    return list(
        dict.fromkeys(
            # An unknown document, unlike a missing pointer target or anchor, or a same-document
            # base that cannot be found.
            (f"{keyword} {ref!r}", type(error) is Unresolvable and not ref.startswith("#"))
            for keyword, ref, error in broken
        )
    )


def _walk(
    json_schema: Mapping[str, Any], *, evaluated_only: bool
) -> tuple[list[Mapping[str, Any]], list[tuple[str, str, Unresolvable]]]:
    """Go through `json_schema` as validation does: (the subschemas reached, and each reference
    that resolves nowhere as (keyword, reference, error)), resolving references offline.

    Like jsonschema, it reads each subschema in its own `$schema`'s dialect, else in that of the
    schema it is nested in or referenced from: a draft-07 resource inside a 2020-12 schema has
    `dependencies` but no `$dynamicRef`. Whether keywords next to a `$ref` count is up to the
    latter. Unless `evaluated_only`, it also goes where validation never does: next to such a
    `$ref`, and through `$dynamicRef`s where the dialect has none.

    It goes through a subschema again when it reaches it under another base URI: the
    subschema's references resolve against that base, so from there they may lead elsewhere,
    or nowhere.
    """
    root = validator_for(json_schema, default=Draft202012Validator)
    registry = SPECIFICATIONS.combine(_OFFLINE)  # what validation resolves against
    resolver = registry.resolver_with_root(_spec(root).create_resource(json_schema))
    # (subschema, its resolver, the validator evaluating the schema it is reached from)
    pending: list[tuple[Any, Any, type[Validator]]] = [(json_schema, resolver, root)]
    seen: set[tuple[int, type[Validator], str]] = set()
    reached: list[Mapping[str, Any]] = []
    broken: list[tuple[str, str, Unresolvable]] = []
    while pending:
        node, resolver, outer = pending.pop()
        visit = (id(node), outer, resolver._base_uri)  # referencing has no public accessor
        if not isinstance(node, Mapping) or visit in seen:
            continue
        seen.add(visit)
        reached.append(node)
        dialect = _dialect(node, outer)
        siblings = not (issubclass(outer, _REF_OVERRIDES_SIBLINGS) and "$ref" in node)
        nested: list[tuple[Any, Any, type[Validator]]] = []
        for keyword in ("$ref", "$dynamicRef"):
            ref = node.get(keyword)
            evaluated = keyword in dialect.VALIDATORS and (siblings or keyword == "$ref")
            if not isinstance(ref, str) or (evaluated_only and not evaluated):
                continue
            try:
                resolved = resolver.lookup(ref)
            except Unresolvable as error:
                broken.append((keyword, ref, error))
            else:
                nested.append((resolved.contents, resolved.resolver, dialect))
        if siblings or not evaluated_only:
            spec = _spec(dialect)
            for sub in spec.subresources_of(node):
                if isinstance(sub, Mapping):  # draft-07 `dependencies` may also yield name lists
                    nested.append(
                        (sub, resolver.in_subresource(spec.create_resource(sub)), dialect)
                    )
        pending += reversed(nested)  # depth first, in the order found
    return reached, broken


def _dialect(node: Mapping[str, Any], outer: type[Validator]) -> type[Validator]:
    """The validator jsonschema evaluates `node` with when `outer` reaches it: that of the
    node's own `$schema`, else `outer`."""
    if not isinstance(node.get("$schema", ""), str):  # every meta-schema wants a URI here
        raise SchemaError(f"$schema is not a URI: {node['$schema']!r}")
    return validator_for(node, default=outer)


def _spec(validator: type[Validator]) -> Any:
    return specification_with(validator.META_SCHEMA["$schema"])


def dialect_matters(json_schema: Mapping[str, Any]) -> bool:
    """Whether dropping the `$schema` of `json_schema`, so that 2020-12 (the default) applies,
    could change what it accepts. Conservative: any keyword the two dialects evaluate
    differently, or only one of them evaluates, counts."""
    validator = validator_for(json_schema, default=Draft202012Validator)
    latest = Draft202012Validator
    if validator is latest:
        return False
    if validator.TYPE_CHECKER != latest.TYPE_CHECKER:
        return True  # draft-03/04: 1.0 is a number but no integer
    ignores_ref_siblings = issubclass(validator, _REF_OVERRIDES_SIBLINGS)
    subschemas, _ = _walk(json_schema, evaluated_only=False)
    for node in subschemas:
        for key, value in node.items():
            ours, theirs = validator.VALIDATORS.get(key), latest.VALIDATORS.get(key)
            if ignores_ref_siblings and "$ref" in node and key != "$ref":
                if theirs is not None or key in ("$id", "$anchor", "$dynamicAnchor"):
                    return True  # ignored next to $ref here, applied there
            elif ours is not theirs and not (key == "items" and not isinstance(value, list)):
                return True  # (a single `items` schema applies to every item in both)
    without = {k: v for k, v in json_schema.items() if k != "$schema"}
    try:
        latest.check_schema(without)
    except SchemaError:
        return True
    return bool(unresolvable_references(without))


def validation_errors(value: Any, json_schema: Mapping[str, Any]) -> list[str]:
    cls = validator_for(json_schema, default=Draft202012Validator)
    validator = cls(json_schema, registry=_OFFLINE)
    errors = sorted(validator.iter_errors(value), key=lambda e: list(e.absolute_path))
    return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in errors]


def parse_and_validate(text: str, json_schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Return (value, errors); errors is empty when the reply is valid."""
    try:
        # JSON decoding combines valid surrogate pairs and exposes any escaped lone surrogate.
        value = _normalize_reply_value(extract_json(text))
    except ValueError as exc:
        return None, [str(exc)]
    return value, validation_errors(value, json_schema)
