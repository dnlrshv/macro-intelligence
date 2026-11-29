import pytest
from jsonschema.exceptions import SchemaError
from llm_fakes import claude_ok
from referencing.exceptions import Unresolvable

from mi.llm import rawlog, validate
from mi.llm.failures import classify, failure_error
from mi.llm.providers import ClaudeCLI
from mi.llm.types import AuthExpired, ProviderError, QuotaExceeded
from mi.llm.validate import check_schema, extract_json, parse_and_validate, validation_errors


@pytest.mark.parametrize(
    "message",
    [
        "Claude AI usage limit reached|1761660000",
        "You've hit your usage limit. Upgrade to Pro or try again in 2 days 3 hours.",
        "5-hour limit reached ∙ resets 3pm",
        "Your limit will reset at 7pm (Europe/Berlin)",
        "Rate limit exceeded, please slow down",
        "rate_limit_error",
        "HTTP 429 Too Many Requests",
        "RESOURCE_EXHAUSTED: quota exceeded for model",
        "Usage limit resets in 4h 12m",
    ],
)
def test_quota_messages_classified(message: str) -> None:
    assert classify(message) == "QUOTA"
    assert isinstance(failure_error("p", message), QuotaExceeded)


@pytest.mark.parametrize(
    "message",
    [
        "Invalid API key · Please run /login",
        "Not logged in · Please run /login",
        "OAuth token has expired. Please obtain a new token or refresh your existing token.",
        "401 Unauthorized",
        "Please sign in to view available models. Launch the CLI without arguments to sign in.",
        "Your session expired, please log in again",
    ],
)
def test_auth_messages_classified(message: str) -> None:
    assert classify(message) == "AUTH_EXPIRED"
    assert isinstance(failure_error("p", message), AuthExpired)


@pytest.mark.parametrize("message", ["Internal server error", "segmentation fault", "exit 1", ""])
def test_other_failures_not_failover(message: str) -> None:
    assert classify(message) is None
    err = failure_error("p", message)
    assert type(err) is ProviderError


def test_extract_json_tolerates_fences_and_prose() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": [1, 2]} hope this helps') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_parse_and_validate_reports_schema_errors() -> None:
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    assert parse_and_validate('{"n": 1}', schema) == ({"n": 1}, [])
    _, errors = parse_and_validate('{"n": "x"}', schema)
    assert errors and "n:" in errors[0]
    _, errors = parse_and_validate("garbage", schema)
    assert errors == ["reply is not valid JSON"]


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#/$defs/Missing"},
        {"type": "object", "properties": {"a": {"$ref": "#nowhere"}}},
        # "#" inside a nested resource is that resource, which has no such property
        {
            "$id": "https://example.test/batch",
            "properties": {
                "results": {"type": "array"},
                "node": {
                    "$id": "https://example.test/node",
                    "items": {"$ref": "#/properties/results"},
                },
            },
        },
    ],
)
def test_check_schema_rejects_references_to_nowhere(schema) -> None:
    # Caught before a call is spent, not while validating its reply (bypassing repairs).
    with pytest.raises(SchemaError, match="unresolvable"):
        check_schema(schema)


def test_check_schema_leaves_other_documents_and_ignored_refs_alone() -> None:
    check_schema({"properties": {"m": {"$ref": "https://example.test/other.json"}}})
    check_schema(  # siblings of a draft-07 $ref are never evaluated
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "definitions": {"a": {}},
            "$ref": "#/definitions/a",
            "properties": {"x": {"$ref": "#/nowhere"}},
        }
    )


def test_validation_never_fetches_a_referenced_document(schema_fetches: list[str]) -> None:
    schema = {"properties": {"m": {"$ref": "https://example.test/other.json"}}}
    with pytest.raises(Unresolvable):
        validation_errors({"m": 1}, schema)
    assert schema_fetches == []
    # So a provider refuses such a schema before any call (check_schema leaves it alone).
    with pytest.raises(SchemaError, match="never fetched"):
        validate.check_self_contained(schema)


def test_bundled_meta_schemas_resolve_without_fetching(schema_fetches: list[str]) -> None:
    schema = {"properties": {"s": {"$ref": "https://json-schema.org/draft/2020-12/schema"}}}
    assert validation_errors({"s": {"type": "string"}}, schema) == []
    assert validation_errors({"s": {"type": 5}}, schema)
    check_schema(schema)
    validate.check_self_contained(schema)
    assert schema_fetches == []


D7 = "http://json-schema.org/draft-07/schema#"
D2020 = "https://json-schema.org/draft/2020-12/schema"
NOWHERE = {"$ref": "#/nowhere"}
# A schema with a reference to nowhere, an instance that would reach it, and whether validation
# then fails on it. Like validation, the checks read each schema in its own `$schema`'s
# dialect, else in that of the schema around or referring to it; whether keywords next to a
# `$ref` count is up to the latter.
DIALECT_BOUNDARIES = {
    "draft-07 dependencies in 2020-12": (
        {"properties": {"n": {"$schema": D7, "dependencies": {"x": NOWHERE}}}},
        {"n": {"x": 1}},
        True,
    ),
    "2020-12 dependentSchemas in draft-07": (
        {
            "$schema": D7,
            "properties": {"n": {"$schema": D2020, "dependentSchemas": {"x": NOWHERE}}},
        },
        {"n": {"x": 1}},
        True,
    ),
    "2020-12 $dynamicRef in draft-07": (
        {"$schema": D7, "properties": {"n": {"$schema": D2020, "items": {"$dynamicRef": "#no"}}}},
        {"n": [1]},
        True,
    ),
    "draft-07 $ref siblings in 2020-12": (
        {
            "$defs": {"s": {}},
            "properties": {"n": {"$schema": D7, "$ref": "#/$defs/s", "properties": {"x": NOWHERE}}},
        },
        {"n": {"x": 1}},
        True,
    ),
    "2020-12 $ref siblings in draft-07": (
        {
            "$schema": D7,
            "definitions": {"s": {}},
            "properties": {
                "n": {"$schema": D2020, "$ref": "#/definitions/s", "properties": {"x": NOWHERE}}
            },
        },
        {"n": {"x": 1}},
        False,
    ),
    "no dependentSchemas in draft-07": (
        {"properties": {"n": {"$schema": D7, "dependentSchemas": {"x": NOWHERE}}}},
        {"n": {"x": 1}},
        False,
    ),
    "no $dynamicRef in draft-07": (
        {"properties": {"n": {"$schema": D7, "items": {"$dynamicRef": "#no"}}}},
        {"n": [1]},
        False,
    ),
}


@pytest.mark.parametrize("name", list(DIALECT_BOUNDARIES))
def test_reference_checks_read_each_schema_in_its_dialect(name: str) -> None:
    schema, instance, fails = DIALECT_BOUNDARIES[name]
    try:
        validation_errors(instance, schema)
    except Unresolvable:
        assert fails, "validation does meet the reference"
    else:
        assert not fails, "validation never meets the reference"
    # Found before a call is spent, and only what validation would fail on.
    assert bool(validate.unresolvable_references(schema)) is fails
    if fails:
        with pytest.raises(SchemaError, match="unresolvable"):
            check_schema(schema)
    else:
        check_schema(schema)


# A draft-04 resource names itself with `id`, which its 2020-12 parent does not read: nested
# there, it is part of the root, so its `#/definitions/b` is looked up in the root (which has
# none). Reached through a reference to its URI, it is its own resource, holding the definition.
LEGACY = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "id": "https://example.test/legacy",
    "definitions": {"b": {"type": "integer"}},
    "properties": {"x": {"$ref": "#/definitions/b"}},
}
BY_URI = {"$ref": "https://example.test/legacy"}
SHARED = {"$ref": "#/$defs/b"}  # one dict in two places, as a schema built in Python may have
# A subschema reached under two base URIs, with a reference that resolves under one of them
# only: (schema, instance reaching it under that base, instance reaching it under the other).
BASE_URIS = {
    "resource by its URI, then nested": (
        {"$id": "https://example.test/root", "properties": {"m": BY_URI, "n": LEGACY}},
        {"m": {"x": 1}},
        {"n": {"x": 1}},
    ),
    "nested, then resource by its URI": (
        {"$id": "https://example.test/root", "properties": {"n": LEGACY, "m": BY_URI}},
        {"m": {"x": 1}},
        {"n": {"x": 1}},
    ),
    "same dict in a resource, then in the root": (
        {
            "properties": {
                "a": {
                    "$id": "https://example.test/a",
                    "$defs": {"b": {"type": "integer"}},
                    "properties": {"x": SHARED},
                },
                "y": SHARED,
            }
        },
        {"a": {"x": 1}},
        {"y": 1},
    ),
}


@pytest.mark.parametrize("name", list(BASE_URIS))
def test_reference_checks_follow_each_base_uri(name: str) -> None:
    schema, resolves, fails = BASE_URIS[name]
    assert validation_errors(resolves, schema) == []
    with pytest.raises(Unresolvable):
        validation_errors(fails, schema)
    # Found before a call is spent, whichever base the checks reach the subschema under first.
    assert validate.unresolvable_references(schema)
    with pytest.raises(SchemaError, match="unresolvable"):
        check_schema(schema)


def test_check_schema_rejects_a_schema_naming_no_dialect() -> None:
    # Under an unknown keyword the meta-schema does not check it, but a reference reaches it:
    # validation would crash looking up its dialect.
    schema = {"x-lib": {"A": {"$schema": {}}}, "properties": {"b": {"$ref": "#/x-lib/A"}}}
    with pytest.raises(TypeError):
        validation_errors({"b": 1}, schema)
    with pytest.raises(SchemaError, match="not a URI"):
        check_schema(schema)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "Here is the reply: {} done"])
def test_nonfinite_numbers_rejected_in_each_parsing_path(number, wrapper):
    text = wrapper.format('{"probability":' + number + "}")
    schema = {"properties": {"probability": {"type": "number", "minimum": 0, "maximum": 1}}}
    data, errors = parse_and_validate(text, schema)
    assert data is None
    assert errors == ["reply is not valid JSON"]


def test_nonfinite_provider_reply_is_repaired(fake_cli):
    cli = fake_cli("claude", claude_ok('{"probability":NaN}'), claude_ok('{"probability":0.5}'))
    schema = {"properties": {"probability": {"type": "number", "minimum": 0, "maximum": 1}}}
    result = ClaudeCLI("sonnet").complete("t", "p", schema)
    assert result.data == {"probability": 0.5}
    assert result.provenance.attempts == 2
    assert "reply is not valid JSON" in cli.calls[1]["stdin"]
    assert [r["status"] for r in rawlog.read(rawlog.log_path())] == ["INVALID", "OK"]


def test_reply_unicode_is_normalized_before_schema_validation() -> None:
    text = r'{"\udbff":["a\ud800b", "\ud83d\ude00", "\\ud800"]}'
    expected = {"\ufffd": ["a\ufffdb", "😀", r"\ud800"]}
    assert parse_and_validate(text, {"const": expected}) == (expected, [])
