import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from jsonschema.validators import validator_for
from llm_fakes import claude_ok, write_routing

from mi.llm import validate
from mi.llm.batching import BatchSplitError, batch_schema, complete_batched, pack
from mi.llm.prompt import schema_version
from mi.llm.router import Router, Routing
from mi.llm.types import Document, LLMResult, Provenance
from mi.llm.validate import check_schema, validation_errors

ITEM = {
    "type": "object",
    "properties": {"relevant": {"type": "boolean"}},
    "required": ["relevant"],
    "additionalProperties": False,
}


def _docs(n: int) -> list[Document]:
    return [Document(f"d{i}", f"text {i}") for i in range(n)]


@pytest.mark.parametrize("n", range(5, 121))
def test_pack_keeps_batches_between_5_and_15(n: int) -> None:
    docs = _docs(n)
    batches = pack(docs)
    assert all(5 <= len(b) <= 15 for b in batches)
    assert [d for b in batches for d in b] == docs
    assert len(batches) == -(-n // 15)


def test_pack_small_input_is_one_batch() -> None:
    assert [len(b) for b in pack(_docs(3))] == [3]
    assert pack([]) == []


def test_batch_schema_enforces_ids_and_count() -> None:
    schema = batch_schema(ITEM, ["a", "b"])
    good = {"results": [{"doc_id": "a", "result": {"relevant": True}}] * 1}
    good["results"].append({"doc_id": "b", "result": {"relevant": False}})
    assert validation_errors(good, schema) == []
    assert validation_errors({"results": good["results"][:1]}, schema)
    bad_id = {"results": [{"doc_id": "zzz", "result": {"relevant": True}}, good["results"][1]]}
    assert validation_errors(bad_id, schema)
    assert schema["$id"] == f"mi.llm.batch/1:{schema_version(ITEM)}"


class FakeLLM:
    """In-process LLM that answers every document in shuffled order."""

    def __init__(self, drop: str | None = None, dup: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.drop, self.dup = drop, dup
        self.preflights: list[str] = []

    def preflight(self, task: str) -> "FakeLLM":
        self.preflights.append(task)
        return self

    def complete(
        self,
        task: str,
        prompt: str,
        json_schema: Mapping[str, Any],
        documents: Sequence[Document | Mapping[str, Any]] | None = None,
    ) -> LLMResult:
        ids = [d.id for d in documents]  # type: ignore[union-attr]
        self.calls.append(ids)
        rows = [{"doc_id": i, "result": {"relevant": i.endswith("1")}} for i in ids]
        rows = [r for r in rows if r["doc_id"] != self.drop]
        if self.dup:
            rows.append(rows[0])
        random.Random(len(ids)).shuffle(rows)
        prov = Provenance("t", "fake", "cli", "m", "sha", "v", 1, f"req{len(self.calls)}", "now", 1)
        return LLMResult({"results": rows}, json.dumps(rows), prov)


def test_complete_batched_splits_by_document_id() -> None:
    llm = FakeLLM()
    out = complete_batched(llm, "triage", "Is it relevant?", ITEM, _docs(23))
    assert [len(c) for c in llm.calls] == [12, 11]
    assert llm.preflights == ["triage", "triage"]
    assert set(out) == {f"d{i}" for i in range(23)}
    assert out["d1"].data == {"relevant": True} and out["d2"].data == {"relevant": False}
    assert out["d0"].provenance.request_id == "req1"
    assert out["d22"].provenance.request_id == "req2"


@pytest.mark.parametrize(("drop", "dup"), [("d3", False), (None, True)])
def test_complete_batched_detects_bad_split(drop, dup) -> None:
    with pytest.raises(BatchSplitError):
        complete_batched(FakeLLM(drop=drop, dup=dup), "t", "p", ITEM, _docs(6))


def test_batch_through_cli_provider(fake_cli, tmp_path) -> None:
    rows = [{"doc_id": f"d{i}", "result": {"relevant": i % 2 == 0}} for i in reversed(range(7))]
    cli = fake_cli("claude", claude_ok('{"ok":true}'), claude_ok(json.dumps({"results": rows})))
    router = Router(
        Routing.load(write_routing(tmp_path / "r.yaml", {"default": [["claude", "s", "cli"]]}))
    )
    out = complete_batched(router, "triage", "Relevant?", ITEM, _docs(7))
    assert out["d4"].data == {"relevant": True} and out["d5"].data == {"relevant": False}
    probe, call = cli.calls
    assert "<<<BEGIN_DOCUMENT" not in probe["stdin"]
    assert call["stdin"].count("<<<BEGIN_DOCUMENT") == 7
    assert "doc_id" in call["stdin"]


# Root-relative references: `#/$defs/...` (also via `definitions`), `#` recursion and a
# `#/properties/...` pointer, plus a `$ref`-shaped value under `const` that is data.
REF_ITEM = {
    "$id": "test.labels/2",
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "label": {"$ref": "#/$defs/Label"},
        "also": {"$ref": "#/properties/label"},
        "legacy": {"$ref": "#/definitions/Score"},
        "children": {"type": "array", "items": {"$ref": "#"}},
        "self": {"$ref": "test.labels/2#/$defs/Label"},
        "marker": {"const": {"$ref": "#/not-a-ref"}},
    },
    "required": ["label"],
    "additionalProperties": False,
    "$defs": {"Label": {"type": "string", "enum": ["hawkish", "dovish"]}},
    "definitions": {"Score": {"type": "integer", "minimum": 0}},
}
GOOD_ITEM = {
    "label": "hawkish",
    "also": "dovish",
    "legacy": 3,
    "children": [{"label": "dovish", "children": []}],
    "self": "hawkish",
    "marker": {"$ref": "#/not-a-ref"},
}


def test_batch_schema_keeps_root_relative_refs_working() -> None:
    assert validation_errors(GOOD_ITEM, REF_ITEM) == []  # valid on its own
    schema = batch_schema(REF_ITEM, ["a"])
    check_schema(schema)
    wrap = lambda item: {"results": [{"doc_id": "a", "result": item}]}  # noqa: E731
    assert validation_errors(wrap(GOOD_ITEM), schema) == []
    for bad in (
        {**GOOD_ITEM, "label": "neutral"},
        {**GOOD_ITEM, "also": "neutral"},
        {**GOOD_ITEM, "legacy": -1},
        {**GOOD_ITEM, "children": [{"label": "neutral"}]},
        {**GOOD_ITEM, "children": [{"label": "dovish", "extra": 1}]},
        {**GOOD_ITEM, "self": "neutral"},
        {**GOOD_ITEM, "marker": {"$ref": "#/elsewhere"}},
    ):
        assert validation_errors(bad, REF_ITEM)
        assert validation_errors(wrap(bad), schema), bad
    assert schema["$id"] == "mi.llm.batch/1:test.labels/2"


def test_batched_call_with_defs_schema_validates_through_provider(fake_cli, tmp_path) -> None:
    rows = [{"doc_id": f"d{i}", "result": {"label": "dovish"}} for i in range(5)]
    fake_cli("claude", claude_ok('{"ok":true}'), claude_ok(json.dumps({"results": rows})))
    router = Router(
        Routing.load(write_routing(tmp_path / "r.yaml", {"default": [["claude", "s", "cli"]]}))
    )
    out = complete_batched(router, "triage", "Label it.", REF_ITEM, _docs(5))
    assert {d.data["label"] for d in out.values()} == {"dovish"}


_NODE = {
    "type": "object",
    "properties": {"value": {"type": "integer"}, "next": {"$ref": "#"}},
    "additionalProperties": False,
}
_TUPLE_D7 = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "array",
    "items": [{"type": "string"}, {"type": "integer"}],
    "additionalItems": False,
}
_REF = "$ref"
# Item schemas with instances valid and invalid on their own: batched, each must validate the
# same. References resolve per schema resource and dialect, and some values are data.
EQUIVALENT: dict[str, tuple[Any, list[Any], list[Any]]] = {
    "nested $id resource recursing to itself": (
        {"type": "object", "properties": {"node": {**_NODE, "$id": "https://example.test/node"}}},
        [{"node": {"value": 1, "next": {"value": 2}}}],
        [{"node": {"value": 1, "next": {"value": "x"}}}],
    ),
    "nested resource with a relative $id, referenced by it": (
        {
            "type": "object",
            "properties": {"node": {**_NODE, "$id": "node"}, "again": {_REF: "node"}},
        },
        [{"node": {"value": 1, "next": {"value": 2}}, "again": {"value": 3}}],
        [{"again": {"value": "x"}}, {"node": {"next": {"value": "x"}}}],
    ),
    "relative $ids under an absolute item $id": (
        {
            "$id": "https://example.test/root",
            "type": "object",
            "properties": {
                "node": {**_NODE, "$id": "node"},
                "value": {_REF: "node#/properties/value"},
                "self": {_REF: "root#/properties/value"},
            },
        },
        [{"node": {"value": 1}, "value": 2, "self": 3}],
        [{"value": "x"}, {"self": "x"}, {"node": {"next": {"value": "x"}}}],
    ),
    "properties named like keywords": (
        {
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                **{k: {_REF: "#/properties/a"} for k in ("const", "enum", "default", _REF)},
                **{k: {_REF: "#/properties/a"} for k in ("examples", "items", "$defs", "$id")},
            },
        },
        [{"a": "x", "const": "y", "enum": "z", "default": "d", _REF: "r", "$id": "i"}],
        [{k: 1} for k in ("const", "enum", "default", _REF, "examples", "items", "$defs", "$id")],
    ),
    "reference-shaped data under const and enum": (
        {
            "type": "object",
            "properties": {"m": {"const": {_REF: "#/x"}}, "e": {"enum": [{_REF: "#"}]}},
        },
        [{"m": {_REF: "#/x"}, "e": {_REF: "#"}}],
        [{"m": {_REF: "#/y"}}, {"e": {_REF: "#/z"}}],
    ),
    "anchors": (
        {
            "type": "object",
            "properties": {
                "a b": {"$anchor": "label", "enum": ["x", "y"]},
                "b": {_REF: "#label"},
            },
        },
        [{"a b": "x", "b": "y"}],
        [{"b": "z"}, {"a b": "z"}],
    ),
    "escaped and percent-encoded pointers": (
        {
            "type": "object",
            "$defs": {"L": {"type": "string"}},
            "properties": {
                "a/b": {"type": "integer"},
                "c~d": {"type": "boolean"},
                "p": {_REF: "#/properties/a~1b"},
                "q": {_REF: "#/properties/c~0d"},
                "r": {_REF: "#/%24defs/L"},
            },
        },
        [{"p": 1, "q": True, "r": "s"}],
        [{"p": "x"}, {"q": 1}, {"r": 1}],
    ),
    "recursion to the item from hoisted $defs": (
        {
            "type": "object",
            "$defs": {"Kid": {"type": "object", "properties": {"up": {_REF: "#"}}}},
            "properties": {"v": {"type": "integer"}, "kid": {_REF: "#/$defs/Kid"}},
        },
        [{"v": 1, "kid": {"up": {"v": 2}}}],
        [{"kid": {"up": {"v": "x"}}}],
    ),
    "pointer into an unknown keyword": (
        {
            "type": "object",
            "x-lib": {"A": {_REF: "#/properties/a"}},
            "properties": {"a": {"type": "string"}, "b": {_REF: "#/x-lib/A"}},
        },
        [{"b": "s"}],
        [{"b": 1}],
    ),
    "draft-07 tuple items": (_TUPLE_D7, [["x", 1]], [["x", 1, 2], [1, 1]]),
    "draft-07 if/then and mixed dependencies": (
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "definitions": {"s": {"type": "string"}},
            "if": {"properties": {"k": {"const": "a"}}},
            "then": {"properties": {"v": {_REF: "#/definitions/s"}}},
            "dependencies": {"x": {"properties": {"y": {_REF: "#/definitions/s"}}}, "p": ["q"]},
        },
        [{"k": "a", "v": "s"}, {"x": 1, "y": "s"}, {"p": 1, "q": 2}],
        [{"k": "a", "v": 1}, {"x": 1, "y": 2}, {"p": 1}],
    ),
    "draft-07 $id anchors": (
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "definitions": {"p": {"$id": "#pos", "type": "integer", "minimum": 1}},
            "properties": {"a": {_REF: "#pos"}},
        },
        [{"a": 2}],
        [{"a": 0}],
    ),
    "draft-06 contains and propertyNames": (
        {
            "$schema": "http://json-schema.org/draft-06/schema#",
            "type": "object",
            "properties": {"c": {"contains": {"const": 3}}, "n": {"exclusiveMinimum": 0}},
            "propertyNames": {"maxLength": 3},
        },
        [{"c": [1, 3], "n": 1}],
        [{"c": [1]}, {"n": 0}, {"long": 1}],
    ),
    "draft-04 id, definitions and boolean exclusiveMinimum": (
        {
            "$schema": "http://json-schema.org/draft-04/schema#",
            "id": "http://example.test/d4",
            "type": "object",
            "definitions": {"pos": {"type": "number", "minimum": 0, "exclusiveMinimum": True}},
            "properties": {
                "n": {_REF: "#/definitions/pos"},
                "self": {_REF: "http://example.test/d4#/definitions/pos"},
            },
        },
        [{"n": 1, "self": 2}],
        [{"n": 0}, {"self": 0}],
    ),
    "2019-09 $recursiveRef": (
        {
            "$schema": "https://json-schema.org/draft/2019-09/schema",
            "$recursiveAnchor": True,
            "type": "object",
            "properties": {
                "v": {"type": "integer"},
                "kids": {"type": "array", "items": {"$recursiveRef": "#"}},
            },
        },
        [{"v": 1, "kids": [{"v": 2, "kids": []}]}],
        [{"v": 1, "kids": [{"v": "x"}]}],
    ),
    "2020-12 $dynamicRef": (
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$dynamicAnchor": "node",
            "type": "object",
            "properties": {
                "v": {"type": "integer"},
                "kids": {"type": "array", "items": {"$dynamicRef": "#node"}},
            },
        },
        [{"v": 1, "kids": [{"v": 2}]}],
        [{"v": 1, "kids": [{"v": "x"}]}],
    ),
    "nested resources referring to the item by its URI": (
        {
            "$id": "https://example.test/root",
            "type": "object",
            "$defs": {"s": {"type": "string"}},
            "properties": {
                "k": {"type": "integer"},
                "n": {
                    "$id": "child",
                    "properties": {
                        "x": {_REF: "https://example.test/root#/$defs/s"},
                        "y": {_REF: "root#/properties/k"},
                    },
                },
                "m": {"$id": "https://other.test/m", "items": {_REF: "https://example.test/root"}},
            },
        },
        [{"n": {"x": "s", "y": 1}, "m": [{"k": 2}]}],
        [{"n": {"x": 1}}, {"n": {"y": "z"}}, {"m": [{"k": "z"}]}],
    ),
    "nested resource referring to an item with a relative $id": (
        {
            "$id": "root",
            "type": "object",
            "$defs": {"s": {"type": "string"}},
            "properties": {"n": {"$id": "child", "properties": {"x": {_REF: "root#/$defs/s"}}}},
        },
        [{"n": {"x": "s"}}],
        [{"n": {"x": 1}}],
    ),
    "draft-07 nested resource referring to the item": (
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "$id": "https://example.test/d7",
            "definitions": {"s": {"type": "string"}},
            "properties": {"n": {"$id": "child", "properties": {"x": {_REF: "d7#/definitions/s"}}}},
        },
        [{"n": {"x": "s"}}],
        [{"n": {"x": 1}}],
    ),
    "draft-07 resource in a 2020-12 item referring to it from dependencies": (
        {
            "$id": "https://example.test/root",
            "type": "object",
            "$defs": {"s": {"type": "string"}},
            "properties": {
                "n": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "$id": "child",
                    "dependencies": {"x": {"properties": {"y": {_REF: "root#/$defs/s"}}}},
                }
            },
        },
        [{"n": {"x": 1, "y": "s"}}, {"n": {"y": 1}}],
        [{"n": {"x": 1, "y": 2}}],
    ),
    "boolean true": (True, [1, "x", None], []),
    "boolean false": (False, [], [1, "x"]),
}


@pytest.mark.parametrize("name", list(EQUIVALENT))
def test_batched_item_validates_exactly_as_alone(name: str) -> None:
    item, valid, invalid = EQUIVALENT[name]
    check_schema(item)
    schema = batch_schema(item, ["a"])
    check_schema(schema)  # also: every reference in it resolves
    wrap = lambda value: {"results": [{"doc_id": "a", "result": value}]}  # noqa: E731
    for value in valid:
        assert validation_errors(value, item) == []
        assert validation_errors(wrap(value), schema) == [], value
    for value in invalid:
        assert validation_errors(value, item)
        assert validation_errors(wrap(value), schema), value


@pytest.mark.parametrize("name", list(EQUIVALENT))
def test_batch_schema_resolves_without_another_document(name: str) -> None:
    # Validation never fetches one: every reference must land inside the batch schema.
    validate.check_self_contained(batch_schema(EQUIVALENT[name][0], ["a"]))


@pytest.mark.parametrize(
    "name", ["draft-07 tuple items", "draft-04 id, definitions and boolean exclusiveMinimum"]
)
def test_batch_schema_keeps_the_item_dialect(name: str) -> None:
    item = EQUIVALENT[name][0]
    schema = batch_schema(item, ["a"])
    assert schema["$schema"] == item["$schema"]
    default = Draft202012Validator
    assert validator_for(schema, default=default) is validator_for(item, default=default)


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        ({"$schema": "http://json-schema.org/draft-03/schema#", "type": "object"}, "draft-03"),
        (
            {
                "$dynamicAnchor": "n",
                "type": "object",
                "properties": {
                    "x": {
                        "$id": "https://example.test/x",
                        "$dynamicAnchor": "n",
                        "items": {"$dynamicRef": "#n"},
                    }
                },
            },
            "dynamic references",
        ),
    ],
)
def test_batch_schema_refuses_what_it_cannot_keep_valid(item, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        batch_schema(item, ["a"])


def test_batched_draft7_item_validates_through_provider(fake_cli, tmp_path) -> None:
    rows = [{"doc_id": f"d{i}", "result": ["x", i]} for i in range(5)]
    fake_cli("claude", claude_ok('{"ok":true}'), claude_ok(json.dumps({"results": rows})))
    router = Router(
        Routing.load(write_routing(tmp_path / "r.yaml", {"default": [["claude", "s", "cli"]]}))
    )
    out = complete_batched(router, "triage", "Pair it.", _TUPLE_D7, _docs(5))
    assert out["d3"].data == ["x", 3]


def test_batched_nested_resources_referring_to_item_validate_through_provider(
    fake_cli, tmp_path, schema_fetches: list[str]
) -> None:
    # Once these escaped validation unlogged, after trying to fetch the item's URI.
    item = EQUIVALENT["nested resources referring to the item by its URI"][0]
    rows = [{"doc_id": f"d{i}", "result": {"n": {"x": "s", "y": i}}} for i in range(5)]
    fake_cli("claude", claude_ok('{"ok":true}'), claude_ok(json.dumps({"results": rows})))
    router = Router(
        Routing.load(write_routing(tmp_path / "r.yaml", {"default": [["claude", "s", "cli"]]}))
    )
    out = complete_batched(router, "triage", "Look.", item, _docs(5))
    assert out["d3"].data == {"n": {"x": "s", "y": 3}}
    assert schema_fetches == []
