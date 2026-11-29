"""Conservative fuzzy matching for forecaster people and institutions."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence, Set
from datetime import date
from difflib import SequenceMatcher
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db.models import Institution, Person, SeriesBinding, Target

EntityKind = Literal["person", "institution"]
_CONFUSABLES = str.maketrans(
    {
        "а": "a",
        "в": "b",
        "с": "c",
        "е": "e",
        "н": "h",
        "к": "k",
        "м": "m",
        "о": "o",
        "р": "p",
        "т": "t",
        "х": "x",
        "у": "y",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
    }
)
_CYRILLIC_TO_LATIN = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "е": "e",
        "ё": "yo",
        "ж": "zh",
        "з": "z",
        "и": "i",
        "й": "y",
        "к": "k",
        "л": "l",
        "м": "m",
        "н": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "kh",
        "ц": "ts",
        "ч": "ch",
        "ш": "sh",
        "щ": "shch",
        "ъ": "",
        "ы": "y",
        "ь": "",
        "э": "e",
        "ю": "yu",
        "я": "ya",
    }
)
_RU_ENDINGS = tuple(
    sorted(
        [
            "иями",
            "ями",
            "ами",
            "его",
            "ого",
            "ему",
            "ому",
            "ыми",
            "ими",
            "ую",
            "юю",
            "ая",
            "яя",
            "ое",
            "ее",
            "ые",
            "ие",
            "ов",
            "ев",
            "ам",
            "ям",
            "ах",
            "ях",
            "ы",
            "и",
            "а",
            "я",
            "у",
            "ю",
            "е",
            "ё",
            "ом",
            "ем",
            "ой",
            "ей",
            "ью",
            "ьям",
            "ь",
        ],
        key=len,
        reverse=True,
    )
)


def normalize_name(name: str) -> str:
    """Normalize punctuation and whitespace while retaining meaningful name tokens."""
    return " ".join(re.findall(r"[\w]+", name.casefold(), flags=re.UNICODE))


def _name_forms(name: str, *, inflect: bool = True) -> set[str]:
    normalized = unicodedata.normalize("NFKC", normalize_name(name))
    stems = {normalized}
    if inflect:
        tokens = normalized.split()
        if tokens and re.search(r"[а-яё]", tokens[-1]):
            token = tokens[-1]
            for ending in _RU_ENDINGS:
                if len(token) - len(ending) >= 3 and token.endswith(ending):
                    stems.add(" ".join((*tokens[:-1], token[: -len(ending)])))
                    break
    return {
        form
        for stem in stems
        for form in (
            stem,
            stem.translate(_CONFUSABLES),
            stem.translate(_CYRILLIC_TO_LATIN),
        )
        if form
    }


def extract_target_names(session: Session, text: str) -> set[str]:
    """Extract literal registry spans before applying the dated entity resolver.

    Bare Latin tickers require their registry casing and whole-token boundaries,
    including intraword apostrophes so contractions cannot expose a one-letter ticker. Native
    Russian alias inflections reuse the resolver's forms, without its transliteration
    fallback: ordinary prose is not evidence of a Latin ticker mention. Quoted short
    bank names need an explicit bank qualifier; they can also name places/nouns.
    """
    symbols = set(session.scalars(select(SeriesBinding.symbol)))
    names = set(symbols)
    bank_names = set()
    for target in session.scalars(select(Target)):
        names.update((target.name, target.id, *((target.meta or {}).get("aliases") or [])))
        if re.search(r"\b(?:банк|акб)\b", target.name, re.IGNORECASE):
            bank_names.update(re.findall(r'["«]([^"«»]+)["»]', target.name))
    bank_forms = {form for name in bank_names for form in _name_forms(name)}

    def supported_span(span: str, start: int) -> bool:
        # A geographic mention such as "в Приморье" cannot identify the bank.
        # Keep full legal names, explicit tickers and qualified bank aliases.
        return (
            span in symbols
            or not (_name_forms(span) & bank_forms)
            or bool(
                re.search(r"\b(?:банк[а-яё]*|акб)\s+[\"«“‘']?\s*$", text[:start], re.IGNORECASE)
            )
        )

    candidates = set()
    native_forms: dict[int, set[str]] = {}
    for name in names:
        ticker = name in symbols or bool(re.fullmatch(r"[A-Z][A-Z0-9._/-]*", name))
        flags = 0 if ticker else re.IGNORECASE
        for match in re.finditer(
            r"(?<![\w./-])(?<!\w['’])" + re.escape(name) + r"(?![\w/-]|\.\w|['’]\w)",
            text,
            flags,
        ):
            if supported_span(match.group(), match.start()):
                candidates.add(match.group())
        if not ticker and re.search(r"[а-яё]", name, re.IGNORECASE):
            forms = {form for form in _name_forms(name) if re.search(r"[а-яё]", form)}
            native_forms.setdefault(len(normalize_name(name).split()), set()).update(forms)
    # Limit inflection lookup to native registry aliases of the same span length.
    # No arbitrary token is sent to resolve_target_name's ticker fallback.
    words = list(re.finditer(r"[\w./-]+(?:['’][\w./-]+)*", text))
    for length, forms in native_forms.items():
        for start in range(len(words) - length + 1):
            span = text[words[start].start() : words[start + length - 1].end()]
            if (
                re.search(r"[а-яё]", span, re.IGNORECASE)
                and _name_forms(span) & forms
                and supported_span(span, words[start].start())
            ):
                candidates.add(span)
    return candidates


def resolve_target_name(
    session: Session,
    name: str,
    *,
    as_of: date | None = None,
    kind: str | None = None,
    target_kinds: Set[str] | None = None,
    rejected: set[str] | None = None,
) -> Target | None:
    """Resolve an alias conservatively; transliterations and Russian inflections are supported.

    ``kind`` can be ``issuer`` or ``security`` when the caller knows the entity level.
    `target_kinds` filters registry kinds before matching ambiguity is evaluated. If supplied,
    `rejected` collects the IDs of otherwise matching targets excluded by that filter.
    Multiple matching canonical targets always remain unresolved.
    """

    return match_target_name(
        name,
        {target.id: target for target in session.scalars(select(Target))},
        session.scalars(select(SeriesBinding).where(SeriesBinding.vendor == "moex")).all(),
        as_of=as_of,
        kind=kind,
        target_kinds=target_kinds,
        rejected=rejected,
    )


def match_target_name(
    name: str,
    targets: Mapping[str, Target],
    moex_bindings: Sequence[SeriesBinding],
    *,
    as_of: date | None = None,
    kind: str | None = None,
    target_kinds: Set[str] | None = None,
    rejected: set[str] | None = None,
) -> Target | None:
    """Apply the same alias and point-in-time rules to live or seeded registry rows."""

    def compatible_kind(target: Target) -> bool:
        if target_kinds is None or target.kind in target_kinds:
            return True
        if rejected is not None:
            rejected.add(target.id)
        return False

    query_forms = _name_forms(name)
    if not query_forms:
        return None
    superseded_ids = {
        target.id for target in targets.values() if (target.meta or {}).get("superseded_by")
    }
    symbol_rows = [binding for binding in moex_bindings if binding.target_id not in superseded_ids]
    symbol_query_forms = _name_forms(name, inflect=False)
    matched_symbols = {
        binding.symbol
        for binding in symbol_rows
        if symbol_query_forms & _name_forms(binding.symbol, inflect=False)
    }
    symbol_matches = {
        binding.target_id
        for binding in symbol_rows
        if binding.symbol in matched_symbols and binding_in_window(binding, as_of)
    }
    literal_symbols = {
        binding.target_id
        for binding in symbol_rows
        if name.strip() == binding.symbol and binding.target_id in symbol_matches
    }
    if literal_symbols and kind != "issuer":
        exact_targets = [targets.get(target_id) for target_id in literal_symbols]
        compatible = [
            target
            for target in exact_targets
            if target is not None
            and compatible_kind(target)
            and (not kind or (target.meta or {}).get("issuer_vs_security") in {kind, None})
        ]
        return compatible[0] if len(compatible) == 1 else None
    # A retired ticker spelling (including confusable transliterations) must not
    # fall through to an alias on its successor target.
    if matched_symbols and not symbol_matches:
        return None
    matched: dict[str, Target] = {}
    excluded_alias_match = False
    for target in targets.values():
        meta = target.meta or {}
        if meta.get("superseded_by"):
            continue
        candidates = [target.name, target.id, *(meta.get("aliases") or [])]
        is_match = False
        for candidate in candidates:
            if query_forms & _name_forms(str(candidate)):
                is_match = True
        if (
            meta.get("issuer_name")
            and query_forms & _name_forms(str(meta["issuer_name"]))
            and (kind == "issuer" or meta.get("issuer_vs_security") == "issuer")
        ):
            is_match = True
        if is_match and kind and meta.get("issuer_vs_security") not in {kind, None}:
            excluded_alias_match = True
        elif is_match and compatible_kind(target):
            matched[target.id] = target
    bound = {binding.target_id for binding in symbol_rows}
    active = {binding.target_id for binding in symbol_rows if binding_in_window(binding, as_of)}
    matched = {
        target_id: target
        for target_id, target in matched.items()
        if target_id not in bound or target_id in active
    }
    # A native Cyrillic company alias is stronger than a ticker reached only
    # through transliteration (e.g. Сбер versus the Latin ticker SBER).
    if (
        matched
        and re.search(r"[а-яё]", name.casefold())
        and not re.search(r"[a-z]", name.casefold())
    ):
        symbol_matches = {target_id for target_id in symbol_matches if target_id in matched}
    symbol_targets = [targets.get(target_id) for target_id in symbol_matches]
    compatible_symbols = {
        target.id
        for target in symbol_targets
        if target is not None
        and compatible_kind(target)
        and (not kind or (target.meta or {}).get("issuer_vs_security") in {kind, None})
    }
    # A name that identifies different issuer/security targets is ambiguous
    # unless `kind` excluded one side above.
    if matched and len(set(matched) | compatible_symbols) > 1:
        return None
    if len(matched) == 1:
        return next(iter(matched.values()))
    if matched or excluded_alias_match:
        return None
    # Confusable and transliterated ticker forms remain a fallback when aliases
    # did not also match.
    return targets.get(next(iter(compatible_symbols))) if len(compatible_symbols) == 1 else None


def binding_in_window(binding: SeriesBinding, as_of: date | None) -> bool:
    if as_of is None:
        return binding.valid_to is None
    return (binding.valid_from is None or binding.valid_from <= as_of) and (
        binding.valid_to is None or binding.valid_to >= as_of
    )


def match_entity(
    session: Session,
    name: str,
    kind: EntityKind,
    *,
    threshold: float = 0.88,
    min_margin: float = 0.06,
) -> Person | Institution | None:
    """Return a unique close registry match; ties and weak matches stay unresolved."""
    model = Person if kind == "person" else Institution
    needle = normalize_name(name)
    if not needle:
        return None
    rows = session.scalars(select(model)).all()
    scored: list[tuple[float, Person | Institution]] = []
    for row in rows:
        for candidate in (row.name, *(row.aliases or []), row.slug or ""):
            key = normalize_name(candidate)
            if key:
                scored.append((SequenceMatcher(None, needle, key).ratio(), row))
    best_by_id: dict[object, tuple[float, Person | Institution]] = {}
    for score, row in scored:
        previous = best_by_id.get(row.id)
        if previous is None or score > previous[0]:
            best_by_id[row.id] = (score, row)
    ranked = sorted(best_by_id.values(), key=lambda item: item[0], reverse=True)
    if not ranked or ranked[0][0] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < min_margin:
        return None
    return ranked[0][1]


def resolve_target(session: Session, canonical_id: str) -> Target | None:
    """Resolve targets by canonical ID only; unknown text must remain unresolved."""
    return session.get(Target, canonical_target_key(canonical_id))


def canonical_target_key(canonical_id: str) -> str:
    division = re.fullmatch(r"(OKVED2:[0-9]{2})(?:\.[0-9]{1,2}){1,2}", canonical_id)
    return division[1] if division else canonical_id
