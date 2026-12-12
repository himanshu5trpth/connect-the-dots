"""Stdlib-only batch adapters for PubMed and arXiv abstract exports."""

from __future__ import annotations

import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .models import PaperRecord

JsonSource = str | bytes | Path | Mapping[str, Any] | Sequence[Any]
AtomSource = str | bytes | Path | ET.Element

SOURCE_PUBMED = "pubmed"
SOURCE_ARXIV = "arxiv"

PUBMED_FORMAT = "pubmed-eutils-json"
ARXIV_JSON_FORMAT = "arxiv-json"
ARXIV_ATOM_FORMAT = "arxiv-atom"

YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d{2}|20\d{2}|21\d{2})(?!\d)")
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>]+", re.IGNORECASE)
ARXIV_VERSION_RE = re.compile(r"(v\d+)$", re.IGNORECASE)
XML_TAG_RE = re.compile(r"<[^>]+>")

TEXT_KEYS = ("#text", "text", "value", "$", "_", "content", "Name", "name")
METADATA_KEYS = {"label", "nlmcategory", "nlm_category", "section", "category", "type", "idtype"}

DOMAIN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Distributed Consensus",
        (
            "consensus",
            "paxos",
            "raft",
            "byzantine",
            "quorum",
            "view-change",
            "view change",
            "leader election",
            "replicated state machine",
            "replication protocol",
        ),
    ),
    (
        "Queueing Networks",
        (
            "queueing",
            "queuing",
            "queue",
            "congestion",
            "throughput",
            "latency",
            "backpressure",
            "retry storm",
            "traffic load",
        ),
    ),
    (
        "Ecological Resilience",
        (
            "ecology",
            "ecosystem",
            "resilience",
            "regime shift",
            "eutrophication",
            "desertification",
            "lake",
            "vegetation",
            "climate",
            "bifurcation",
            "critical slowing down",
        ),
    ),
    (
        "Computer Vision",
        (
            "computer vision",
            "image recognition",
            "image classification",
            "object detection",
            "semantic segmentation",
            "image segmentation",
            "visual recognition",
            "face recognition",
        ),
    ),
    (
        "Computational Linguistics",
        (
            "natural language processing",
            "natural language",
            "language model",
            "machine translation",
            "speech recognition",
            "text classification",
            "named entity recognition",
        ),
    ),
    (
        "Machine Learning",
        (
            "machine learning",
            "deep learning",
            "neural network",
            "artificial intelligence",
            "reinforcement learning",
            "supervised learning",
            "unsupervised learning",
            "classification",
            "clustering",
            "regression",
            "transformer",
            "gradient descent",
            "predictive modeling",
        ),
    ),
    (
        "Biomedicine",
        (
            "biomedicine",
            "medicine",
            "medical",
            "clinical",
            "patient",
            "patients",
            "disease",
            "cancer",
            "tumor",
            "therapy",
            "treatment",
            "drug",
            "pharmacology",
            "toxicity",
            "diagnosis",
            "protein",
            "proteins",
            "gene",
            "genes",
            "genome",
            "cell",
            "cells",
            "virus",
            "infection",
            "hospital",
            "mortality",
            "syndrome",
        ),
    ),
    ("Physics", ("physics", "quantum", "particle", "relativity", "thermodynamics", "condensed matter")),
    ("Mathematics", ("mathematics", "theorem", "topology", "algebra", "combinatorics", "probability theory")),
    ("Chemistry", ("chemistry", "chemical", "molecule", "molecular", "catalyst", "polymer", "reaction")),
)

ARXIV_CATEGORY_DOMAINS: dict[str, str] = {
    "cs.ai": "Artificial Intelligence",
    "cs.lg": "Machine Learning",
    "stat.ml": "Machine Learning",
    "cs.cv": "Computer Vision",
    "cs.cl": "Computational Linguistics",
    "cs.ir": "Information Retrieval",
    "cs.dc": "Distributed Systems",
    "cs.ds": "Data Structures",
    "cs.db": "Databases",
    "cs.os": "Operating Systems",
    "cs.se": "Software Engineering",
    "cs.si": "Social and Information Networks",
    "cs.ro": "Robotics",
    "cs.ne": "Neural and Evolutionary Computing",
    "eess.sy": "Systems and Control",
    "eess.sp": "Signal Processing",
    "eess.iv": "Image and Video Processing",
}

ARXIV_CATEGORY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("math.", "Mathematics"),
    ("math-", "Mathematics"),
    ("physics.", "Physics"),
    ("astro-ph", "Astrophysics"),
    ("cond-mat", "Condensed Matter"),
    ("nucl-", "Nuclear Physics"),
    ("hep-", "High Energy Physics"),
    ("nlin.", "Nonlinear Sciences"),
    ("q-bio", "Quantitative Biology"),
    ("q-fin", "Quantitative Finance"),
    ("stat.", "Statistics"),
    ("econ.", "Economics"),
)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = _text_value(value) if not isinstance(value, str) else value
    text = html.unescape(text)
    text = XML_TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _text_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [_text_value(item) for item in value]
        return " ".join(part for part in parts if part)
    if isinstance(value, Mapping):
        for key in TEXT_KEYS:
            if key in value:
                rendered = _text_value(value[key])
                if rendered:
                    return rendered
        for key in ("AbstractText", "abstractText", "abstract_text", "ArticleTitle", "Title", "title", "summary"):
            if key in value:
                rendered = _text_value(value[key])
                if rendered:
                    return rendered
        return ""
    return str(value)


def _get(mapping: Any, *names: str) -> Any:
    if not isinstance(mapping, Mapping):
        return None
    for name in names:
        if name in mapping:
            return mapping[name]
    folded = {key.casefold(): value for key, value in mapping.items() if isinstance(key, str)}
    for name in names:
        if name.casefold() in folded:
            return folded[name.casefold()]
    return None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _unique(values: Iterable[Any]) -> tuple[str, ...]:
    seen: dict[str, str] = {}
    for value in values:
        if isinstance(value, str):
            rendered = _clean_text(value)
        else:
            rendered = _clean_text(_text_value(value))
        if rendered and rendered.casefold() not in seen:
            seen[rendered.casefold()] = rendered
    return tuple(seen.values())


def _stable_id(prefix: str, *parts: str) -> str:
    raw = "|".join(parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _prune(mapping: Mapping[str, Any]) -> dict[str, Any]:
    pruned: dict[str, Any] = {}
    for key, value in mapping.items():
        if value is None or value == "" or value == [] or value == () or value == {}:
            continue
        pruned[key] = value
    return pruned


def _existing_path(value: str | Path) -> Path | None:
    try:
        path = Path(value)
    except (OSError, ValueError):
        return None
    try:
        return path if path.exists() else None
    except OSError:
        return None


def _json_from_source(source: JsonSource) -> Any:
    if isinstance(source, Mapping):
        return source
    if isinstance(source, list):
        return source
    if isinstance(source, bytes):
        return json.loads(source.decode("utf-8"))
    if isinstance(source, Path):
        return json.loads(source.read_text(encoding="utf-8"))
    if isinstance(source, str):
        stripped = source.strip()
        if not stripped:
            return []
        if stripped[0] in "[{":
            return json.loads(stripped)
        path = _existing_path(source)
        if path is not None:
            return json.loads(path.read_text(encoding="utf-8"))
        return json.loads(stripped)
    if hasattr(source, "read"):
        payload = source.read()
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8")
        return json.loads(payload)
    raise TypeError(f"Unsupported JSON source type: {type(source).__name__}")


def _abstract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, list):
        parts = [_abstract_text(item) for item in value]
        return _clean_text(" ".join(part for part in parts if part))
    if isinstance(value, Mapping):
        label = _clean_text(
            _text_value(
                _get(
                    value,
                "Label",
                "label",
                "@Label",
                "@label",
                "NlmCategory",
                "nlmCategory",
                "nlm_category",
                "@NlmCategory",
                "@nlmCategory",
                "@nlm_category",
                "Section",
                "section",
                )
            )
        )
        raw = _get(
            value,
            "#text",
            "text",
            "value",
            "$",
            "_",
            "content",
            "AbstractText",
            "abstractText",
            "abstract_text",
            "abstract",
            "summary",
        )
        rendered = _abstract_text(raw)
        if not rendered:
            for key, child in value.items():
                if isinstance(key, str) and key.casefold() in METADATA_KEYS:
                    continue
                if isinstance(key, str) and key.casefold() in {"label", "nlmcategory"}:
                    continue
                rendered = _abstract_text(child)
                if rendered:
                    break
        if label and rendered:
            return _clean_text(f"{label}: {rendered}")
        return rendered
    return _clean_text(str(value))


def _author_name(author: Any) -> str:
    if author is None:
        return ""
    if isinstance(author, str):
        return _clean_text(author)
    if isinstance(author, list):
        if len(author) >= 2 and all(isinstance(part, str) for part in author[:2]):
            last = _clean_text(author[0])
            first = _clean_text(author[1])
            suffix = _clean_text(author[2]) if len(author) >= 3 else ""
            return _clean_text(" ".join(part for part in (first, last, suffix) if part))
        return _clean_text(_text_value(author))
    if not isinstance(author, Mapping):
        return _clean_text(str(author))
    name = _get(author, "name", "Name", "full_name", "fullName", "display_name", "displayName")
    if name:
        return _clean_text(_text_value(name))
    collective = _get(author, "CollectiveName", "collectiveName", "collective_name", "organization", "Organization")
    if collective:
        return _clean_text(_text_value(collective))
    last = _clean_text(
        _text_value(
            _get(author, "LastName", "lastName", "last_name", "surname", "Surname", "family", "familyName", "FamilyName")
        )
    )
    first = _clean_text(
        _text_value(
            _get(
                author,
                "ForeName",
                "foreName",
                "fore_name",
                "FirstName",
                "firstName",
                "first_name",
                "given",
                "givenName",
                "GivenName",
            )
        )
    )
    initials = _clean_text(_text_value(_get(author, "Initials", "initials", "initial", "Initial")))
    suffix = _clean_text(_text_value(_get(author, "Suffix", "suffix")))
    leading = first or initials
    return _clean_text(" ".join(part for part in (leading, last, suffix) if part))


def _split_author_string(value: str) -> list[str]:
    stripped = _clean_text(value)
    if not stripped:
        return []
    if ";" in stripped:
        return [part.strip() for part in stripped.split(";") if part.strip()]
    if re.search(r"\s+and\s+", stripped, flags=re.IGNORECASE):
        normalized = re.sub(r",\s*and\s+", " and ", stripped, flags=re.IGNORECASE)
        return [part.strip() for part in re.split(r"\s+and\s+", normalized, flags=re.IGNORECASE) if part.strip()]
    return [stripped]


def _authors(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return _unique(_split_author_string(value))
    items = _as_list(value)
    names: list[str] = []
    for item in items:
        name = _author_name(item)
        if name:
            names.append(name)
    return _unique(names)


def _extract_year(value: Any, _depth: int = 0) -> int:
    if value is None or _depth > 5:
        return 0
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if 1000 <= value <= 2999 else 0
    if isinstance(value, float):
        return _extract_year(int(value), _depth + 1)
    if isinstance(value, str):
        match = YEAR_RE.search(value)
        return int(match.group(1)) if match else 0
    if isinstance(value, list):
        for item in value:
            year = _extract_year(item, _depth + 1)
            if year:
                return year
        return 0
    if isinstance(value, Mapping):
        for key in ("Year", "year", "PubYear", "pubYear", "pubyear"):
            if key in value:
                year = _extract_year(value[key], _depth + 1)
                if year:
                    return year
        for key in (
            "PubDate",
            "pubDate",
            "pubdate",
            "published",
            "Published",
            "published_date",
            "publishedDate",
            "created",
            "Created",
            "created_at",
            "createdAt",
            "DateCreated",
            "DateCompleted",
            "EPubDate",
            "epubdate",
            "epublished",
            "sortpubdate",
            "SortPubDate",
            "ArticleDate",
            "articleDate",
            "MedlineDate",
            "medlineDate",
            "Date",
            "date",
            "updated",
            "Updated",
            "update_date",
        ):
            if key in value:
                year = _extract_year(value[key], _depth + 1)
                if year:
                    return year
        for child in value.values():
            year = _extract_year(child, _depth + 1)
            if year:
                return year
    return 0


def _raw_date(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, list):
        for item in value:
            rendered = _raw_date(item)
            if rendered:
                return rendered
        return ""
    if isinstance(value, Mapping):
        rendered = _text_value(value)
        if rendered:
            return _clean_text(rendered)
        for key in ("PubDate", "pubDate", "pubdate", "Published", "published", "ArticleDate", "articleDate"):
            if key in value:
                rendered = _raw_date(value[key])
                if rendered:
                    return rendered
        parts: list[str] = []
        for key in ("Year", "Month", "Day"):
            part = _clean_text(_text_value(_get(value, key)))
            if part:
                parts.append(part)
        if parts:
            return " ".join(parts)
        medline = _clean_text(_text_value(_get(value, "MedlineDate", "medlineDate")))
        return medline
    return _clean_text(str(value))


def _contains_term(haystack: str, needle: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(needle.casefold()) + r"(?![a-z0-9])"
    return re.search(pattern, haystack) is not None


def _arxiv_category_domain(category: str) -> str | None:
    key = _clean_text(category).casefold()
    if not key:
        return None
    if key in ARXIV_CATEGORY_DOMAINS:
        return ARXIV_CATEGORY_DOMAINS[key]
    if key == "cs":
        return "Computer Science"
    if key == "math":
        return "Mathematics"
    if key == "physics":
        return "Physics"
    if key == "stat":
        return "Statistics"
    if key == "eess":
        return "Electrical Engineering and Systems Science"
    if key == "econ":
        return "Economics"
    for prefix, domain in ARXIV_CATEGORY_PREFIXES:
        if key.startswith(prefix):
            return domain
    if key.startswith("cs."):
        return "Computer Science"
    return None


def _infer_domain(
    *,
    source: str,
    title: str,
    abstract: str,
    terms: Iterable[str] = (),
    categories: Iterable[str] = (),
    journal: str = "",
    fallback: str,
) -> tuple[str, str]:
    category_list = [_clean_text(category) for category in categories if _clean_text(category)]
    term_list = [_clean_text(term) for term in terms if _clean_text(term)]
    haystack = " ".join([title, abstract, journal, *term_list, *category_list]).casefold()
    for domain, needles in DOMAIN_RULES:
        for needle in needles:
            if _contains_term(haystack, needle):
                return domain, f"keyword:{needle}"
    if source == SOURCE_ARXIV:
        for category in category_list:
            domain = _arxiv_category_domain(category)
            if domain:
                return domain, f"arxiv_category:{category}"
    return fallback, "source_fallback"


def _collect_by_key(value: Any, key_names: set[str], _depth: int = 0) -> list[Any]:
    if _depth > 8:
        return []
    found: list[Any] = []
    wanted = {name.casefold() for name in key_names}
    if isinstance(value, Mapping):
        for key, child in value.items():
            if isinstance(key, str) and key.casefold() in wanted:
                found.append(child)
            found.extend(_collect_by_key(child, key_names, _depth + 1))
    elif isinstance(value, list):
        for child in value:
            found.extend(_collect_by_key(child, key_names, _depth + 1))
    return found


def _flatten_collected(value: Any, key_names: set[str]) -> list[Any]:
    flattened: list[Any] = []
    for item in _collect_by_key(value, key_names):
        flattened.extend(_as_list(item))
    return flattened


def _pubmed_articles(data: Any) -> list[Mapping[str, Any]]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, Mapping)]
    if not isinstance(data, Mapping):
        return []
    articles = _flatten_collected(data, {"pubmedarticle", "pubmedbookarticle"})
    if articles:
        return [item for item in articles if isinstance(item, Mapping)]
    result = _get(data, "result", "Result")
    if isinstance(result, Mapping):
        uids = [_text_value(uid) for uid in _as_list(_get(result, "uids", "UIDs"))]
        keys = [uid for uid in uids if uid]
        if not keys:
            keys = [key for key in result.keys() if isinstance(key, str) and key not in {"uids", "UIDs", "header"}]
        for key in keys:
            item = _get(result, key)
            if isinstance(item, Mapping):
                articles.append(item)
        if articles:
            return [item for item in articles if isinstance(item, Mapping)]
    for key in (
        "articles",
        "papers",
        "records",
        "items",
        "results",
        "data",
        "PubmedArticle",
        "PubmedArticleSet",
        "PubmedBookArticle",
    ):
        value = _get(data, key)
        if value is None:
            continue
        if isinstance(value, Mapping):
            inner = _pubmed_articles(value)
            if inner:
                return inner
        if isinstance(value, list):
            return [item for item in value if isinstance(item, Mapping)]
    if any(_get(data, key) is not None for key in ("MedlineCitation", "medlineCitation", "Article", "article", "PMID", "pmid", "title")):
        return [data]
    if any(_get(data, key) is not None for key in ("abstract", "Abstract", "abstractText", "AbstractText")):
        return [data]
    return []


def _article_id_entries(item: Mapping[str, Any], pubmed_data: Mapping[str, Any]) -> list[Any]:
    sources = [
        _get(item, "ArticleIdList", "articleIdList", "articleids", "articleIds", "article_id_list"),
        _get(item, "ArticleIds", "articleIds", "articleids", "article_ids"),
        _get(pubmed_data, "ArticleIdList", "articleIdList", "articleids", "articleIds", "article_id_list"),
        _get(pubmed_data, "ArticleIds", "articleIds", "articleids", "article_ids"),
    ]
    entries: list[Any] = []
    for source in sources:
        if source is None:
            continue
        if isinstance(source, Mapping):
            inner = _get(source, "ArticleId", "articleId", "articleid", "articleids", "articleIds", "ids")
            entries.extend(_as_list(inner if inner is not None else source))
        else:
            entries.extend(_as_list(source))
    return entries


def _article_id_by_type(item: Mapping[str, Any], pubmed_data: Mapping[str, Any], id_types: set[str]) -> str:
    wanted = {id_type.casefold() for id_type in id_types}
    for entry in _article_id_entries(item, pubmed_data):
        if isinstance(entry, str):
            continue
        if not isinstance(entry, Mapping):
            continue
        id_type = _clean_text(
            _text_value(
                _get(entry, "IdType", "idType", "idtype", "id_type", "@IdType", "@idType", "@idtype", "type", "name")
            )
        ).casefold()
        if id_type not in wanted:
            continue
        value = _text_value(_get(entry, "Value", "value", "@Value", "@value", "#text", "$", "_", "id", "ID"))
        if value:
            return _clean_text(value)
    return ""


def _extract_doi(value: Any) -> str:
    rendered = _clean_text(_text_value(value))
    if not rendered:
        return ""
    match = DOI_RE.search(rendered)
    if match:
        return match.group(0).rstrip(".,;")
    if rendered.casefold().startswith("doi:"):
        remainder = rendered[4:].strip()
        match = DOI_RE.search(remainder)
        if match:
            return match.group(0).rstrip(".,;")
    return ""


def _pubmed_doi(item: Mapping[str, Any], article: Mapping[str, Any], pubmed_data: Mapping[str, Any]) -> str:
    candidates = [
        _get(article, "DOI", "doi", "Doi"),
        _get(item, "DOI", "doi", "Doi"),
        _article_id_by_type(item, pubmed_data, {"doi"}),
    ]
    elocation = _get(article, "ELocationID", "eLocationID", "elocationid", "ELocationId") or _get(item, "ELocationID", "elocationid")
    for location in _as_list(elocation):
        if isinstance(location, Mapping):
            eid_type = _clean_text(
                _text_value(
                    _get(location, "EIdType", "eIdType", "eidtype", "@EIdType", "@eIdType", "@eidtype", "IdType", "idtype", "type")
                )
            ).casefold()
            if eid_type == "doi":
                candidates.insert(0, _text_value(location))
        elif isinstance(location, str) and DOI_RE.search(location):
            candidates.append(location)
    for candidate in candidates:
        rendered = _extract_doi(candidate)
        if rendered:
            return rendered
    return ""


def _journal_name(article: Mapping[str, Any], item: Mapping[str, Any]) -> str:
    journal = _get(article, "Journal", "journal") or _get(item, "Journal", "journal") or {}
    candidates = [
        _get(journal, "Title", "title", "JournalTitle", "journalTitle", "name", "Name"),
        _get(journal, "ISOAbbreviation", "isoAbbreviation", "iso_abbreviation"),
        _get(item, "fulljournalname", "fullJournalName", "source", "Source", "journal", "Journal", "journal_name"),
        _get(article, "JournalTitle", "journalTitle", "journal_name"),
    ]
    for candidate in candidates:
        rendered = _clean_text(_text_value(candidate))
        if rendered:
            return rendered
    return ""


def _pubmed_concepts(item: Mapping[str, Any], article: Mapping[str, Any]) -> tuple[str, ...]:
    concepts: list[str] = []
    concepts.extend(_flatten_collected(item, {"descriptorname", "descriptor"}))
    concepts.extend(_flatten_collected(item, {"keyword"}))
    concepts.extend(_flatten_collected(article, {"keyword"}))
    for key in ("mesh_terms", "meshTerms", "MeshTerms", "mesh", "Mesh", "keywords", "Keywords", "keyword", "Keyword", "concepts"):
        value = _get(item, key) or _get(article, key)
        if value is not None:
            concepts.extend(_as_list(value))
    return _unique(concepts)


def _pubmed_to_record(item: Mapping[str, Any], source_format: str = PUBMED_FORMAT) -> PaperRecord:
    medline = _get(item, "MedlineCitation", "medlineCitation", "medline_citation", "medline") or {}
    article = _get(medline, "Article", "article") or _get(item, "Article", "article") or item
    if not isinstance(medline, Mapping):
        medline = {}
    if not isinstance(article, Mapping):
        article = item
    pubmed_data = _get(item, "PubmedData", "pubmedData", "pubmed_data") or {}
    if not isinstance(pubmed_data, Mapping):
        pubmed_data = {}
    journal = _get(article, "Journal", "journal") or _get(item, "Journal", "journal") or {}
    if not isinstance(journal, Mapping):
        journal = {}
    journal_issue = _get(journal, "JournalIssue", "journalIssue", "journal_issue") or {}
    if not isinstance(journal_issue, Mapping):
        journal_issue = {}

    title = _clean_text(
        _text_value(
            _get(article, "ArticleTitle", "articleTitle", "article_title", "Title", "title")
            or _get(item, "ArticleTitle", "articleTitle", "article_title", "Title", "title")
            or ""
        )
    )
    abstract_sources = [
        _get(article, "Abstract", "abstract"),
        _get(article, "AbstractText", "abstractText", "abstract_text"),
        _get(item, "Abstract", "abstract"),
        _get(item, "AbstractText", "abstractText", "abstract_text", "abstract", "summary", "Summary"),
    ]
    abstract_obj = _get(article, "Abstract", "abstract") or {}
    if isinstance(abstract_obj, Mapping):
        abstract_sources.insert(1, _get(abstract_obj, "AbstractText", "abstractText", "abstract_text", "text", "#text"))
    abstract = ""
    for candidate in abstract_sources:
        rendered = _abstract_text(candidate)
        if rendered:
            abstract = rendered
            break

    pmid = _clean_text(
        _text_value(
            _get(medline, "PMID", "pmid", "PubMedId", "pubmedId", "pubmed_id")
            or _get(item, "PMID", "pmid", "PubMedId", "pubmedId", "pubmed_id", "uid", "id", "ID")
            or _article_id_by_type(item, pubmed_data, {"pubmed", "pubmedid", "pmid"})
            or ""
        )
    )
    doi = _pubmed_doi(item, article, pubmed_data)
    journal_name = _journal_name(article, item)
    concepts = _pubmed_concepts(item, article)
    published_candidates = [
        _get(article, "ArticleDate", "articleDate", "article_date"),
        _get(journal_issue, "PubDate", "pubDate", "pubdate", "PublicationDate", "publicationDate"),
        _get(article, "PubDate", "pubDate", "pubdate", "Published", "published"),
        _get(item, "PubDate", "pubDate", "pubdate", "published", "Published", "epubdate", "EPubDate", "sortpubdate"),
        _get(medline, "DateCreated", "DateCompleted", "DateRevised"),
    ]
    year = 0
    for candidate in published_candidates:
        year = _extract_year(candidate)
        if year:
            break
    if not year:
        year = _extract_year(item)
    published_raw = ""
    for candidate in published_candidates:
        published_raw = _raw_date(candidate)
        if published_raw:
            break
    epublished_raw = _raw_date(_get(item, "epubdate", "EPubDate", "epublished") or _get(article, "EPubDate", "epubdate"))
    publication_types = _unique(
        _flatten_collected(item, {"pubtype", "publicationtype", "publication_type"})
        + _flatten_collected(article, {"pubtype", "publicationtype", "publication_type"})
        + _as_list(_get(item, "pubtype", "pubType", "publication_types"))
        + _as_list(_get(article, "PublicationType", "publicationType", "publication_type"))
    )
    mesh_terms = _unique(_flatten_collected(item, {"descriptorname"}))
    keyword_terms = _unique(_flatten_collected(item, {"keyword"}))
    authors = _authors(
        _get(_get(article, "AuthorList", "authorList", "author_list") or {}, "Author", "author", "authors")
        or _get(article, "AuthorList", "authorList", "author_list", "Authors", "authors", "Author", "author")
        or _get(item, "authors", "Authors", "author", "Author", "authorList", "AuthorList")
        or _get(item, "authors_parsed", "authorsParsed")
    )

    domain, domain_rule = _infer_domain(
        source=SOURCE_PUBMED,
        title=title,
        abstract=abstract,
        terms=concepts,
        journal=journal_name,
        fallback="Biomedicine",
    )
    paper_id = pmid or doi or _stable_id("pubmed", title, abstract)
    source_url = ""
    if pmid:
        source_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    elif doi:
        source_url = f"https://doi.org/{doi}"
    provenance = _prune(
        {
            "source": SOURCE_PUBMED,
            "source_format": source_format,
            "source_id": pmid or doi or paper_id,
            "original_id": pmid,
            "paper_id_scheme": "pmid" if pmid else ("doi" if doi else "generated"),
            "source_url": source_url,
            "pmid": pmid,
            "doi": doi,
            "pmc": _article_id_by_type(item, pubmed_data, {"pmc", "pmcid", "pmc-id", "pmc_id"}),
            "journal": journal_name,
            "published": published_raw,
            "epublished": epublished_raw,
            "year": year,
            "publication_types": list(publication_types),
            "mesh_terms": list(mesh_terms),
            "keywords": list(keyword_terms),
            "domain_rule": domain_rule,
        }
    )
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        domain=domain,
        year=year,
        authors=authors,
        abstract=abstract,
        concepts=concepts,
        provenance=provenance,
    )


def _local(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    if ":" in tag:
        return tag.split(":", 1)[-1]
    return tag


def _children_local(element: ET.Element, name: str) -> list[ET.Element]:
    wanted = name.casefold()
    return [child for child in list(element) if _local(child.tag).casefold() == wanted]


def _element_text(element: ET.Element) -> str:
    return "".join(element.itertext())


def _child_text(element: ET.Element, *names: str) -> str:
    wanted = {name.casefold() for name in names}
    for child in element.iter():
        if child is element:
            continue
        if _local(child.tag).casefold() in wanted:
            rendered = _clean_text(_element_text(child))
            if rendered:
                return rendered
    return ""


def _xml_from_source(source: AtomSource) -> ET.Element:
    if isinstance(source, ET.Element):
        return source
    if isinstance(source, bytes):
        return ET.fromstring(source)
    if isinstance(source, Path):
        return ET.fromstring(source.read_bytes())
    if isinstance(source, str):
        stripped = source.strip()
        if not stripped:
            raise ValueError("Empty Atom document")
        if stripped.startswith("<"):
            return ET.fromstring(stripped)
        path = _existing_path(source)
        if path is not None:
            return ET.fromstring(path.read_bytes())
        return ET.fromstring(stripped)
    raise TypeError(f"Unsupported Atom source type: {type(source).__name__}")


def _arxiv_id_from_url(value: str) -> str:
    rendered = _clean_text(value)
    if not rendered:
        return ""
    rendered = rendered.strip()
    rendered = re.sub(r"^https?://(export\.)?arxiv\.org/(abs|pdf|format)/", "", rendered, flags=re.IGNORECASE)
    rendered = re.sub(r"^https?://(export\.)?arxiv\.org/", "", rendered, flags=re.IGNORECASE)
    rendered = rendered.removeprefix("arXiv:")
    rendered = rendered.removeprefix("arxiv:")
    rendered = rendered.split("?", 1)[0].split("#", 1)[0]
    if rendered.casefold().endswith(".pdf"):
        rendered = rendered[:-4]
    return rendered.strip("/")


def _arxiv_version(arxiv_id: str) -> str:
    match = ARXIV_VERSION_RE.search(arxiv_id)
    return match.group(1) if match else ""


def _arxiv_base_id(arxiv_id: str) -> str:
    return ARXIV_VERSION_RE.sub("", arxiv_id)


def _category_term(value: Any) -> str:
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, Mapping):
        rendered = _text_value(
            _get(value, "@term", "term", "value", "#text", "name", "label", "category", "Category", "arxiv:category")
        )
        return _clean_text(rendered)
    return _clean_text(str(value)) if value is not None else ""


def _category_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if re.search(r"[;,]", stripped):
            return [part.strip() for part in re.split(r"[;,\s]+", stripped) if part.strip()]
        return [part.strip() for part in stripped.split() if part.strip()]
    categories: list[str] = []
    for item in _as_list(value):
        rendered = _category_term(item)
        if rendered:
            categories.append(rendered)
    return categories


def _arxiv_categories(entry: Mapping[str, Any] | ET.Element) -> tuple[str, ...]:
    categories: list[str] = []
    if isinstance(entry, ET.Element):
        for child in _children_local(entry, "category"):
            term = child.attrib.get("term") or child.attrib.get("value") or _element_text(child)
            if term:
                categories.append(_clean_text(term))
        for child in _children_local(entry, "tag"):
            term = child.attrib.get("term") or _element_text(child)
            if term:
                categories.append(_clean_text(term))
    else:
        for key in ("categories", "Categories", "category", "Category", "tags", "Tags"):
            value = _get(entry, key)
            if value is not None:
                categories.extend(_category_list(value))
    return _unique(categories)


def _arxiv_primary_category(entry: Mapping[str, Any] | ET.Element) -> str:
    if isinstance(entry, ET.Element):
        for name in ("primary_category", "primaryCategory", "primary-category"):
            for child in _children_local(entry, name):
                term = child.attrib.get("term") or child.attrib.get("value") or _element_text(child)
                if term:
                    return _clean_text(term)
        return ""
    value = _get(entry, "primary_category", "primaryCategory", "primary-category", "primaryCategoryTerm", "primary_category_term")
    if value is None:
        value = _get(entry, "arxiv:primary_category", "arxiv:primaryCategory")
    return _category_term(value)


def _arxiv_links(entry: Mapping[str, Any] | ET.Element) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    if isinstance(entry, ET.Element):
        for link in _children_local(entry, "link"):
            links.append({key: _clean_text(value) for key, value in link.attrib.items()})
        return links
    raw_links = _get(entry, "links", "Links", "link", "Link") or []
    for link in _as_list(raw_links):
        if isinstance(link, Mapping):
            rendered_link: dict[str, str] = {}
            for key, value in link.items():
                rendered_key = str(key)
                if rendered_key.startswith("@"):
                    rendered_key = rendered_key[1:]
                rendered_link[rendered_key] = _clean_text(_text_value(value))
            links.append(rendered_link)
        elif isinstance(link, str):
            links.append({"href": link})
    return links


def _arxiv_pdf_url(entry: Mapping[str, Any] | ET.Element, arxiv_id: str, links: list[dict[str, str]]) -> str:
    if isinstance(entry, Mapping):
        pdf = _clean_text(_text_value(_get(entry, "pdf_url", "pdfUrl", "pdf", "PDF")))
        if pdf:
            return pdf
    for link in links:
        href = link.get("href") or link.get("url") or link.get("value") or ""
        title = (link.get("title") or "").casefold()
        rel = (link.get("rel") or "").casefold()
        link_type = (link.get("type") or "").casefold()
        if title == "pdf" or link_type == "application/pdf" or (rel == "related" and ".pdf" in href):
            if href:
                return href
    if arxiv_id:
        return f"https://arxiv.org/pdf/{arxiv_id}"
    return ""


def _arxiv_source_url(entry: Mapping[str, Any] | ET.Element, arxiv_id: str, links: list[dict[str, str]]) -> str:
    if isinstance(entry, Mapping):
        for key in ("source_url", "sourceUrl", "html_url", "htmlUrl", "url", "URL", "link", "Link"):
            value = _get(entry, key)
            if isinstance(value, str) and value.strip():
                return _clean_text(value)
    for link in links:
        href = link.get("href") or link.get("url") or ""
        rel = (link.get("rel") or "").casefold()
        link_type = (link.get("type") or "").casefold()
        if href and (rel in {"alternate", ""}) and link_type in {"text/html", ""}:
            return href
    if arxiv_id:
        return f"https://arxiv.org/abs/{arxiv_id}"
    return ""


def _arxiv_record_from_mapping(entry: Mapping[str, Any], source_format: str = ARXIV_JSON_FORMAT) -> PaperRecord:
    raw_id = _clean_text(
        _text_value(
            _get(entry, "id", "ID", "arxiv_id", "arxivId", "arxiv-id", "paper_id", "paperId", "entry_id", "entryId")
            or _get(entry, "identifier", "Identifier", "link", "Link", "url", "URL")
            or ""
        )
    )
    arxiv_id = _arxiv_id_from_url(raw_id)
    title = _clean_text(_text_value(_get(entry, "title", "Title", "name", "Name") or ""))
    abstract = _clean_text(
        _text_value(
            _get(entry, "summary", "Summary", "abstract", "Abstract", "abstractText", "abstract_text", "description", "Description")
            or ""
        )
    )
    published = _clean_text(
        _text_value(
            _get(entry, "published", "Published", "published_date", "publishedDate", "created", "Created", "created_at", "createdAt")
            or _get(entry, "pubdate", "pubDate", "date", "Date")
            or ""
        )
    )
    if not published:
        versions = _as_list(_get(entry, "versions", "Versions"))
        if versions and isinstance(versions[0], Mapping):
            published = _clean_text(_text_value(_get(versions[0], "created", "Created", "date", "Date", "published")))
    updated = _clean_text(_text_value(_get(entry, "updated", "Updated", "updated_at", "updatedAt", "update_date") or ""))
    year = _extract_year(published) or _extract_year(updated) or _extract_year(entry)
    categories = list(_arxiv_categories(entry))
    primary_category = _arxiv_primary_category(entry)
    if not primary_category and categories:
        primary_category = categories[0]
    if primary_category and primary_category not in categories:
        categories.insert(0, primary_category)
    links = _arxiv_links(entry)
    source_url = _arxiv_source_url(entry, arxiv_id, links)
    pdf_url = _arxiv_pdf_url(entry, arxiv_id, links)
    journal_ref = _clean_text(
        _text_value(
            _get(entry, "journal_ref", "journalRef", "journal-ref", "journal", "Journal", "journalName", "journal_name") or ""
        )
    )
    comment = _clean_text(_text_value(_get(entry, "comment", "Comment", "comments", "Comments") or ""))
    doi = _extract_doi(_get(entry, "doi", "DOI", "arxiv:doi", "arxiv_doi") or "")
    authors_raw = _get(entry, "authors", "Authors", "author", "Author", "author_names", "authorNames")
    if authors_raw is None:
        authors_raw = _get(entry, "authors_parsed", "authorsParsed")
    authors = _authors(authors_raw)
    concepts = _unique(categories)
    domain, domain_rule = _infer_domain(
        source=SOURCE_ARXIV,
        title=title,
        abstract=abstract,
        terms=concepts,
        categories=[*categories, primary_category],
        journal=journal_ref,
        fallback="Science",
    )
    paper_id = arxiv_id or _stable_id("arxiv", title, abstract)
    version = _arxiv_version(arxiv_id)
    provenance = _prune(
        {
            "source": SOURCE_ARXIV,
            "source_format": source_format,
            "source_id": arxiv_id or paper_id,
            "original_id": raw_id,
            "arxiv_id": arxiv_id,
            "base_id": _arxiv_base_id(arxiv_id),
            "version": version,
            "paper_id_scheme": "arxiv" if arxiv_id else "generated",
            "source_url": source_url,
            "pdf_url": pdf_url,
            "doi": doi,
            "journal_ref": journal_ref,
            "comment": comment,
            "categories": categories,
            "primary_category": primary_category,
            "published": published,
            "updated": updated,
            "year": year,
            "domain_rule": domain_rule,
        }
    )
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        domain=domain,
        year=year,
        authors=authors,
        abstract=abstract,
        concepts=concepts,
        provenance=provenance,
    )


def _arxiv_record_from_element(entry: ET.Element, source_format: str = ARXIV_ATOM_FORMAT) -> PaperRecord:
    raw_id = _child_text(entry, "id")
    arxiv_id = _arxiv_id_from_url(raw_id)
    title = _child_text(entry, "title")
    abstract = _child_text(entry, "summary", "abstract", "content")
    published = _child_text(entry, "published", "created", "issued", "date")
    updated = _child_text(entry, "updated", "modified")
    year = _extract_year(published) or _extract_year(updated)
    categories = list(_arxiv_categories(entry))
    primary_category = _arxiv_primary_category(entry)
    if not primary_category and categories:
        primary_category = categories[0]
    if primary_category and primary_category not in categories:
        categories.insert(0, primary_category)
    authors: list[str] = []
    for author in _children_local(entry, "author"):
        name = _child_text(author, "name") or _clean_text(_element_text(author))
        if name:
            authors.append(name)
    links = _arxiv_links(entry)
    source_url = _arxiv_source_url(entry, arxiv_id, links)
    pdf_url = _arxiv_pdf_url(entry, arxiv_id, links)
    journal_ref = _child_text(entry, "journal_ref", "journal-ref", "journal")
    comment = _child_text(entry, "comment", "comments")
    doi = _extract_doi(_child_text(entry, "doi", "DOI"))
    concepts = _unique(categories)
    domain, domain_rule = _infer_domain(
        source=SOURCE_ARXIV,
        title=title,
        abstract=abstract,
        terms=concepts,
        categories=[*categories, primary_category],
        journal=journal_ref,
        fallback="Science",
    )
    paper_id = arxiv_id or _stable_id("arxiv", title, abstract)
    version = _arxiv_version(arxiv_id)
    provenance = _prune(
        {
            "source": SOURCE_ARXIV,
            "source_format": source_format,
            "source_id": arxiv_id or paper_id,
            "original_id": raw_id,
            "arxiv_id": arxiv_id,
            "base_id": _arxiv_base_id(arxiv_id),
            "version": version,
            "paper_id_scheme": "arxiv" if arxiv_id else "generated",
            "source_url": source_url,
            "pdf_url": pdf_url,
            "doi": doi,
            "journal_ref": journal_ref,
            "comment": comment,
            "categories": categories,
            "primary_category": primary_category,
            "published": published,
            "updated": updated,
            "year": year,
            "domain_rule": domain_rule,
        }
    )
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        domain=domain,
        year=year,
        authors=_unique(authors),
        abstract=abstract,
        concepts=concepts,
        provenance=provenance,
    )


def _arxiv_json_entries(data: Any) -> list[Mapping[str, Any]]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, Mapping)]
    if not isinstance(data, Mapping):
        return []
    for key in ("entries", "results", "items", "papers", "articles", "data"):
        value = _get(data, key)
        if value is not None:
            entries = _arxiv_json_entries(value)
            if entries:
                return entries
    feed = _get(data, "feed", "Feed")
    if isinstance(feed, Mapping):
        entries = _arxiv_json_entries(feed)
        if entries:
            return entries
        for key in ("entry", "entries", "results", "items"):
            value = _get(feed, key)
            if value is not None:
                entries = _arxiv_json_entries(value)
                if entries:
                    return entries
    for key in ("entry", "Entry"):
        value = _get(data, key)
        if value is not None:
            entries = _arxiv_json_entries(value)
            if entries:
                return entries
    if any(
        _get(data, key) is not None
        for key in ("id", "ID", "arxiv_id", "arxivId", "title", "Title", "summary", "Summary", "abstract", "Abstract")
    ):
        return [data]
    return []


def load_pubmed_json(source: JsonSource) -> list[PaperRecord]:
    """Load PubMed E-utilities JSON exports into normalized PaperRecord entries."""
    data = _json_from_source(source)
    return [_pubmed_to_record(item, PUBMED_FORMAT) for item in _pubmed_articles(data)]


def load_pubmed_eutils_json(source: JsonSource) -> list[PaperRecord]:
    """Alias for load_pubmed_json for PubMed E-utilities JSON exports."""
    return load_pubmed_json(source)


def normalize_pubmed_json(source: JsonSource) -> list[PaperRecord]:
    """Alias for load_pubmed_json."""
    return load_pubmed_json(source)


def load_arxiv_json(source: JsonSource) -> list[PaperRecord]:
    """Load arXiv API JSON exports into normalized PaperRecord entries."""
    data = _json_from_source(source)
    return [_arxiv_record_from_mapping(item, ARXIV_JSON_FORMAT) for item in _arxiv_json_entries(data)]


def normalize_arxiv_json(source: JsonSource) -> list[PaperRecord]:
    """Alias for load_arxiv_json."""
    return load_arxiv_json(source)


def load_arxiv_atom(source: AtomSource) -> list[PaperRecord]:
    """Load arXiv API Atom XML exports into normalized PaperRecord entries."""
    root = _xml_from_source(source)
    entries = [element for element in root.iter() if _local(element.tag).casefold() == "entry"]
    return [_arxiv_record_from_element(entry, ARXIV_ATOM_FORMAT) for entry in entries]


def normalize_arxiv_atom(source: AtomSource) -> list[PaperRecord]:
    """Alias for load_arxiv_atom."""
    return load_arxiv_atom(source)


def load_abstract_batch(
    *,
    pubmed_json: JsonSource | None = None,
    arxiv_json: JsonSource | None = None,
    arxiv_atom: AtomSource | None = None,
) -> list[PaperRecord]:
    """Load a mixed batch of PubMed JSON, arXiv JSON, and arXiv Atom exports."""
    records: list[PaperRecord] = []
    if pubmed_json is not None:
        records.extend(load_pubmed_json(pubmed_json))
    if arxiv_json is not None:
        records.extend(load_arxiv_json(arxiv_json))
    if arxiv_atom is not None:
        records.extend(load_arxiv_atom(arxiv_atom))
    return records


def load_abstracts(
    pubmed_json: JsonSource | None = None,
    arxiv_json: JsonSource | None = None,
    arxiv_atom: AtomSource | None = None,
) -> list[PaperRecord]:
    """Alias for load_abstract_batch with positional-friendly arguments."""
    return load_abstract_batch(pubmed_json=pubmed_json, arxiv_json=arxiv_json, arxiv_atom=arxiv_atom)


def infer_domain(
    text: str,
    *,
    source: str = SOURCE_PUBMED,
    categories: Iterable[str] = (),
    terms: Iterable[str] = (),
    fallback: str | None = None,
) -> str:
    """Return a deterministic domain tag for supplied abstract text and metadata."""
    source_fallback = "Biomedicine" if source == SOURCE_PUBMED else "Science"
    domain, _rule = _infer_domain(
        source=source,
        title=text,
        abstract="",
        terms=terms,
        categories=categories,
        fallback=fallback or source_fallback,
    )
    return domain

__all__ = [
    "ARXIV_ATOM_FORMAT",
    "ARXIV_JSON_FORMAT",
    "PUBMED_FORMAT",
    "infer_domain",
    "load_abstract_batch",
    "load_abstracts",
    "load_arxiv_atom",
    "load_arxiv_json",
    "load_pubmed_eutils_json",
    "load_pubmed_json",
    "normalize_arxiv_atom",
    "normalize_arxiv_json",
    "normalize_pubmed_json",
]
