"""Query layer over the Dug knowledge graph (dug-kg-builder v2 build, served by FalkorDB).

Shared by the MCP tools and the REST API in app.py. Every function returns plain JSON-able dicts.

Query rules. Each one was hit on the live graph:
1. Name every node and edge. FalkorDB (module 60201) returns 0 rows when an unnamed edge follows a
   WITH that aggregates over a named one.
2. Start every MATCH from one labeled, indexed node. An unlabeled {id: ...} scans every node (~12 s);
   two indexed filters in one MATCH (c.id IN .. AND s.id IN ..) make the planner walk ~150k has_part edges.
3. Parameters only: user text never goes into a query string. It also lets FalkorDB cache plans.
4. Types come from n.category[0]. labels(n) holds every Biolink ancestor in no useful order.
5. Variable and study ids: match id = 'dbGaP:' + bare OR dug_id = bare. 131k synthetic variable ids are
   URL-encoded in id but raw in dug_id.
6. Full text: every term is required and punctuation is syntax ('-' is NOT), so queries go through
   fts_terms(); on 0 hits retry without stopwords.
7. RESULTSET_SIZE (10000) truncates silently, so page. Aggregation drops ORDER BY, so re-sort in
   Python. sum() returns floats.
8. Filters on the far node ($prog IN v.programs) go in a WITH after the indexed MATCH. Inside the MATCH's
   WHERE they make the planner start from a label scan (asthma: 3.6 ms -> 600 ms).
"""

import asyncio
import os
import re
from urllib.parse import unquote

import httpx
import redis.asyncio as aioredis

GRAPH = os.getenv("REDIS_GRAPH_NAME", "bdc-all-v2")
TIMEOUT_MS = int(os.getenv("DUG_QUERY_TIMEOUT_MS", "5000"))  # the image default (1000 ms) is too tight on a cold cache
NAME_RESOLUTION_URL = "https://name-resolution-sri.renci.org/lookup"
SAPBERT_URL = "https://sap-qdrant.apps.renci.org/annotate/"
HUB = 5000  # concepts linked to more variables than this are mostly noise (Symptom, month, Visit, ...)
PLACEHOLDER = "No Study Description Available"  # 43 studies carry this instead of a description

NOT_CONCEPT = "['biolink:StudyVariable','biolink:Study','biolink:Dataset']"
# Ranking key of a mention edge, lower is better; the order judged in dug-kg-builder/eval/sample.py.
KEY = ("[m.confidence_tier, CASE m.lexical_support WHEN 'exact' THEN 0 WHEN 'token' THEN 1 ELSE 2 END, "
       "coalesce(m.candidate_rank, 99), coalesce(m.program_frequency, 1)]")
EVIDENCE = ("{concept: c.id, concept_name: c.name, matched_spans: m.matched_spans, span_fields: m.span_fields, "
            "lexical_support: m.lexical_support, confidence_tier: m.confidence_tier, candidate_rank: m.candidate_rank, "
            "candidate_count: m.candidate_count, program_frequency: m.program_frequency}")
# Repeated variables (one question per visit) share a description within a study.
REPEAT_KEY = "CASE WHEN v.description IS NULL OR v.description = '' THEN v.id ELSE toLower(v.description) END"
HAS_DESC = f"NOT (s.description IS NULL OR s.description = '' OR s.description = '{PLACEHOLDER}')"
VAR_PROGRAM = "WITH c, m, v WHERE $prog IS NULL OR $prog IN v.programs "
EVIDENCE_FIELDS = ("matched_spans", "span_fields", "lexical_support", "confidence_tier", "candidate_rank",
                   "candidate_count", "program_frequency")
COMPACT_FIELDS = ("via", "concept", "matched_spans", "span_fields", "lexical_support", "confidence_tier", "score",
                  "fts_terms")
EDGE_FIELDS = {"primary_knowledge_source", "aggregator_knowledge_source", "knowledge_level", "agent_type", "negated",
               "qualified_predicate", "has_evidence", "FAERS_llr", "has_percentage", "has_count", "has_total"}

CONCEPT_SEARCH = (
    "CALL db.idx.fulltext.queryNodes('biolink:NamedThing', $q) YIELD node, score "
    f"WHERE NOT node.category[0] IN {NOT_CONCEPT} "
    "WITH node, score, [s IN coalesce(node.synonyms, []) WHERE size(s) <= $maxlen] AS short "
    "RETURN node.id AS id, node.name AS name, node.category[0] AS category, short AS synonyms, score, "
    "toLower(node.name) = $lc OR any(s IN short WHERE toLower(s) = $lc) AS exact "
    "ORDER BY exact DESC, score DESC, id LIMIT 100")
CONCEPT_COUNTS = (
    "UNWIND $ids AS cid MATCH (c:`biolink:NamedThing` {id: cid}) "
    f"WHERE NOT c.category[0] IN {NOT_CONCEPT} "
    "OPTIONAL MATCH (c)<-[m:`biolink:mentions`]-(v:`biolink:StudyVariable`) WHERE m.confidence_tier <= 2 "
    "RETURN cid AS id, c.name AS name, c.category[0] AS category, count(v) AS n_variables")
MENTIONED_BY = ("MATCH (c:`biolink:NamedThing`)<-[m:`biolink:mentions`]-(v:`biolink:StudyVariable`) "
                "WHERE c.id IN $ids AND m.confidence_tier <= $max_tier " + VAR_PROGRAM)
VARIABLE_PAGE = MENTIONED_BY + f"WITH v, min({KEY}) AS best RETURN v.id AS id ORDER BY best, id SKIP $skip LIMIT $limit"
VARIABLE_PAGE_GROUPED = (
    MENTIONED_BY + f"WITH v, min({KEY}) AS best "
    "MATCH (s:`biolink:Study`)-[h:`biolink:has_part`]->(v) "
    f"WITH s.id AS sid, {REPEAT_KEY} AS d, min(best) AS best, collect(v.id) AS vids "
    "WITH sid, d, best, vids ORDER BY best, vids[0] "
    "RETURN vids[0] AS id, size(vids) AS n, vids[0..5] AS ids SKIP $skip LIMIT $limit")
VARIABLE_TOTAL = MENTIONED_BY + "RETURN count(DISTINCT v) AS n"
HYDRATE = (
    "UNWIND $vids AS vid MATCH (v:`biolink:StudyVariable` {id: vid}) "
    "OPTIONAL MATCH (v)-[m:`biolink:mentions`]->(c:`biolink:NamedThing`) "
    "WHERE c.id IN $ids AND m.confidence_tier <= $max_tier "
    f"WITH v, collect(CASE WHEN c IS NULL THEN NULL ELSE {EVIDENCE} END) AS evidence "
    "OPTIONAL MATCH (s:`biolink:Study`)-[h:`biolink:has_part`]->(v) "
    "WITH v, evidence, collect(CASE WHEN s IS NULL THEN NULL ELSE {id: s.id, name: s.name, iri: s.iri} END) AS studies "
    "OPTIONAL MATCH (d:`biolink:Dataset`)-[hd:`biolink:has_part`]->(v) "
    "WITH v, evidence, studies, collect(CASE WHEN d IS NULL THEN NULL ELSE {id: d.id, name: d.name} END) AS datasets "
    "RETURN v.id AS id, v.dug_id AS dug_id, v.name AS name, v.description AS description, v.data_type AS data_type, "
    "v.programs AS programs, v.iri AS iri, studies, datasets[0..3] AS datasets, size(datasets) AS n_datasets, evidence")
VARIABLE_TEXT = (
    "CALL db.idx.fulltext.queryNodes('biolink:StudyVariable', $q) YIELD node, score "
    "WITH node, score WHERE $prog IS NULL OR $prog IN node.programs "
    "WITH node, score ORDER BY score DESC, node.id LIMIT $limit "
    "OPTIONAL MATCH (node)-[m:`biolink:mentions`]->(c:`biolink:NamedThing`) "
    "WITH node, score, count(m) AS n_mentions "
    "OPTIONAL MATCH (s:`biolink:Study`)-[h:`biolink:has_part`]->(node) "
    "RETURN node.id AS id, node.dug_id AS dug_id, node.name AS name, node.description AS description, score, n_mentions, "
    "collect(CASE WHEN s IS NULL THEN NULL ELSE {id: s.id, name: s.name, iri: s.iri} END) AS studies")
STUDY_FIELDS = f"s.id AS id, s.name AS name, s.programs AS programs, s.iri AS iri, {HAS_DESC} AS has_description"
STUDIES_BY_VARIABLES = (
    "MATCH (c:`biolink:NamedThing`)<-[m:`biolink:mentions`]-(v:`biolink:StudyVariable`)<-[h:`biolink:has_part`]-(s:`biolink:Study`) "
    "WHERE c.id IN $ids AND m.confidence_tier <= $max_tier "
    "WITH s, v, m WHERE $prog IS NULL OR $prog IN s.programs "
    f"WITH s, v, min({KEY}) AS best ORDER BY best, v.id "
    "WITH s, count(v) AS n_variables, sum(CASE WHEN best[0] = 1 THEN 1 ELSE 0 END) AS n_tier1, "
    f"collect([v.id, {REPEAT_KEY}])[0..30] AS top "
    f"RETURN {STUDY_FIELDS}, n_variables, n_tier1, top")
STUDY_MENTIONS = (
    "MATCH (c:`biolink:NamedThing`)<-[m:`biolink:mentions`]-(s:`biolink:Study`) "
    "WHERE c.id IN $ids AND m.confidence_tier <= $max_tier "
    "WITH c, m, s WHERE $prog IS NULL OR $prog IN s.programs "
    f"RETURN {STUDY_FIELDS}, collect({EVIDENCE}) AS evidence")
PROGRAM_STUDIES = (
    "MATCH (s:`biolink:Study`) WHERE $prog IN s.programs "
    "MATCH (s)-[h:`biolink:has_part`]->(v:`biolink:StudyVariable`) "
    f"RETURN {STUDY_FIELDS}, count(v) AS n_variables")
STUDY_TEXT = (
    "CALL db.idx.fulltext.queryNodes('biolink:Study', $q) YIELD node, score "
    "RETURN node.id AS id, node.name AS name, node.programs AS programs, node.iri AS iri, score "
    "ORDER BY score DESC, id LIMIT 5")
STUDY_NAME_CONTAINS = (  # catches code-style names the full-text index can't split (C4R_ARIC_HMB-IRB-NPU-MDS)
    "MATCH (s:`biolink:Study`) WHERE toLower(s.name) CONTAINS $lc "
    "RETURN s.id AS id, s.name AS name, s.programs AS programs, s.iri AS iri ORDER BY id LIMIT 5")
COHORT = (
    "UNWIND range(0, size($groups) - 1) AS gi UNWIND $groups[gi] AS cid "
    "MATCH (c:`biolink:NamedThing` {id: cid})<-[m:`biolink:mentions`]-(v:`biolink:StudyVariable`)"
    "<-[h:`biolink:has_part`]-(s:`biolink:Study`) "
    "WHERE m.confidence_tier <= $max_tier "
    "WITH gi, m, v, s WHERE $prog IS NULL OR $prog IN s.programs "
    "WITH s, gi, count(DISTINCT v) AS n_variables, min(m.confidence_tier) AS best_tier, "
    f"collect(DISTINCT [v.id, {REPEAT_KEY}])[0..30] AS sample "
    "WITH s, collect({group: gi, n_variables: n_variables, best_tier: best_tier, sample: sample}) AS per_group "
    "RETURN s.id AS id, s.name AS name, s.programs AS programs, s.iri AS iri, per_group")
GET_VARIABLE = (
    "MATCH (v:`biolink:StudyVariable`) WHERE {where} "
    "OPTIONAL MATCH (s:`biolink:Study`)-[h:`biolink:has_part`]->(v) "
    "WITH v, collect(DISTINCT CASE WHEN s IS NULL THEN NULL ELSE {{id: s.id, name: s.name, iri: s.iri}} END) AS studies "
    "OPTIONAL MATCH (d:`biolink:Dataset`)-[hd:`biolink:has_part`]->(v) "
    "WITH v, studies, collect(DISTINCT CASE WHEN d IS NULL THEN NULL ELSE {{id: d.id, name: d.name}} END) AS datasets "
    "OPTIONAL MATCH (v)-[m:`biolink:mentions`]->(c:`biolink:NamedThing`) "
    "RETURN properties(v) AS variable, studies, datasets[0..10] AS datasets, size(datasets) AS n_datasets, "
    "collect(CASE WHEN c IS NULL THEN NULL ELSE " + EVIDENCE.replace("{", "{{").replace("}", "}}") + " END) AS evidence")
GET_STUDY = (
    "MATCH (s:`biolink:Study`) WHERE {where} "
    "OPTIONAL MATCH (s)-[m:`biolink:mentions`]->(c:`biolink:NamedThing`) WHERE m.confidence_tier <= $max_tier "
    "WITH s, c, m ORDER BY m.confidence_tier, size(m.matched_spans) DESC, c.id "
    "WITH s, collect(CASE WHEN c IS NULL THEN NULL ELSE {{concept: c.id, concept_name: c.name, category: c.category[0], "
    "matched_spans: m.matched_spans, confidence_tier: m.confidence_tier}} END)[0..20] AS concepts "
    "RETURN s.id AS id, s.dug_id AS dug_id, s.name AS name, s.programs AS programs, s.iri AS iri, "
    "left(s.description, 1500) AS description, size(s.description) AS description_chars, concepts")
STUDY_DATASETS = (
    "MATCH (s:`biolink:Study` {id: $id})-[h:`biolink:has_part`]->(d:`biolink:Dataset`) "
    "OPTIONAL MATCH (d)-[hv:`biolink:has_part`]->(v:`biolink:StudyVariable`) "
    "RETURN d.id AS id, d.name AS name, count(v) AS n_variables ORDER BY n_variables DESC, id")
STUDY_VARIABLE_COUNT = (
    "MATCH (s:`biolink:Study` {id: $id})-[h:`biolink:has_part`]->(v:`biolink:StudyVariable`) RETURN count(v) AS n")
PROGRAMS = (
    "MATCH (s:`biolink:Study`) UNWIND s.programs AS p "
    "MATCH (s)-[h:`biolink:has_part`]->(v:`biolink:StudyVariable`) "
    "WITH p, s, count(v) AS nv ORDER BY nv DESC "
    "WITH p, count(s) AS n_studies, sum(nv) AS n_variables, collect(s.name)[0..3] AS examples "
    "RETURN p AS name, n_studies, n_variables, examples ORDER BY n_variables DESC")
NEIGHBORS = (
    "MATCH (c:`biolink:NamedThing` {{id: $id}})-[e:{types}]-(o:`biolink:NamedThing`) "
    f"WHERE NOT o.category[0] IN {NOT_CONCEPT} "
    "WITH type(e) AS predicate, startNode(e) = c AS outgoing, e, o "
    "ORDER BY coalesce(e.negated, false) DESC, coalesce(e.FAERS_llr, 0) DESC, size(coalesce(e.publications, [])) DESC, o.id "
    "WITH predicate, outgoing, count(e) AS total, "
    "collect({{id: o.id, name: o.name, category: o.category[0], edge: properties(e)}})[0..$per_predicate] AS edges "
    "RETURN predicate, outgoing, total, edges ORDER BY total DESC, predicate")

# ---------------------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------------------

_WORD = re.compile(r"[^\W_]+")
_CURIE = re.compile(r"^[A-Za-z][\w.-]*:\S+$")
_VERSIONED = re.compile(r"\.v\d+")
STOPWORDS = {"a", "an", "and", "any", "at", "by", "do", "for", "from", "had", "has", "have", "how", "in", "is",
             "many", "of", "on", "or", "such", "the", "to", "was", "what", "which", "with"}
LEXICAL = {"exact": 0, "token": 1}


def fts_terms(text: str, drop_stopwords: bool = False) -> str:
    """Words of `text` as a FalkorDB full-text query: 'Crohn's' -> 'Crohn s', 'covid-19' -> 'covid 19'."""
    words = _WORD.findall(text)
    if drop_stopwords:
        words = [w for w in words if w.lower() not in STOPWORDS]
    return " ".join(words)


def normalized(text: str | None) -> str:
    """Lower-cased words joined by single spaces, for comparing a query with names and synonyms."""
    return " ".join(_WORD.findall((text or "").lower()))


def is_curie(term: str) -> bool:
    return bool(_CURIE.match(term.strip()))


def match_program(name: str | None, programs: list[str]) -> str | None:
    """The program `name` refers to, case-insensitively, or None."""
    want = (name or "").strip().lower()
    return next((p for p in programs if p.lower() == want), None)


def has_description(text: str | None) -> bool:
    return bool(text) and text != PLACEHOLDER


def evidence_key(e: dict) -> tuple:
    """Python twin of KEY: tier, lexical support, candidate rank, program frequency (lower is better)."""
    rank, pf = e.get("candidate_rank"), e.get("program_frequency")
    return (e.get("confidence_tier", 3), LEXICAL.get(e.get("lexical_support"), 2),
            99 if rank is None else rank, 1.0 if pf is None else pf)


def score(key: tuple) -> float:
    """A 0..0.9 relevance score that sorts exactly like `key` (each step outweighs all smaller ones)."""
    tier, lexical, rank, pf = key
    return 0.3 * (3 - tier) + 0.1 * (2 - lexical) + 0.001 * (99 - min(rank, 99)) + 0.0009 * (1 - pf)


def id_filter(alias: str, raw: str) -> tuple[str, dict]:
    """WHERE clause + params finding a Study/StudyVariable by prefixed, bare, URL-encoded or versionless id."""
    bare = raw.strip().removeprefix("dbGaP:")
    if not bare:
        raise ValueError("empty id")
    if _VERSIONED.search(bare):
        return f"{alias}.id = $pid OR {alias}.dug_id = $bare", {"pid": "dbGaP:" + bare, "bare": unquote(bare)}
    prefix = unquote(bare)  # 'phs001062' -> every version, via the dug_id range index ('/' sorts after '.')
    return f"{alias}.dug_id >= $lo AND {alias}.dug_id < $hi", {"lo": prefix + ".", "hi": prefix + "/"}


def version_key(dug_id: str) -> tuple[int, ...]:
    """phs001062.v6.p1 -> (6, 1), so the newest version sorts last."""
    return tuple(int(n) for n in re.findall(r"\.[vp](\d+)", dug_id or ""))


def clean(items: list | None) -> list:
    """Drop the nulls OPTIONAL MATCH + collect() leaves behind."""
    return [i for i in items or [] if i]


def first_per_description(pairs: list, k: int) -> list[str]:
    """From ranked [id, repeat key] pairs, the first `k` ids with distinct keys (one per repeated question)."""
    seen, out = set(), []
    for vid, key in pairs:
        if key not in seen:
            seen.add(key)
            out.append(vid)
    return out[:k]


def study_ref(s: dict) -> dict:
    return {"id": s["id"], "name": s.get("name"), "link": s.get("iri")}


def mention_path(subject: str, studies: list[dict], e: dict, via: str = "mentions") -> dict:
    """One evidence path: subject -mentions-> concept, plus the study -has_part-> subject links."""
    triples = [[subject, "biolink:mentions", e["concept"]]]
    triples += [[s["id"], "biolink:has_part", subject] for s in studies if s["id"] != subject]
    return {"via": via, "triples": triples, "concept": {"id": e["concept"], "name": e.get("concept_name")},
            **{k: e[k] for k in EVIDENCE_FIELDS if e.get(k) is not None},
            "knowledge_source": "infores:dbgap", "score": round(score(evidence_key(e)), 3)}


def variable_item(row: dict, concept_ids: set[str] | None = None) -> dict:
    """A variable with its studies and evidence paths (optionally only those to `concept_ids`), best first."""
    studies = [study_ref(s) for s in clean(row.get("studies"))]
    evidence = sorted((e for e in clean(row.get("evidence")) if concept_ids is None or e["concept"] in concept_ids),
                      key=evidence_key)
    paths = [mention_path(row["id"], studies, e) for e in evidence]
    item = {k: row.get(k) for k in ("id", "dug_id", "name", "description", "data_type", "programs") if row.get(k)}
    if (row.get("dug_id") or "").startswith("phv") and row.get("iri"):
        item["link"] = row["iri"]  # synthetic (non-phv) variable links don't resolve on dbGaP
    item["studies"] = studies
    if "datasets" in row:
        item["datasets"] = clean(row["datasets"])
        item["n_datasets"] = int(row.get("n_datasets") or 0)
    item["relevance_score"] = paths[0]["score"] if paths else 0.0
    item["evidence_paths"] = paths
    return item


def example(item: dict) -> dict:
    """A variable shown as an example under a study: its best evidence path only."""
    keep = {k: item[k] for k in ("id", "name", "description", "relevance_score") if k in item}
    return keep | {"evidence_paths": item["evidence_paths"][:1]}


def compact(obj):
    """A smaller copy of a result for LLM clients: evidence paths keep only what explains the match
    (no triples, ranks, frequencies), and variables drop their dataset lists (n_datasets stays)."""
    if isinstance(obj, list):
        return [compact(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k in ("evidence_paths", "study_evidence"):
            out[k] = [{f: p[f] for f in COMPACT_FIELDS if f in p} for p in v]
        elif k == "datasets" and "evidence_paths" in obj:
            continue
        else:
            out[k] = compact(v)
    return out


def edge_fields(props: dict) -> dict:
    """The provenance and qualifier fields of a ROBOKOP edge worth showing."""
    out = {k: v for k, v in props.items() if k in EDGE_FIELDS or k.endswith("_qualifier")}
    pubs = props.get("publications") or []
    if pubs:
        out["publications"], out["n_publications"] = pubs[:5], len(pubs)
    return out


# ---------------------------------------------------------------------------------------------------
# Graph access
# ---------------------------------------------------------------------------------------------------

_redis: aioredis.Redis | None = None
_predicates: list[str] | None = None
_programs: list[dict] | None = None


def _graph():
    global _redis
    if _redis is None:
        _redis = aioredis.Redis(host=os.getenv("REDIS_HOST", "localhost"), port=int(os.getenv("REDIS_PORT", "6379")),
                                password=os.getenv("REDIS_PASSWORD") or None, decode_responses=True)
    return _redis.graph(GRAPH)


async def run(cypher: str, **params) -> list[dict]:
    """Run a read-only query; rows as dicts keyed by column name."""
    res = await _graph().query(cypher, params or None, timeout=TIMEOUT_MS, read_only=True)
    cols = [h[1] for h in res.header]
    return [dict(zip(cols, row)) for row in res.result_set]


async def ping() -> bool:
    return bool(await _graph().client.ping())


async def fetch_synonyms(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """CURIEs from Name Resolution and SapBERT as (curie, source); the external fallback for concept search."""
    found, warnings = [], []
    async with httpx.AsyncClient(timeout=3.0) as client:
        nr, sap = await asyncio.gather(
            client.get(NAME_RESOLUTION_URL, params={"string": text, "limit": 10}),
            client.post(SAPBERT_URL, json={"text": text, "model_name": "sapbert", "count": 10, "args": {}}),
            return_exceptions=True)
    for source, resp in (("name_resolution", nr), ("sapbert", sap)):
        if isinstance(resp, Exception) or resp.status_code != 200:
            warnings.append(f"{source} unavailable: {resp if isinstance(resp, Exception) else resp.status_code}")
            continue
        data = resp.json()
        items = data if isinstance(data, list) else data.get("results") or data.get("annotations") or []
        for item in items[:10]:
            curie = isinstance(item, dict) and (item.get("curie") or item.get("id"))
            if curie:
                found.append((curie, source))
    return list(dict.fromkeys(found)), warnings


async def concept_counts(ids: list[str]) -> dict[str, dict]:
    """id -> {id, name, category, n_variables, hub} for the ids that are concepts in the graph."""
    if not ids:
        return {}
    rows = await run(CONCEPT_COUNTS, ids=list(dict.fromkeys(ids)))
    return {r["id"]: {**r, "n_variables": int(r["n_variables"]), "hub": r["n_variables"] > HUB} for r in rows}


async def list_programs() -> dict:
    """BDC programs (each study belongs to one) with study and variable counts and example studies (read once)."""
    global _programs
    if _programs is None:
        rows = await run(PROGRAMS)
        _programs = [{**r, "n_studies": int(r["n_studies"]), "n_variables": int(r["n_variables"])} for r in rows]
    return {"programs": _programs}


async def canonical_program(name: str | None) -> str | None:
    """The program's name as stored, for a case-insensitive `name`; None for no filter."""
    if not name or not name.strip():
        return None
    names = [p["name"] for p in (await list_programs())["programs"]]
    found = match_program(name, names)
    if not found:
        raise ValueError(f"unknown program '{name}'; choose from {names}")
    return found


# ---------------------------------------------------------------------------------------------------
# Tools (shared by MCP and REST)
# ---------------------------------------------------------------------------------------------------

async def search_concepts(query: str, limit: int = 10, external: bool = True) -> dict:
    """Concepts matching `query`: full-text hits with exact name/synonym matches first, then the concept
    with the most variables; Name Resolution / SapBERT only when nothing matches exactly."""
    warnings: list[str] = []
    want = normalized(query)
    hits = []
    for drop in (False, True):
        terms = fts_terms(query, drop_stopwords=drop)
        if terms:
            hits = await run(CONCEPT_SEARCH, q=terms, lc=query.lower().strip(), maxlen=len(query) + 8)
        if hits:
            break
    for i, h in enumerate(hits):
        h["order"] = i
        h["field"] = ("name" if normalized(h["name"]) == want
                      else "synonym" if any(normalized(s) == want for s in h["synonyms"] or []) else None)
    exact = [h for h in hits if h["field"]][:20]
    counts = await concept_counts([h["id"] for h in exact] + [h["id"] for h in hits[:limit]])
    for h in hits:
        h.update(n_variables=counts.get(h["id"], {}).get("n_variables", 0))
    hits.sort(key=lambda h: (not h["field"], h["field"] != "name", -h["n_variables"] if h["field"] else 0, h["order"]))
    concepts = [{"id": h["id"], "name": h["name"], "category": h["category"], "synonyms": (h["synonyms"] or [])[:5],
                 "n_variables": h["n_variables"], "hub": h["n_variables"] > HUB,
                 "match": {"method": "local_exact" if h["field"] else "local_fts", "field": h["field"]}}
                for h in hits[:limit]]

    if external and (not exact or len(hits) < 3):
        found, warnings = await fetch_synonyms(query)
        seen = {c["id"] for c in concepts}
        found = [(curie, src) for curie, src in found if curie not in seen]
        counts = await concept_counts([curie for curie, _ in found])
        for curie, src in found:
            c = counts.get(curie)
            if c and c["n_variables"] > 0 and curie not in seen:
                seen.add(curie)
                concepts.append({**c, "synonyms": [], "match": {"method": src, "field": None}})
    if any(c["hub"] for c in concepts):
        warnings.append(f"concepts marked hub link to over {HUB} variables and are mostly noise; prefer a specific concept")
    return {"query": query, "concepts": concepts, "warnings": warnings}


async def resolve(terms: list[str], loose: bool = True) -> tuple[list[str], list[dict], list[str]]:
    """Concept ids for CURIEs and free-text terms. Text resolves to its exact matches that have variables
    (at most 5); with `loose`, failing that, to the best full-text hit with variables."""
    terms = [t.strip() for t in terms if t and t.strip()]
    curies, texts = [t for t in terms if is_curie(t)], [t for t in terms if not is_curie(t)]
    resolved, warnings = [], []
    counts = await concept_counts(curies)
    for c in curies:
        if c in counts:
            resolved.append({**counts[c], "term": c, "match": {"method": "curie"}})
        else:
            warnings.append(f"{c} is not a concept in the graph")
    for text, res in zip(texts, await asyncio.gather(*(search_concepts(t, external=loose) for t in texts))):
        usable = [c for c in res["concepts"] if c["n_variables"] > 0]
        pick = [c for c in usable if c["match"]["method"] == "local_exact"][:5] or (usable[:1] if loose else [])
        if not pick:
            warnings.append(f"no exact concept with variables for '{text}'" if not loose
                            else f"no concept with variables found for '{text}'")
        elif pick[0]["match"]["method"] != "local_exact":
            warnings.append(f"no exact concept for '{text}'; using closest match {pick[0]['id']} ({pick[0]['name']})")
        resolved += [{**c, "term": text} for c in pick]
        warnings += res["warnings"]
    for c in resolved:
        c.pop("synonyms", None)
    return list(dict.fromkeys(c["id"] for c in resolved)), resolved, list(dict.fromkeys(warnings))


async def hydrate(vids: list[str], ids: list[str], max_tier: int) -> dict[str, dict]:
    if not vids:
        return {}
    rows = await run(HYDRATE, vids=vids, ids=ids, max_tier=max_tier)
    return {r["id"]: r for r in rows}


async def find_variables(concepts: list[str] | None = None, query: str | None = None, max_tier: int = 2,
                         limit: int = 25, offset: int = 0, program: str | None = None,
                         group_repeats: bool = True) -> dict:
    """Variables linked to the concepts (or to what `query` resolves to), best evidence first; with a
    `query`, the first page also lists text matches among unannotated variables. With `group_repeats`,
    variables sharing a description within a study (one question asked at each visit) are one item."""
    if not concepts and not query:
        raise ValueError("give concepts or query")
    prog = await canonical_program(program)
    ids, resolved, warnings = await resolve(concepts or [query])
    variables, total = [], 0
    if ids:
        params = {"ids": ids, "max_tier": max_tier, "prog": prog}
        page, total_rows = await asyncio.gather(
            run(VARIABLE_PAGE_GROUPED if group_repeats else VARIABLE_PAGE, skip=offset, limit=limit, **params),
            run(VARIABLE_TOTAL, **params))
        total = int(total_rows[0]["n"])
        rows = await hydrate([r["id"] for r in page], ids, max_tier)
        for r in page:
            if r["id"] in rows:
                item = variable_item(rows[r["id"]])
                if r.get("n", 1) > 1:
                    item["repeats"] = {"n": int(r["n"]), "ids": r["ids"]}
                variables.append(item)
    out = {"resolved_concepts": resolved, "program": prog, "total": total, "offset": offset, "variables": variables}
    if query and offset == 0:
        seen = {v["id"] for v in variables}
        out["text_matches"] = [t for t in await text_matches(query, min(limit, 10), prog) if t["id"] not in seen]
    out["warnings"] = warnings
    return out


async def text_matches(query: str, limit: int, prog: str | None = None) -> list[dict]:
    """Variables whose name/description contain the query words (reaches the unannotated ones)."""
    rows, terms = [], ""
    for drop in (False, True):
        terms = fts_terms(query, drop_stopwords=drop)
        if terms:
            rows = await run(VARIABLE_TEXT, q=terms, limit=limit, prog=prog)
        if rows:
            break
    top = max((r["score"] for r in rows), default=1) or 1
    out = []
    for r in sorted(rows, key=lambda r: (-r["score"], r["id"])):
        studies = [study_ref(s) for s in clean(r["studies"])]
        path = {"via": "text_match", "index": "biolink:StudyVariable", "fts_terms": terms, "fts_score": r["score"],
                "triples": [[s["id"], "biolink:has_part", r["id"]] for s in studies],
                "score": round(0.2 * r["score"] / top, 3)}
        out.append({k: r[k] for k in ("id", "dug_id", "name", "description") if r.get(k)}
                   | {"studies": studies, "dark": r["n_mentions"] == 0, "relevance_score": path["score"],
                      "evidence_paths": [path]})
    return out


async def title_matches(query: str) -> list[dict]:
    """Studies matching `query`: names containing it (case-insensitive) first, then full-text hits on
    name and description."""
    terms = fts_terms(query)
    rows = await run(STUDY_NAME_CONTAINS, lc=query.lower().strip()) + (await run(STUDY_TEXT, q=terms) if terms else [])
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append({**study_ref(r), "programs": r["programs"]})
    return out[:8]


async def find_studies(concepts: list[str] | None = None, query: str | None = None, max_tier: int = 2,
                       limit: int = 20, offset: int = 0, per_study: int = 3, program: str | None = None) -> dict:
    """Studies with variables (or a description) linked to the concepts. Studies whose own description
    mentions a concept come first, then by tier-1 and total variable counts. `query` resolves to concepts
    only on an exact name/synonym match and is also matched against study names; a query naming a
    program becomes the program filter. A program alone lists that program's studies."""
    warnings: list[str] = []
    prog = await canonical_program(program)
    topic = query
    if query and not concepts and not prog:
        as_program = match_program(query, [p["name"] for p in (await list_programs())["programs"]])
        if as_program:
            prog, topic = as_program, None
            warnings.append(f"'{query}' is a program: showing its studies (same as program='{as_program}')")
    if not concepts and not topic and not prog:
        raise ValueError("give concepts, query or program")
    ids, resolved = [], []
    if concepts or topic:
        ids, resolved, more = await resolve(concepts or [topic], loose=bool(concepts))
        warnings += more
    studies: dict[str, dict] = {}
    if ids:
        by_vars, by_desc = await asyncio.gather(
            run(STUDIES_BY_VARIABLES, ids=ids, max_tier=max_tier, prog=prog),
            run(STUDY_MENTIONS, ids=ids, max_tier=max_tier, prog=prog))
        for r in by_vars:
            studies[r["id"]] = {**r, "n_variables": int(r["n_variables"]), "n_tier1": int(r["n_tier1"]), "evidence": [],
                                "top_ids": first_per_description(r["top"], per_study)}
        for r in by_desc:
            s = studies.setdefault(r["id"], {**r, "n_variables": 0, "n_tier1": 0, "top_ids": []})
            s["evidence"] = sorted(r["evidence"], key=evidence_key)
    elif prog and not concepts and not topic:
        for r in await run(PROGRAM_STUDIES, prog=prog):
            studies[r["id"]] = {**r, "n_variables": int(r["n_variables"]), "n_tier1": 0, "evidence": [], "top_ids": []}
    ranked = sorted(studies.values(), key=lambda s: (not s["evidence"], -s["n_tier1"], -s["n_variables"], s["id"]))
    page = ranked[offset:offset + limit]
    rows = await hydrate([v for s in page for v in s["top_ids"]], ids, max_tier)
    out_studies = []
    for s in page:
        out_studies.append({**study_ref(s), "programs": s.get("programs"), "has_description": s["has_description"],
                            "about_concept": bool(s["evidence"]), "n_variables": s["n_variables"], "n_tier1": s["n_tier1"],
                            "study_evidence": [mention_path(s["id"], [], e, via="study_mentions") for e in s["evidence"]],
                            "top_variables": [example(variable_item(rows[v])) for v in s["top_ids"] if v in rows]})
    if any(not s["has_description"] for s in out_studies) and ids:
        warnings.append("studies with has_description=false can't be about_concept and rank by variable counts only")
    out = {"resolved_concepts": resolved, "program": prog, "total": len(ranked), "offset": offset, "studies": out_studies}
    if query:
        out["title_matches"] = await title_matches(query)
    out["warnings"] = warnings
    return out


async def find_cohort(groups: list[list[str] | str], max_tier: int = 2, limit: int = 20, per_group: int = 3,
                      program: str | None = None) -> dict:
    """Studies that have variables for every group (AND across groups, OR within a group), intersected
    in the graph, most variables first. Also lists the closest partial matches."""
    groups = [[g] if isinstance(g, str) else list(g) for g in groups]
    groups = [g for g in groups if any(t.strip() for t in g)]
    if len(groups) < 2:
        raise ValueError("give at least two groups")
    prog = await canonical_program(program)
    resolved_groups = await asyncio.gather(*(resolve(g) for g in groups))
    warnings = [w for _, _, ws in resolved_groups for w in ws]
    summary = [{"group": i, "terms": g, "concepts": res} for i, (g, (_, res, _)) in enumerate(zip(groups, resolved_groups))]
    out = {"groups": summary, "program": prog, "total": 0, "studies": [], "partial_studies": []}
    id_groups = [ids for ids, _, _ in resolved_groups]
    if not all(id_groups):
        out["warnings"] = [*warnings, "a group resolved to no concepts, so no study can cover every group"]
        return out
    rows = await run(COHORT, groups=id_groups, max_tier=max_tier, prog=prog)
    for r in rows:
        r["per_group"] = sorted(r["per_group"], key=lambda g: g["group"])
        r["n_variables"] = sum(int(g["n_variables"]) for g in r["per_group"])
        for g in r["per_group"]:
            g["sample"] = first_per_description(g["sample"], per_group)
    feasible = sorted((r for r in rows if len(r["per_group"]) == len(groups)), key=lambda r: (-r["n_variables"], r["id"]))
    partial = sorted((r for r in rows if len(r["per_group"]) < len(groups)),
                     key=lambda r: (-len(r["per_group"]), -r["n_variables"], r["id"]))
    page = feasible[:limit]
    all_ids = [i for ids in id_groups for i in ids]
    hydrated = await hydrate([v for r in page for g in r["per_group"] for v in g["sample"]], all_ids, max_tier)
    for r in page:
        per = [{"group": g["group"], "n_variables": int(g["n_variables"]), "best_tier": g["best_tier"],
                "sample_variables": [example(variable_item(hydrated[v], set(id_groups[g["group"]])))
                                     for v in g["sample"] if v in hydrated]} for g in r["per_group"]]
        out["studies"].append({**study_ref(r), "programs": r["programs"], "n_variables": r["n_variables"], "per_group": per})
    out["total"] = len(feasible)
    out["partial_studies"] = [{**study_ref(r), "groups_covered": [g["group"] for g in r["per_group"]],
                               "n_variables": r["n_variables"]} for r in partial[:5]]
    out["warnings"] = warnings
    return out


async def get_variable(variable_id: str, max_tier: int = 2) -> dict:
    """One variable by prefixed, bare or versionless id: studies, datasets and every concept link with evidence."""
    where, params = id_filter("v", variable_id)
    rows = await run(GET_VARIABLE.format(where=where), **params)
    if not rows:
        raise LookupError(f"variable {variable_id} not found")
    rows.sort(key=lambda r: version_key(r["variable"].get("dug_id")))
    row = rows[-1]
    v = {k: val for k, val in row["variable"].items() if k not in ("category", "iri")}
    evidence = clean(row["evidence"])
    item = variable_item({**v, "iri": row["variable"].get("iri"), "studies": row["studies"],
                          "datasets": row["datasets"], "n_datasets": row["n_datasets"],
                          "evidence": [e for e in evidence if e["confidence_tier"] <= max_tier]})
    hidden = sum(1 for e in evidence if e["confidence_tier"] > max_tier)
    for k in ("is_cde", "dataset_names"):
        if k in v:
            item[k] = v[k]
    if hidden:
        item["hidden_mentions"] = hidden  # tier above max_tier: mostly noise
    if len(rows) > 1:
        item["other_versions"] = [r["variable"]["id"] for r in rows[:-1]]
    return item


async def get_study(study_id: str, max_tier: int = 2, max_datasets: int = 20) -> dict:
    """One study by prefixed, bare or versionless id (newest version): top concepts, largest datasets,
    variable count."""
    where, params = id_filter("s", study_id)
    rows = await run(GET_STUDY.format(where=where), max_tier=max_tier, **params)
    if not rows:
        raise LookupError(f"study {study_id} not found")
    rows.sort(key=lambda r: version_key(r["dug_id"]))
    s = rows[-1]
    datasets, count = await asyncio.gather(run(STUDY_DATASETS, id=s["id"]), run(STUDY_VARIABLE_COUNT, id=s["id"]))
    described = has_description(s["description"])
    out = {**study_ref(s), "dug_id": s["dug_id"], "programs": s["programs"], "has_description": described,
           "description": s["description"] if described else None,
           "n_variables": int(count[0]["n"]), "concepts": clean(s["concepts"]), "n_datasets": len(datasets),
           "datasets": [{**d, "n_variables": int(d["n_variables"])} for d in datasets[:max_datasets]]}
    if described and (s["description_chars"] or 0) > len(s["description"]):
        out["description_truncated"] = True
    if len(rows) > 1:
        out["other_versions"] = [r["id"] for r in rows[:-1]]
    return out


async def predicates() -> list[str]:
    """Concept-to-concept relationship types in the graph (read once)."""
    global _predicates
    if _predicates is None:
        rows = await run("CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType AS t")
        _predicates = sorted(r["t"] for r in rows if r["t"] != "biolink:mentions")
    return _predicates


async def explain_concept(concept_id: str, per_predicate: int = 5, only: list[str] | None = None) -> dict:
    """A concept and its knowledge-graph neighbours (ROBOKOP edges) grouped by predicate and direction,
    negated edges first, each neighbour with how many variables it links to."""
    info = (await concept_counts([concept_id])).get(concept_id)
    if not info:
        raise LookupError(f"concept {concept_id} not found")
    types = await predicates()
    if only:
        want = {p if p.startswith("biolink:") else "biolink:" + p for p in only}
        types = [t for t in types if t in want]
        if not types:
            raise ValueError(f"no such predicates; choose from {await predicates()}")
    pattern = "|".join(f"`{t}`" for t in types)  # names come from the graph itself, not the caller
    rows = await run(NEIGHBORS.format(types=pattern), id=concept_id, per_predicate=per_predicate)
    counts = await concept_counts([e["id"] for r in rows for e in r["edges"]])
    groups = []
    for r in rows:
        edges = []
        for e in r["edges"]:
            subj, obj = (concept_id, e["id"]) if r["outgoing"] else (e["id"], concept_id)
            n = counts.get(e["id"], {}).get("n_variables", 0)
            edges.append({"subject": subj, "object": obj, "neighbor": {"id": e["id"], "name": e["name"], "category": e["category"],
                                                                       "n_variables": n}, **edge_fields(e["edge"])})
        groups.append({"predicate": r["predicate"], "direction": "outgoing" if r["outgoing"] else "incoming",
                       "total": int(r["total"]), "edges": edges})
    return {"concept": info, "relationships": groups,
            "warnings": ["negated edges state the relationship does NOT hold"] if any(
                e.get("negated") for g in groups for e in g["edges"]) else []}


def _plain(val):
    """Node / Edge / Path from the raw cypher tool as dicts; everything else unchanged."""
    kind = type(val).__name__
    if kind == "Node":
        return dict(val.properties)
    if kind == "Edge":
        return {"predicate": val.relation, **dict(val.properties)}
    if kind == "Path":
        return {"nodes": [_plain(n) for n in val.nodes()], "edges": [_plain(e) for e in val.edges()]}
    if isinstance(val, list):
        return [_plain(v) for v in val]
    return val


async def cypher(query: str, max_rows: int = 200) -> dict:
    """Run a read-only Cypher query as-is (GRAPH.RO_QUERY; writes are rejected by the server)."""
    res = await _graph().query(query, timeout=TIMEOUT_MS, read_only=True)
    cols = [h[1] for h in res.header]
    rows = [{c: _plain(v) for c, v in zip(cols, row)} for row in res.result_set]
    warnings = ["result hit the server's 10000-row limit and is incomplete"] if len(rows) >= 10000 else []
    if len(rows) > max_rows:
        warnings.append(f"showing {max_rows} of {len(rows)} rows")
    return {"rows": rows[:max_rows], "n_rows": len(rows), "warnings": warnings}
