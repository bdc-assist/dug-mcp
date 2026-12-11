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
   fts_terms(); on 0 hits retry without stopwords. Phrases are those words in double quotes, alternatives
   joined with ' | '. The index keeps stopwords: '"the"' matches 51k variables.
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
# Concepts Dug's annotator alone links to more variables than this are mostly noise (Symptom, month, Visit, ...).
# Lexical links don't count, as in dug-kg-builder's lexical pass: they put COVID-19 at 11,928 variables.
HUB = 5000
PLACEHOLDER = "No Study Description Available"  # 43 studies carry this instead of a description
GENERIC = 0.10  # a concept named in this share of study descriptions says nothing about one study (Study, Data, ...)
THIN_MIN = 20  # unlinked text hits needed before low link coverage is reported
ADVERSE = "biolink:has_adverse_event"
FAERS_NOTE = ("has_adverse_event edges from FAERS are reporting associations: the drug was reported together with the "
              "condition, often because it treats it. They don't show the drug causes it.")
# One line per program, for list_programs and for matching program topics in find_studies. Team to confirm wording.
PROGRAM_INFO = {
    "BioLINCC": "NHLBI Biologic Specimen and Data Repository (BioLINCC): completed NHLBI clinical trials and cohorts.",
    "TOPMed": "NHLBI Trans-Omics for Precision Medicine: whole-genome sequencing and other omics with phenotypes.",
    "Parent": "Phenotype data from the parent cohort studies whose participants TOPMed sequenced.",
    "COVID19": "NHLBI COVID-19 research: ACTIV-4 and C3PO trials, and C4R (COVID-19 in existing NHLBI cohorts).",
    "HeartFailure": "Genomic studies (exome sequencing, genetic association, gene expression) of cardiovascular, "
                    "lipid, lung and rare inherited disorders; only a few are about heart failure.",
    "Imaging": "Medical images and ECG tracings from NHLBI trials and cohorts.",
    "RECOVER": "NIH Researching COVID to Enhance Recovery: long COVID (post-acute sequelae of SARS-CoV-2, PASC) in "
               "adults, children and autopsies.",
    "DIR": "NHLBI Division of Intramural Research studies.",
    "NSRR": "National Sleep Research Resource: sleep studies with polysomnography.",
    "CureSC": "Cure Sickle Cell Initiative: the Sickle Cell Disease Natural History Data Resource.",
    "LungMAP": "Molecular Atlas of Lung Development: molecular data from human lung tissue.",
    "Reds": "Recipient Epidemiology and Donor Evaluation Study (REDS): blood donors and transfusion.",
}

NOT_CONCEPT = "['biolink:StudyVariable','biolink:Study','biolink:Dataset']"
# Ranking key of a mention edge, lower is better; the order judged in dug-kg-builder/eval/sample.py.
KEY = ("[m.confidence_tier, CASE m.lexical_support WHEN 'exact' THEN 0 WHEN 'token' THEN 1 ELSE 2 END, "
       "coalesce(m.candidate_rank, 99), coalesce(m.program_frequency, 1)]")
EVIDENCE = ("{concept: c.id, concept_name: c.name, matched_spans: m.matched_spans, span_fields: m.span_fields, "
            "lexical_support: m.lexical_support, confidence_tier: m.confidence_tier, candidate_rank: m.candidate_rank, "
            "candidate_count: m.candidate_count, program_frequency: m.program_frequency, link_source: m.link_source}")
# Repeated variables (one question per visit) share a description within a study.
REPEAT_KEY = "CASE WHEN v.description IS NULL OR v.description = '' THEN v.id ELSE toLower(v.description) END"
HAS_DESC = f"NOT (s.description IS NULL OR s.description = '' OR s.description = '{PLACEHOLDER}')"
VAR_PROGRAM = "WITH c, m, v WHERE $prog IS NULL OR $prog IN v.programs "
EVIDENCE_FIELDS = ("matched_spans", "span_fields", "lexical_support", "confidence_tier", "candidate_rank",
                   "candidate_count", "program_frequency", "link_source")
COMPACT_FIELDS = ("via", "concept", "matched_spans", "span_fields", "lexical_support", "confidence_tier", "link_source",
                  "score", "fts_terms")
EDGE_FIELDS = {"primary_knowledge_source", "aggregator_knowledge_source", "knowledge_level", "agent_type", "negated",
               "qualified_predicate", "has_evidence", "FAERS_llr", "has_percentage", "has_count", "has_total"}

# One ConceptName node (built by the dug-kg-builder loader) per name or synonym, so each name is scored on its own:
# in the NamedThing index a concept's names are one text and many synonyms lower its score.
CONCEPT_SEARCH = (
    "CALL db.idx.fulltext.queryNodes('ConceptName', $q) YIELD node, score "
    "WITH node.concept_id AS cid, max(score) AS score, max(CASE WHEN toLower(node.text) = $lc THEN 1 ELSE 0 END) AS exact "
    "WITH cid, score, exact ORDER BY exact DESC, score DESC, cid LIMIT $limit "
    "MATCH (c:`biolink:NamedThing` {id: cid}) "
    f"WHERE NOT c.category[0] IN {NOT_CONCEPT} "
    "RETURN c.id AS id, c.name AS name, c.category[0] AS category, "
    "[s IN coalesce(c.synonyms, []) WHERE size(s) <= $maxlen] AS synonyms, score, exact "
    "ORDER BY exact DESC, score DESC, id")
CONCEPT_COUNTS = (
    "UNWIND $ids AS cid MATCH (c:`biolink:NamedThing` {id: cid}) "
    f"WHERE NOT c.category[0] IN {NOT_CONCEPT} "
    "OPTIONAL MATCH (c)<-[m:`biolink:mentions`]-(v:`biolink:StudyVariable`) WHERE m.confidence_tier <= 2 "
    "RETURN cid AS id, c.name AS name, c.category[0] AS category, count(v) AS n_variables, "
    "sum(CASE WHEN v IS NOT NULL AND m.link_source IS NULL THEN 1 ELSE 0 END) AS n_annotator")
MENTIONED_BY = ("MATCH (c:`biolink:NamedThing`)<-[m:`biolink:mentions`]-(v:`biolink:StudyVariable`) "
                "WHERE c.id IN $ids AND m.confidence_tier <= $max_tier " + VAR_PROGRAM)
VARIABLE_PAGE = MENTIONED_BY + f"WITH v, min({KEY}) AS best RETURN v.id AS id ORDER BY best, id SKIP $skip LIMIT $limit"
# Round robin across studies within each (tier, lexical support) band: each study's best item, then each
# study's second, ... Ordering by the full key alone puts the biggest programs first for every concept.
VARIABLE_PAGE_GROUPED = (
    MENTIONED_BY + f"WITH v, min({KEY}) AS best "
    "MATCH (s:`biolink:Study`)-[h:`biolink:has_part`]->(v) "
    f"WITH s.id AS sid, {REPEAT_KEY} AS d, min(best) AS best, collect(v.id) AS vids "
    "WITH sid, best, vids ORDER BY best, vids[0] "
    "WITH sid, best[0..2] AS band, collect([best, vids]) AS items "
    "UNWIND range(0, size(items) - 1) AS pos "
    "WITH band, pos, items[pos][0] AS best, items[pos][1] AS vids ORDER BY band, pos, best, vids[0] "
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
TEXT_COVERAGE = (  # variables whose text matches $q, and how many of them have no link to the concepts
    "CALL db.idx.fulltext.queryNodes('biolink:StudyVariable', $q) YIELD node "
    "WITH node WHERE $prog IS NULL OR $prog IN node.programs "
    "OPTIONAL MATCH (node)-[m:`biolink:mentions`]->(c:`biolink:NamedThing`) WHERE c.id IN $ids AND m.confidence_tier <= $max_tier "
    "WITH node, count(m) AS k "
    "RETURN count(node) AS n_text, sum(CASE WHEN k = 0 THEN 1 ELSE 0 END) AS n_text_only")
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
    "WITH s, collect(CASE WHEN c IS NULL THEN NULL ELSE {{concept: c.id, concept_name: c.name, category: c.category[0], "
    "matched_spans: m.matched_spans, confidence_tier: m.confidence_tier, lexical_support: m.lexical_support}} END) AS concepts "
    "RETURN s.id AS id, s.dug_id AS dug_id, s.name AS name, s.programs AS programs, s.iri AS iri, "
    "left(s.description, 1500) AS description, size(s.description) AS description_chars, concepts")
STUDY_COUNT = "MATCH (s:`biolink:Study`) RETURN count(s) AS n"
STUDY_CONCEPT_COUNTS = (  # >= 2 only: 12k concepts appear in some description, over the 10000-row limit
    "MATCH (s:`biolink:Study`)-[m:`biolink:mentions`]->(c:`biolink:NamedThing`) "
    "WITH c.id AS id, count(DISTINCT s) AS n WHERE n >= 2 RETURN id, n")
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


def content_words(text: str | None) -> list[str]:
    """Words of `text` for loose matching: lower case, no stopwords, a plural 's' dropped from words longer than
    3 letters ('kids' -> 'kid')."""
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in normalized(text).split() if w not in STOPWORDS]


def closeness(query: str, name: str | None, synonyms: list[str]) -> tuple[int, bool] | None:
    """(extra words, matched by a synonym only) for the closest of `name` and `synonyms` that contains every
    content word of `query`, the name winning ties; None if none does. 'covid', 'COVID-19' -> (1, False)."""
    want = set(content_words(query))
    return min(((len(set(w) - want), i > 0) for i, w in enumerate(map(content_words, [name, *synonyms]))
                if want and want <= set(w)), default=None)


def sub_phrases(text: str) -> list[str]:
    """Parts of `text` to look up when it has no concept: runs of two or more words that start and end with a
    content word, longest first and rightmost first, then the head noun (the last content word)."""
    words = normalized(text).split()
    out = [" ".join(words[i:i + n]) for n in range(len(words) - 1, 1, -1) for i in range(len(words) - n, -1, -1)
           if words[i] not in STOPWORDS and words[i + n - 1] not in STOPWORDS]
    head = [w for w in words if w not in STOPWORDS][-1:]
    return out + head if head and head != words else out


def phrase_query(texts: list[str]) -> str:
    """A full-text query matching any of `texts` as a phrase: '"copd" | "chronic obstructive pulmonary disease"'.
    Texts of stopwords only are left out (the index keeps stopwords)."""
    phrases = dict.fromkeys(fts_terms(t).lower() for t in texts if content_words(t))
    return " | ".join(f'"{p}"' for p in phrases)


def is_thin(linked: int, n_text: int, n_text_only: int) -> bool:
    """Concept links cover a term poorly: none while the text has hits, or fewer than half the text hits with
    at least THIN_MIN text hits unlinked."""
    return n_text_only > 0 and (linked == 0 or (n_text_only >= THIN_MIN and linked < n_text / 2))


def programs_described(query: str, info: dict[str, str]) -> list[str]:
    """Programs whose description contains every content word of `query` ('long COVID' -> RECOVER)."""
    want = set(content_words(query))
    return [p for p, text in info.items() if want and want <= set(content_words(text))]


def study_concepts(concepts: list[dict], share: dict[str, float]) -> tuple[list[dict], int]:
    """A study description's concepts, most telling first: tier, exact lexical support, then rarest across
    study descriptions (`share`). Concepts in at least GENERIC of descriptions are dropped; returns the rest
    and how many were dropped."""
    keep = [c for c in concepts if share.get(c["concept"], 0) < GENERIC]
    keep.sort(key=lambda c: (c["confidence_tier"], c.get("lexical_support") != "exact", share.get(c["concept"], 0),
                             c["concept"]))
    return keep, len(concepts) - len(keep)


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
_study_share: dict[str, float] | None = None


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


async def check_graph() -> None:
    """Refuse a graph without the ConceptName index (built before dug-kg-builder PR #4).

    FalkorDB answers a query on a missing full-text index with no rows, not an error, so every text term
    would silently resolve to nothing and fall through to Name Resolution/SapBERT.
    """
    labels = {row["label"] for row in await run("CALL db.indexes() YIELD label RETURN label")}
    if "ConceptName" not in labels:
        raise RuntimeError(f"graph {GRAPH!r} has no ConceptName index: load a dug-kg-builder build with concept "
                           "names (PR #4 or later)")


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
    """id -> {id, name, category, n_variables, hub} for the ids that are concepts in the graph; hub counts
    Dug's annotator links only."""
    if not ids:
        return {}
    rows = await run(CONCEPT_COUNTS, ids=list(dict.fromkeys(ids)))
    return {r["id"]: {"id": r["id"], "name": r["name"], "category": r["category"], "n_variables": int(r["n_variables"]),
                      "hub": r["n_annotator"] > HUB} for r in rows}


async def list_programs() -> dict:
    """BDC programs (each study belongs to one) with study and variable counts and example studies (read once)."""
    global _programs
    if _programs is None:
        rows = await run(PROGRAMS)
        _programs = [{**r, "description": PROGRAM_INFO.get(r["name"]), "n_studies": int(r["n_studies"]),
                      "n_variables": int(r["n_variables"])} for r in rows]
    return {"programs": _programs}


async def study_concept_share() -> dict[str, float]:
    """Concept id -> share of studies whose description mentions it, for concepts in two or more (read once)."""
    global _study_share
    if _study_share is None:
        total, rows = await asyncio.gather(run(STUDY_COUNT), run(STUDY_CONCEPT_COUNTS))
        n = int(total[0]["n"]) or 1
        _study_share = {r["id"]: int(r["n"]) / n for r in rows}
    return _study_share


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

async def concept_hits(query: str, limit: int = 100) -> list[dict]:
    """Concepts whose names match `query` in the ConceptName full-text index, one row per concept (its best
    name's score), exact name/synonym matches first; on no hits, retried without stopwords."""
    for drop in (False, True):
        terms = fts_terms(query, drop_stopwords=drop)
        hits = await run(CONCEPT_SEARCH, q=terms, lc=query.lower().strip(), maxlen=len(query) + 8,
                         limit=limit) if terms else []
        if hits:
            return hits
    return []


async def external_concepts(query: str, seen: set[str]) -> tuple[list[dict], list[str]]:
    """Concepts with variables from Name Resolution / SapBERT, minus `seen` (which it extends)."""
    found, warnings = await fetch_synonyms(query)
    found = [(curie, src) for curie, src in found if curie not in seen]
    counts = await concept_counts([curie for curie, _ in found])
    out = []
    for curie, src in found:
        c = counts.get(curie)
        if c and c["n_variables"] > 0 and curie not in seen:
            seen.add(curie)
            out.append({**c, "synonyms": [], "match": {"method": src, "field": None}})
    return out, warnings


async def search_concepts(query: str, limit: int = 10, external: bool = True) -> dict:
    """Concepts matching `query`: full-text hits on concept names with exact name/synonym matches first, then
    the concept with the most variables; Name Resolution / SapBERT only when nothing matches exactly."""
    warnings: list[str] = []
    want = normalized(query)
    hits = await concept_hits(query)
    for i, h in enumerate(hits):
        h["order"] = i
        h["field"] = ("name" if normalized(h["name"]) == want
                      else "synonym" if any(normalized(s) == want for s in h["synonyms"] or []) else None)
    exact = [h for h in hits if h["field"]][:20]
    counts = await concept_counts([h["id"] for h in exact] + [h["id"] for h in hits[:limit]])
    for h in hits:
        c = counts.get(h["id"], {})
        h.update(n_variables=c.get("n_variables", 0), hub=c.get("hub", False))
    hits.sort(key=lambda h: (not h["field"], h["field"] != "name", -h["n_variables"] if h["field"] else 0, h["order"]))
    concepts = [{"id": h["id"], "name": h["name"], "category": h["category"], "synonyms": (h["synonyms"] or [])[:5],
                 "n_variables": h["n_variables"], "hub": h["hub"],
                 "match": {"method": "local_exact" if h["field"] else "local_fts", "field": h["field"]}}
                for h in hits[:limit]]
    if external and (not exact or len(hits) < 3):
        more, warnings = await external_concepts(query, {c["id"] for c in concepts})
        concepts += more
    if any(c["hub"] for c in concepts):
        warnings.append(f"concepts marked hub are linked by the annotator to over {HUB} variables and are mostly noise; "
                        "prefer a specific concept")
    return {"query": query, "concepts": concepts, "warnings": warnings}


def exact_with_variables(res: dict) -> list[dict]:
    return [c for c in res["concepts"] if c["n_variables"] > 0 and c["match"]["method"] == "local_exact"][:5]


async def closest_concepts(text: str) -> tuple[list[dict], list[str]]:
    """Fallback for a term with no exact concept, first that finds concepts with variables:
    1. closest name: a name or short synonym containing every word of the term (plurals and stopwords aside),
       fewest extra words, the concept's own name before a synonym, then most variables;
    2. part of the term: exact matches of its sub-phrases, longest and rightmost first, single words only as
       the head noun;
    3. Name Resolution / SapBERT."""
    ranked: dict[tuple[int, bool], list[dict]] = {}
    for h in await concept_hits(text, limit=1000):
        k = closeness(text, h["name"], h["synonyms"] or [])
        if k is not None:
            ranked.setdefault(k, []).append(h)
    for k in sorted(ranked):
        counts = await concept_counts([h["id"] for h in ranked[k]])
        best = max((c for c in counts.values() if c["n_variables"] > 0), key=lambda c: c["n_variables"], default=None)
        if best:
            return ([{**best, "match": {"method": "local_closest", "field": None}}],
                    [f"no exact concept for '{text}'; using the closest name {best['id']} ({best['name']})"])
    phrases = sub_phrases(text)
    for n in sorted({len(p.split()) for p in phrases}, reverse=True):
        group = [p for p in phrases if len(p.split()) == n]
        for p, res in zip(group, await asyncio.gather(*(search_concepts(p, external=False) for p in group))):
            pick = exact_with_variables(res)
            if pick:
                dropped = " ".join(w for w in normalized(text).split() if w not in STOPWORDS and w not in p.split())
                warning = (f"no concept for '{text}'; using '{p}' ({pick[0]['id']} {pick[0]['name']}); '{dropped}' "
                           f"only matches as text (find_variables(query='{text}') lists text_matches)")
                return [{**c, "match": {**c["match"], "method": "local_subphrase"}} for c in pick], [warning]
    found, warnings = await external_concepts(text, set())
    if found:
        warnings.append(f"no local concept for '{text}'; using {found[0]['match']['method']} match {found[0]['id']} "
                        f"({found[0]['name']})")
    return found[:1], warnings


async def resolve(terms: list[str], loose: bool = True) -> tuple[list[str], list[dict], list[str]]:
    """Concept ids for CURIEs and free-text terms. Text resolves to its exact matches that have variables
    (at most 5); with `loose`, failing that, to closest_concepts()."""
    terms = [t.strip() for t in terms if t and t.strip()]
    curies, texts = [t for t in terms if is_curie(t)], [t for t in terms if not is_curie(t)]
    resolved, warnings = [], []
    counts = await concept_counts(curies)
    for c in curies:
        if c in counts:
            resolved.append({**counts[c], "term": c, "match": {"method": "curie"}})
        else:
            warnings.append(f"{c} is not a concept in the graph")
    for text, res in zip(texts, await asyncio.gather(*(search_concepts(t, external=False) for t in texts))):
        pick, more = exact_with_variables(res), []
        if not pick and loose:
            pick, more = await closest_concepts(text)
        if not pick:
            warnings.append(f"no exact concept with variables for '{text}'" if not loose
                            else f"no concept with variables found for '{text}'")
        resolved += [{**c, "term": text} for c in pick]
        warnings += res["warnings"] + more
    for c in resolved:
        c.pop("synonyms", None)
    return list(dict.fromkeys(c["id"] for c in resolved)), resolved, list(dict.fromkeys(warnings))


async def coverage(terms: list[str], resolved: list[dict], max_tier: int, prog: str | None,
                   linked: int | None = None) -> dict | None:
    """Thin-coverage probe: variables (in `prog`) whose text mentions the input terms or the resolved concepts'
    names as a phrase, against those linked to the concepts (`linked`, counted when None). Returns the counts
    when is_thin(), else None; skipped when every concept is a hub. It only reports: rankings and totals stay
    concept-only."""
    if resolved and all(c.get("hub") for c in resolved):
        return None
    texts: dict[str, str] = {}
    for t in [*(t for t in terms if t and not is_curie(t)), *(c["name"] for c in resolved if c.get("name"))]:
        if content_words(t):
            texts.setdefault(normalized(t), t.strip())
    if not texts:
        return None
    ids = list(dict.fromkeys(c["id"] for c in resolved))
    params, fts = {"ids": ids, "max_tier": max_tier, "prog": prog}, phrase_query(list(texts.values()))
    if linked is None and ids:
        rows, total = await asyncio.gather(run(TEXT_COVERAGE, q=fts, **params), run(VARIABLE_TOTAL, **params))
        linked = int(total[0]["n"])
    else:
        rows = await run(TEXT_COVERAGE, q=fts, **params)
    n_text, n_text_only, linked = int(rows[0]["n_text"]), int(rows[0]["n_text_only"] or 0), linked or 0
    if not is_thin(linked, n_text, n_text_only):
        return None
    return {"texts": list(texts.values()), "fts": fts, "linked": linked, "n_text": n_text,
            "n_text_only": n_text_only, "names": list(dict.fromkeys(c["name"] for c in resolved if c.get("name")))}


def thin_warning(cov: dict, prog: str | None, listed: bool) -> str:
    """The thin-coverage warning: with `listed` (find_variables, text_matches attached) both counts, otherwise
    the unlinked count and the call that lists them."""
    said = " or ".join(f"'{t}'" for t in cov["texts"][:3])
    names, where = " / ".join(cov["names"]) or "any concept", f" in {prog}" if prog else ""
    if listed:
        return (f"{cov['linked']:,} variables{where} are linked to {names}, but {cov['n_text']:,} mention {said} in "
                "their text; concept annotation misses some terms. See text_matches.")
    call = f"find_variables(query='{cov['texts'][0]}'" + (f", program='{prog}')" if prog else ")")
    return (f"{cov['n_text_only']:,} variables{where} mention {said} in their text but aren't linked to {names}; "
            f"concept annotation misses some terms. Call {call} to see them.")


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
    variables sharing a description within a study (one question asked at each visit) are one item, and
    the page takes each study's best item in turn within a tier band. When concept links cover the terms
    thinly (coverage()), the first page warns and lists text matches even without `query`."""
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
    if offset == 0:
        thin = await coverage(concepts or [query], resolved, max_tier, prog, linked=total)
        seen = {v["id"] for v in variables}
        if query or thin:
            found = await text_matches(query, min(limit, 10), prog, fts=None if query else thin["fts"])
            out["text_matches"] = [t for t in found if t["id"] not in seen]
        if thin:
            out["text_total"] = thin["n_text"]
            warnings.append(thin_warning(thin, prog, listed=True))
    out["warnings"] = warnings
    return out


async def text_matches(query: str | None, limit: int, prog: str | None = None, fts: str | None = None) -> list[dict]:
    """Variables whose name/description contain the query words (reaches the unannotated ones); `fts` is a
    ready full-text query used instead."""
    rows, terms = [], ""
    for terms in [fts] if fts else [fts_terms(query, drop_stopwords=drop) for drop in (False, True)]:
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


async def title_matches(query: str, programs: list[str] = ()) -> list[dict]:
    """Studies matching `query`: names containing it (case-insensitive) first, then full-text hits on
    name and description, then the largest studies (up to 5 each) of `programs`."""
    terms = fts_terms(query)
    rows = await run(STUDY_NAME_CONTAINS, lc=query.lower().strip()) + (await run(STUDY_TEXT, q=terms) if terms else [])
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append({**study_ref(r), "programs": r["programs"]})
    out = out[:8]
    for p in programs:
        largest = sorted(await run(PROGRAM_STUDIES, prog=p), key=lambda r: (-r["n_variables"], r["id"]))
        out += [{**study_ref(r), "programs": r["programs"]} for r in largest if r["id"] not in seen][:5]
    return out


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
    ids, resolved, thin = [], [], None
    if concepts or topic:
        ids, resolved, more = await resolve(concepts or [topic], loose=bool(concepts))
        warnings += more
    studies: dict[str, dict] = {}
    if ids:
        by_vars, by_desc, thin = await asyncio.gather(
            run(STUDIES_BY_VARIABLES, ids=ids, max_tier=max_tier, prog=prog),
            run(STUDY_MENTIONS, ids=ids, max_tier=max_tier, prog=prog),
            coverage(concepts or [topic], resolved, max_tier, prog))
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
    if thin:
        warnings.append(thin_warning(thin, prog, listed=False))
    out = {"resolved_concepts": resolved, "program": prog, "total": len(ranked), "offset": offset, "studies": out_studies}
    if query:
        described = [] if prog else programs_described(query, PROGRAM_INFO)
        out["title_matches"] = await title_matches(query, described)
        warnings += [f"'{query}' matches the description of program {p} ({PROGRAM_INFO[p]}): its largest studies are "
                     f"in title_matches; pass program='{p}' to search inside it" for p in described]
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
    rows, *thin = await asyncio.gather(run(COHORT, groups=id_groups, max_tier=max_tier, prog=prog),
                                       *(coverage(g, res, max_tier, prog) for g, (_, res, _) in zip(groups, resolved_groups)))
    warnings += [thin_warning(t, prog, listed=False) for t in thin if t]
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
    """One study by prefixed, bare or versionless id (newest version): its description's most specific
    concepts (study_concepts()), largest datasets, variable count."""
    where, params = id_filter("s", study_id)
    rows = await run(GET_STUDY.format(where=where), max_tier=max_tier, **params)
    if not rows:
        raise LookupError(f"study {study_id} not found")
    rows.sort(key=lambda r: version_key(r["dug_id"]))
    s = rows[-1]
    datasets, count, share = await asyncio.gather(run(STUDY_DATASETS, id=s["id"]), run(STUDY_VARIABLE_COUNT, id=s["id"]),
                                                  study_concept_share())
    described = has_description(s["description"])
    concepts, n_generic = study_concepts(clean(s["concepts"]), share)
    out = {**study_ref(s), "dug_id": s["dug_id"], "programs": s["programs"], "has_description": described,
           "description": s["description"] if described else None,
           "n_variables": int(count[0]["n"]), "concepts": concepts[:20], "n_generic_concepts": n_generic,
           "n_datasets": len(datasets), "datasets": [{**d, "n_variables": int(d["n_variables"])} for d in datasets[:max_datasets]]}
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
    largest groups first but has_adverse_event (FAERS) last, negated edges first within a group, each
    neighbour with how many variables it links to."""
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
    groups.sort(key=lambda g: g["predicate"] == ADVERSE)  # FAERS has the most edges but the weakest meaning
    warnings = ["negated edges state the relationship does NOT hold"] if any(
        e.get("negated") for g in groups for e in g["edges"]) else []
    if any(g["predicate"] == ADVERSE for g in groups):
        warnings.append(FAERS_NOTE)
    return {"concept": info, "relationships": groups, "warnings": warnings}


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
