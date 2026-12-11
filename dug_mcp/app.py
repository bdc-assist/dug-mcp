"""Dug KG server: MCP tools (/mcp streamable HTTP, /sse legacy) and the Data Portal REST API, one ASGI app.

    uvicorn dug_mcp.app:app --port 8000        # or: python -m dug_mcp.app [--stdio]

Env: REDIS_HOST, REDIS_PORT, REDIS_PASSWORD, REDIS_GRAPH_NAME (default bdc-all-v2),
DUG_QUERY_TIMEOUT_MS (5000), DUG_ENABLE_CYPHER (0: the raw read-only cypher tool is off).
"""

import contextlib
import inspect
import os
import sys
from typing import Annotated

from fastapi import APIRouter, FastAPI, HTTPException, Query
from mcp.server.fastmcp import FastMCP
from redis.exceptions import RedisError

from . import kg

INSTRUCTIONS = """Search the BioData Catalyst (BDC) data catalog: dbGaP studies, their variables, and the
biomedical concepts the variables were annotated with.

- Programs: every study belongs to one BDC program: BioLINCC, TOPMed, Parent, COVID19 (incl. C4R),
  HeartFailure, Imaging, RECOVER, DIR, NSRR, CureSC, LungMAP, Reds. Pass `program=` to restrict any search;
  list_programs gives counts and example studies. Program names and acronyms rarely resolve to concepts,
  and many study names are internal codes (RC_Pediatrics_GRU, C4R_ARIC_HMB-IRB-NPU-MDS).
- Concepts: tools accept free text ("heart attack") or CURIEs (MONDO:0005068). Check `resolved_concepts`
  and `warnings` in every response to see what a term was matched to.
- Evidence: each variable carries `evidence_paths` with the words (`matched_spans`) and field that linked it
  to a concept. confidence_tier 1 = those words are the concept's name or a synonym (exact match); 2 = a
  weaker or sibling match (word overlap, annotator's candidate); 3 = noise, hidden by default.
  Cite matched_spans when explaining why a variable fits. Concepts flagged `hub` are noise.
- There is no age-group or population field: "child", "pediatric", "women" only match text.
- Recipes: a named program or consortium -> program=. A study by name or acronym -> find_studies(query=...)
  and read title_matches. A topic inside a program -> find_studies(concepts=[...], program=...).
  Several conditions at once -> find_cohort. Questions that have no concept links -> find_variables(query=...)
  text_matches.
- Concept annotation misses some terms (abbreviations especially). When a warning reports thin coverage, read
  text_matches or call find_variables(query=...).
- Never present an empty result as proof that no data exists: read `warnings` and try a related term."""

mcp = FastMCP("dug-kg", instructions=INSTRUCTIONS, host="0.0.0.0", stateless_http=True, json_response=True)

# Response field glossary, appended to each tool's description: the description is the only text every client
# (Claude Desktop, bdc-assist's langchain adapter, agent_api.py) shows the model; server instructions and
# outputSchema are dropped by some. tests/test_live.py checks that every returned key is named here.
WARNINGS = ("warnings: read first; says when a term was swapped for a near match, a filter was inferred, why a "
            "result is empty, or that concept links cover a term thinly (more variables mention it in their text)")
PUBLICATION = ("category biolink:Publication on a concept usually means an index, score or form (UMLS intellectual "
               "product such as BODE index), not a paper")
CONCEPT = ("resolved_concepts[]: what each input became. term = your input; id = concept CURIE; name; category = "
           f"Biolink type ({PUBLICATION}); n_variables = variables linked at tier 1-2; hub = true when the "
           "annotator alone links it to over 5,000 variables (too generic, mostly noise); match.method = "
           "local_exact (exact name/synonym), local_closest (no exact match: the name containing all your words "
           "with the fewest extra ones; check it), local_subphrase (exact match on part of your term; the warning "
           "names the words left as text), curie (you gave the id), name_resolution / sapbert (external lookup); "
           "match.field = name or synonym")
VARIABLE = ("variable: id = graph id (pass to get_variable); dug_id = dbGaP accession (phv...; non-dbGaP data such "
            "as RECOVER have synthetic ids); name = variable name, often a code (MF10); description = the question or "
            "measurement, the best guide to meaning; data_type; programs; studies[] {id, name, link = dbGaP page}; "
            "link = dbGaP variable page (phv ids only); n_datasets = forms/tables holding it (0 = none recorded); "
            "relevance_score = score of its best evidence path")
EVIDENCE = ("evidence_paths[] (why it matched, best first): via = mentions (concept annotation on the variable), "
            "study_mentions (on the study description), text_match (query words in the text, no concept link); "
            "concept {id, name}; matched_spans = the words that produced the link (quote them); span_fields = where "
            "(name, description); confidence_tier 1 = the concept's name or a synonym appears in the text, 2 = weaker or "
            "sibling match, verify against the description; lexical_support = exact (concept name/synonym appears as "
            "a phrase), token (shares a word), none (no shared word); link_source = lexical when the graph builder "
            "found the concept's name, synonym or a reviewed alias (COPD, BMI) as a phrase where the annotator missed "
            "it (absent = annotator link); score = ranking value, 0.8-0.9 tier 1, 0.3-0.6 tier 2, <=0.2 text match; "
            "fts_terms = words searched (text_match). compact=false adds candidate_rank / candidate_count (annotator's "
            "rank of this concept among candidates for the same words), program_frequency (share of the program's "
            "variables with this link; high = generic), triples (graph edges), knowledge_source, index, fts_score")
STUDY = ("study: id (pass to get_study); name, often an internal code (RC_Pediatrics_GRU); link = dbGaP page; "
         "programs")


def fields(*parts: str):
    """Append a 'Response fields' section to the tool's docstring (read by @mcp.tool, so list this decorator below it)."""
    def add(fn):
        fn.__doc__ = inspect.cleandoc(fn.__doc__) + "\n\nResponse fields:\n" + "\n".join(f"- {p}" for p in parts)
        return fn
    return add


async def _safe(coro, small: bool = False) -> dict:
    """Tool errors as {"error": ...}, which bdc-assist reports instead of guessing; `small` = kg.compact()."""
    try:
        out = await coro
    except (ValueError, LookupError) as e:
        return {"error": str(e)}
    except RedisError as e:
        return {"error": f"knowledge graph unavailable: {e}"}
    return kg.compact(out) if small else out


@mcp.tool()
@fields("programs[]: name (use as program=); description = one line on what the program is; n_studies; "
        "n_variables = all variables in the program; examples = names of its 3 largest studies")
async def list_programs() -> dict:
    """BDC programs with a one-line description, their number of studies and variables and example study names."""
    return await _safe(kg.list_programs())


@mcp.tool()
@fields("query", "concepts[]: id = CURIE (pass as concepts= or to explain_concept); name; category = Biolink "
        f"type ({PUBLICATION}); synonyms (up to 5); n_variables = variables linked at tier 1-2 (0 = no data to "
        "find); hub = true when the annotator alone links it to over 5,000 variables (too generic); match.method = "
        "local_exact / local_fts / name_resolution / sapbert; match.field = name or synonym when exact", WARNINGS)
async def search_concepts(query: str, limit: int = 10) -> dict:
    """Find biomedical concepts (diseases, phenotypes, measurements, drugs, ...) by name or synonym.
    Exact name/synonym matches come first; n_variables tells how many study variables link to each.
    Use it to pick a precise concept CURIE, or before explain_concept."""
    return await _safe(kg.search_concepts(query, limit))


@mcp.tool()
@fields(VARIABLE, "repeats {n, ids} = the same question asked n times in this study (e.g. each visit); ids = the "
        "first 5, this one included", EVIDENCE, "text_matches[]: variables whose name/description contain the query "
        "words (or, when coverage is thin and no query is given, the terms and concept names as phrases), same "
        "variable fields; dark = true when the variable has no concept links at all; text_total = all variables "
        "whose text mentions the terms (set when coverage is thin; text_matches shows the first 10)", CONCEPT,
        "total = variables linked to the concepts, each repeat counted (text_matches not included); offset; "
        "program = filter applied", WARNINGS)
async def find_variables(concepts: list[str] | None = None, query: str | None = None, program: str | None = None,
                         max_tier: int = 2, limit: int = 25, offset: int = 0, group_repeats: bool = True,
                         compact: bool = True) -> dict:
    """Study variables that measure or mention a topic, best evidence first, with their studies.
    - `concepts`: CURIEs or terms (OR'd); a term with no exact concept falls back to the closest name, or to an
      exact match on part of it (warned).
    - `query`: free text, resolved the same way; also returns `text_matches` from variable names/descriptions,
      which reach variables with no concept links (`dark`). When far more variables mention the terms than are
      linked to the concepts, a warning says so and `text_matches` come back even without `query`.
    - `program`: restrict to one program (e.g. RECOVER, TOPMed).
    - `group_repeats`: variables sharing a description in one study (the same question at each visit) are one
      item with `repeats` {n, ids}, and each page takes the studies' best items in turn, so one large study
      doesn't fill it. `total` counts individual variables, not items.
    - max_tier=1 keeps only strong links. Page with offset. compact=false adds evidence triples and datasets."""
    return await _safe(kg.find_variables(concepts, query, max_tier, limit, offset, program, group_repeats), compact)


@mcp.tool()
@fields(STUDY, "has_description = false when dbGaP gave none (e.g. RECOVER); about_concept = the study's "
        "own description mentions the concept; n_variables = this study's variables linked to the concepts (not the "
        "study size: see get_study); n_tier1 = how many of those are tier 1; study_evidence[] = evidence paths from "
        "the description, same fields as evidence_paths; top_variables[] = up to 3 best variables, one per distinct "
        "question {id, name, description, relevance_score, evidence_paths}", EVIDENCE,
        "title_matches[] {id, name, link, programs} = studies whose name or description contains the query, "
        "independent of concepts, plus the largest studies of a program whose description contains the query "
        "words (warned)", CONCEPT, "total = studies matched (page with offset); offset; program = filter "
        "applied, possibly taken from query", WARNINGS)
async def find_studies(concepts: list[str] | None = None, query: str | None = None, program: str | None = None,
                       max_tier: int = 2, limit: int = 10, offset: int = 0, compact: bool = True) -> dict:
    """Studies covering a topic or matching a name.
    - `concepts`: CURIEs or terms (OR'd). Studies whose own description is about the concept rank first
      (about_concept), then by number of linked variables. Studies with has_description=false (e.g. RECOVER)
      can't be about_concept and rank lower even with many variables.
    - `query`: free text. Resolved to a concept ONLY on an exact name/synonym match (check resolved_concepts and
      warnings), and separately matched against studies (title_matches: names containing the query first, then
      full-text hits on name and description).
      Study names are often internal codes, so program names and acronyms rarely match a title; a query that
      is exactly a program name is used as `program`, and one whose words all appear in a program's description
      ("long COVID" -> RECOVER) adds that program's largest studies to title_matches.
    - `program`: restrict to a program (RECOVER, TOPMed, BioLINCC, COVID19, Parent, Reds, ...). Alone, it lists
      the program's studies by variable count.
    Each study lists its top variables with evidence; page with offset."""
    return await _safe(kg.find_studies(concepts, query, max_tier, limit, offset, program=program), compact)


@mcp.tool()
@fields("groups[] {group = index, terms = your input, concepts = what they resolved to, fields as "
        "resolved_concepts}", CONCEPT, STUDY, "studies[] (cover every group, most variables first): n_variables = "
        "linked variables summed over groups; per_group[] {group, n_variables, best_tier = strongest tier in that "
        "group (1 = strong), sample_variables[] = one per distinct question {id, name, description, relevance_score, "
        "evidence_paths}}", EVIDENCE, "partial_studies[] {id, name, link, groups_covered = indexes of the groups it "
        "has, n_variables} = up to 5 closest studies missing a group; total = studies covering all groups; program "
        "= filter applied", WARNINGS)
async def find_cohort(groups: list[list[str]], program: str | None = None, max_tier: int = 2, limit: int = 20,
                      compact: bool = True) -> dict:
    """Studies that have variables for ALL groups at once, for cohort feasibility. Each group is a list of
    terms or CURIEs treated as alternatives: [["asthma"], ["obesity", "BMI"]] = asthma AND (obesity OR BMI).
    Each study shows per-group variable counts and sample variables (one per repeated question);
    partial_studies lists the closest studies that miss a group. `program` restricts to one program."""
    return await _safe(kg.find_cohort(groups, max_tier, limit, program=program), compact)


@mcp.tool()
@fields(VARIABLE, EVIDENCE, "is_cde = true for a Common Data Element; dataset_names; datasets[] "
        "{id, name} (compact=false); hidden_mentions = tier-3 links hidden as noise; other_versions = ids of the "
        "same variable in older study versions")
async def get_variable(variable_id: str, compact: bool = True) -> dict:
    """One study variable by id (dbGaP:phv00000479.v1.p1, phv00000479.v1.p1 or phv00000479): description,
    studies and every concept it links to with evidence. compact=false adds datasets and evidence triples."""
    return await _safe(kg.get_variable(variable_id), compact)


@mcp.tool()
@fields(STUDY, "dug_id = dbGaP accession; has_description = false when dbGaP gave none; description "
        "(first 1,500 chars; null when none); description_truncated = true when cut; n_variables = all variables in "
        "the study; concepts[] = up to 20 concepts the description mentions, strongest and most specific first "
        "(rarest across study descriptions) {concept = CURIE, concept_name, category, matched_spans, "
        f"confidence_tier, lexical_support}} ({PUBLICATION}); n_generic_concepts = concepts left out because at "
        "least 10% of study descriptions mention them (Study, Data, Participant); n_datasets = all datasets (0 = none "
        "recorded); datasets[] = "
        "largest first {id, name, n_variables}: a dataset is one form field in RECOVER but a whole table in dbGaP "
        "studies; other_versions = ids of older study versions")
async def get_study(study_id: str, max_datasets: int = 20, compact: bool = True) -> dict:
    """One study by id (dbGaP:phs000007.v35.p1, phs000007.v35.p1 or phs000007 for the newest version):
    name, description (null when dbGaP has none), program, variable count, the concepts its description
    mentions, and its largest datasets (forms/tables) up to max_datasets; n_datasets gives the full count.
    Some studies have thousands of datasets (RECOVER Pediatrics: 6,155), so keep max_datasets small."""
    return await _safe(kg.get_study(study_id, max_datasets=max_datasets), compact)


@mcp.tool()
@fields("concept {id, name, category, n_variables, hub = annotator links over 5,000 variables}",
        "relationships[] = one per predicate and direction: predicate (Biolink); direction = outgoing (concept -> "
        "neighbor) or incoming (neighbor -> concept); total = all such edges (only per_predicate shown)",
        "edges[]: subject, object (CURIEs, read as subject predicate object); neighbor {id, name, category, "
        "n_variables: > 0 means usable in find_*}; negated = true when the relationship does NOT hold; "
        "primary_knowledge_source = original source (infores:...); aggregator_knowledge_source; knowledge_level "
        "(knowledge_assertion = stated by the source, statistical_association, prediction, ...); agent_type "
        "(manual_agent = human curated, automated_agent, text_mining_agent, ...); publications = up to 5 PMIDs; "
        "n_publications = all; FAERS_llr = FDA adverse-event log-likelihood ratio, higher = stronger signal; "
        "qualified_predicate and *_qualifier = refinements (e.g. object_direction_qualifier: increased); "
        "has_evidence; has_percentage, has_count, has_total = frequency data; has_adverse_event (FAERS) groups come "
        "last: see the FAERS warning", WARNINGS)
async def explain_concept(concept_id: str, per_predicate: int = 5, predicates: list[str] | None = None) -> dict:
    """How a concept relates to others in the biomedical knowledge graph (ROBOKOP edges: has_phenotype,
    treats, causes, correlated_with, subclass_of, ...), grouped by predicate, with knowledge sources and
    publications. Negated edges (relationship does NOT hold) are listed first. has_adverse_event edges (FAERS
    reports) come last: they mean reported together, not caused. Neighbours with n_variables > 0 can be passed
    to find_variables / find_studies."""
    return await _safe(kg.explain_concept(concept_id, per_predicate, predicates))


if os.getenv("DUG_ENABLE_CYPHER") == "1":
    @mcp.tool()
    async def cypher(query: str) -> dict:
        """Run a read-only Cypher query on the FalkorDB graph (power users). Labels and relationship types
        are backtick-quoted Biolink names, e.g. (v:`biolink:StudyVariable`)-[m:`biolink:mentions`]->(c);
        read types from n.category[0]."""
        return await _safe(kg.cypher(query))


# ---------------------------------------------------------------------------------------------------
# REST API for the BDC Data Portal: same functions and JSON as the tools. OpenAPI at /docs.
# Full output by default (compact=false), unlike the MCP tools.
# ---------------------------------------------------------------------------------------------------

router = APIRouter()
Tier = Annotated[int, Query(ge=1, le=3, description="1 = strong links only, 3 = include noise")]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]
Program = Annotated[str | None, Query(description="Restrict to one BDC program, e.g. RECOVER (see /programs)")]
Compact = Annotated[bool, Query(description="Drop evidence triples and dataset lists")]


async def _http(coro, small: bool = False) -> dict:
    try:
        out = await coro
    except LookupError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except RedisError as e:
        raise HTTPException(503, f"knowledge graph unavailable: {e}") from e
    return kg.compact(out) if small else out


@router.get("/health", tags=["ops"])
async def health() -> dict:
    return {"status": "ok"}


@router.get("/programs", tags=["lookup"])
async def rest_list_programs() -> dict:
    return await _http(kg.list_programs())


@router.get("/search/concepts", tags=["search"])
async def rest_search_concepts(q: str, limit: Annotated[int, Query(ge=1, le=50)] = 10) -> dict:
    return await _http(kg.search_concepts(q, limit))


@router.get("/variables", tags=["search"])
async def rest_find_variables(concept: Annotated[list[str] | None, Query()] = None, q: str | None = None,
                              program: Program = None, max_tier: Tier = 2, limit: Limit = 25, offset: Offset = 0,
                              group_repeats: bool = True, compact: Compact = False) -> dict:
    return await _http(kg.find_variables(concept, q, max_tier, limit, offset, program, group_repeats), compact)


@router.get("/variables/{variable_id:path}", tags=["lookup"])
async def rest_get_variable(variable_id: str, max_tier: Tier = 2, compact: Compact = False) -> dict:
    return await _http(kg.get_variable(variable_id, max_tier), compact)


@router.get("/studies", tags=["search"])
async def rest_find_studies(concept: Annotated[list[str] | None, Query()] = None, q: str | None = None,
                            program: Program = None, max_tier: Tier = 2, limit: Limit = 20, offset: Offset = 0,
                            compact: Compact = False) -> dict:
    return await _http(kg.find_studies(concept, q, max_tier, limit, offset, program=program), compact)


@router.get("/studies/{study_id:path}", tags=["lookup"])
async def rest_get_study(study_id: str, max_tier: Tier = 2, max_datasets: Annotated[int, Query(ge=0, le=10000)] = 20,
                         compact: Compact = False) -> dict:
    return await _http(kg.get_study(study_id, max_tier, max_datasets), compact)


@router.get("/cohort", tags=["search"])
async def rest_find_cohort(group: Annotated[list[str], Query(description="Repeat per group (AND); commas separate alternatives (OR)")],
                           program: Program = None, max_tier: Tier = 2, limit: Limit = 20, compact: Compact = False) -> dict:
    groups = [[t for t in g.split(",") if t.strip()] for g in group]
    return await _http(kg.find_cohort(groups, max_tier, limit, program=program), compact)


@router.get("/concepts/{concept_id:path}/neighbors", tags=["lookup"])
async def rest_explain_concept(concept_id: str, per_predicate: Annotated[int, Query(ge=1, le=50)] = 5,
                               predicate: Annotated[list[str] | None, Query()] = None) -> dict:
    return await _http(kg.explain_concept(concept_id, per_predicate, predicate))


streamable = mcp.streamable_http_app()  # creates mcp.session_manager, run by the lifespan below


@contextlib.asynccontextmanager
async def lifespan(_):
    await kg.check_graph()  # fail at startup, not with silently empty searches
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="Dug KG API", version="0.1.0", lifespan=lifespan,
              description="Search BDC studies, variables and concepts in the Dug knowledge graph. "
                          "The same functions back the MCP tools at /mcp.")
app.include_router(router)
app.router.routes += streamable.routes + mcp.sse_app().routes  # /mcp, /sse, /messages/

if __name__ == "__main__":
    if "--stdio" in sys.argv:
        mcp.run("stdio")
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
