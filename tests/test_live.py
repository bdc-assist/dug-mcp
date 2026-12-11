"""Regression gates against a served v2 graph (gold data from dug-kg-builder/eval). Needs a graph built by
dug-kg-builder with lexical links and ConceptName nodes (bdc-assist/dug-kg-builder#4).

    DUG_TEST_REDIS=redis://127.0.0.1:16381 REDIS_GRAPH_NAME=bdc-all-v2 uv run python -m pytest tests/test_live.py

Skipped when DUG_TEST_REDIS is unset. Local services only: concept search runs with external=False.
"""

import asyncio
import csv
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pytest

if not os.getenv("DUG_TEST_REDIS"):
    pytest.skip("DUG_TEST_REDIS not set", allow_module_level=True)
_url = urlparse(os.environ["DUG_TEST_REDIS"])
os.environ.update(REDIS_HOST=_url.hostname or "127.0.0.1", REDIS_PORT=str(_url.port or 6379))
if _url.password:
    os.environ["REDIS_PASSWORD"] = _url.password

from dug_mcp import kg  # after the env update: the connection reads it

LOOP = asyncio.new_event_loop()  # one loop: the redis connection is bound to it


def run(coro):
    return LOOP.run_until_complete(coro)


# (concept a, concept b, studies with tier <= 2 variables for both) from dug-kg-builder eval/results/auto-lexical.json
# a3_c5_cohort, v2_tier_le_2 (auto.py on the rebuilt dump, with lexical links)
COHORT_PAIRS = [
    ("MONDO:0004979", "MONDO:0011122", 6),   # asthma + obesity
    ("MONDO:0005044", "MONDO:0005148", 22),  # hypertension + type 2 diabetes
    ("MONDO:0005252", "MONDO:0004981", 54),  # heart failure + atrial fibrillation
    ("MONDO:0005002", "MONDO:0004849", 22),  # COPD + emphysema
    ("MONDO:0005296", "MONDO:0011122", 5),   # sleep apnea + obesity
    ("MONDO:0011382", "MONDO:0005098", 18),  # sickle cell disease + stroke
    ("MONDO:0100096", "HP:0012378", 20),     # COVID-19 + fatigue
    ("MONDO:0005068", "HP:0003124", 19),     # myocardial infarction + hypercholesterolemia
    ("UMLS:C0037369", "MONDO:0008903", 16),  # smoking + lung cancer
    ("MONDO:0013600", "MONDO:0002050", 12),  # insomnia + depressed mood
]
RANKED_CONCEPTS = ["MONDO:0004979", "MONDO:0011382", "HP:0012378", "UMLS:C0037369", "MONDO:0005044",
                   "MONDO:0005068", "MONDO:0011122"]
# The ordering judged in dug-kg-builder/eval/sample.py (all tiers, one concept).
EVAL_ORDER = ("MATCH (c:`biolink:NamedThing` {id: $id})<-[m:`biolink:mentions`]-(v:`biolink:StudyVariable`) "
              "RETURN v.id AS id ORDER BY m.confidence_tier, CASE m.lexical_support WHEN 'exact' THEN 0 "
              "WHEN 'token' THEN 1 ELSE 2 END, coalesce(m.candidate_rank, 99), m.program_frequency, v.id LIMIT 50")
DIRECT_STUDIES = ("MATCH (s:`biolink:Study`)-[h:`biolink:has_part`]->(v:`biolink:StudyVariable` {id: $id}) "
                  "RETURN collect(s.id) AS studies")


def test_graph_has_concept_names():
    run(kg.check_graph())  # the server's startup check


def test_lay_term_search():
    rows = list(csv.DictReader((Path(__file__).parent / "data/lay_terms.tsv").open(), delimiter="\t"))
    ranks = []
    for r in rows:
        want = {r["expected"], *filter(None, r["also_acceptable"].split("|"))}
        ids = [c["id"] for c in run(kg.search_concepts(r["query"], limit=10, external=False))["concepts"]]
        ranks.append(next((i for i, c in enumerate(ids, 1) if c in want), None))
    hit1 = sum(r == 1 for r in ranks) / len(ranks)
    hit10 = sum(r is not None for r in ranks) / len(ranks)
    assert hit1 >= 0.93 and hit10 >= 0.95, (hit1, hit10, [q["query"] for q, r in zip(rows, ranks) if r != 1])


@pytest.mark.parametrize(("a", "b", "expected"), COHORT_PAIRS)
def test_cohort_counts(a, b, expected):
    assert run(kg.find_cohort([[a], [b]]))["total"] == expected


@pytest.mark.parametrize("concept", RANKED_CONCEPTS)
def test_variable_order_matches_eval(concept):
    ours = [r["id"] for r in run(kg.run(kg.VARIABLE_PAGE, ids=[concept], max_tier=3, prog=None, skip=0, limit=50))]
    assert ours == [r["id"] for r in run(kg.run(EVAL_ORDER, id=concept))]


def test_hydrated_studies_match_direct_lookup():
    """Guards the FalkorDB unnamed-edge bug: every variable keeps all of its parent studies."""
    checked = 0
    for concept in ["MONDO:0004979", "MONDO:0011382", "UMLS:C0037369", "MONDO:0100096", "HP:0012378"]:
        for v in run(kg.find_variables([concept], limit=25, group_repeats=False))["variables"]:
            direct = run(kg.run(DIRECT_STUDIES, id=v["id"]))[0]["studies"]
            assert sorted(s["id"] for s in v["studies"]) == sorted(direct), v["id"]
            checked += 1
    assert checked == 125


def test_id_lookups():
    ids = {run(kg.get_variable(i))["id"] for i in ("dbGaP:phs002694_4e-bp1%20comments.v1.p1",
                                                   "phs002694_4e-bp1 comments.v1.p1",
                                                   "phs002694_4e-bp1%20comments.v1.p1")}
    assert ids == {"dbGaP:phs002694_4e-bp1%20comments.v1.p1"}
    assert len(run(kg.get_variable("phs003045_W2Q_COV_SYMPT_SKIN"))["studies"]) == 2
    study = run(kg.get_study("phs001062"))
    assert study["id"] == "dbGaP:phs001062.v6.p1" and study["other_versions"] == ["dbGaP:phs001062.v5.p1"]
    with pytest.raises(LookupError):
        run(kg.get_variable("phv99999999.v1.p1"))


def test_text_matches_reach_unannotated_variables():
    out = run(kg.find_variables(query="EKG", limit=10))
    hit = [t for t in out["text_matches"] if t["id"] == "dbGaP:phs002808_EKGHRS.v1.p1"]
    assert hit and hit[0]["dark"]


def test_hubs_stay_bounded():
    out = run(kg.find_variables(["NCIT:C4876"]))
    assert len(out["variables"]) == 25 and out["resolved_concepts"][0]["hub"]
    rel = run(kg.explain_concept("MONDO:0004979", per_predicate=3))["relationships"]
    assert rel and all(len(g["edges"]) <= 3 for g in rel)


def test_latency():
    calls = [lambda: kg.search_concepts("heart attack", external=False), lambda: kg.find_variables(["asthma"]),
             lambda: kg.find_variables(["COVID"]), lambda: kg.find_variables(["pediatric asthma"]),  # fallbacks
             lambda: kg.find_variables(["heart attack in women"]),
             lambda: kg.find_variables(THIN[0], program=THIN[1]), lambda: kg.find_studies(THIN[0], program=THIN[1]),
             lambda: kg.find_studies(["sickle cell disease"]), lambda: kg.find_cohort([["asthma"], ["obesity"]]),
             lambda: kg.get_variable("phv00000479.v1.p1"), lambda: kg.get_study("phs000007"),
             lambda: kg.explain_concept("MONDO:0004979"), lambda: kg.find_variables(["asthma"], program="RECOVER"),
             lambda: kg.find_studies(query="RECOVER"), lambda: kg.find_variables(["NCIT:C4876"]),
             lambda: kg.get_study("phs003461")]
    for c in calls:  # warm the cache
        run(c())
    took = []
    for c in calls:
        t = time.perf_counter()
        run(c())
        took.append(time.perf_counter() - t)
    assert max(took) < 0.5, [round(t * 1000) for t in took]


def test_programs():
    programs = {p["name"]: p for p in run(kg.list_programs())["programs"]}
    assert len(programs) == 12 and programs["RECOVER"]["n_studies"] == 3
    with pytest.raises(ValueError):
        run(kg.canonical_program("NOPE"))


def test_program_filter_and_query_as_program():
    rc = {"dbGaP:phs003461.v4.p1", "dbGaP:phs003463.v6.p1", "dbGaP:phs003768.v4.p1"}
    by_param = run(kg.find_studies(program="recover"))
    assert {s["id"] for s in by_param["studies"]} == rc and not any(s["has_description"] for s in by_param["studies"])
    by_query = run(kg.find_studies(query="RECOVER"))
    assert {s["id"] for s in by_query["studies"]} == rc and "is a program" in by_query["warnings"][0]
    asthma = run(kg.find_studies(["asthma"], program="RECOVER"))
    assert asthma["studies"] and all(s["programs"] == ["RECOVER"] for s in asthma["studies"])


def test_query_resolves_exact_only_in_find_studies():
    out = run(kg.find_studies(query="Researching COVID to Enhance Recovery"))
    assert out["resolved_concepts"] == [] and out["studies"] == []
    aric = run(kg.find_studies(query="ARIC"))
    assert "dbGaP:phs002988.v3.p1" in {t["id"] for t in aric["title_matches"]}  # C4R_ARIC_HMB-IRB-NPU-MDS


def test_repeats_grouped():
    out = run(kg.find_variables(["MONDO:0004979"], program="RECOVER", limit=25))
    assert out["variables"] and all(v["programs"] == ["RECOVER"] for v in out["variables"])
    descriptions = [(v["studies"][0]["id"], v.get("description")) for v in out["variables"]]
    assert len(descriptions) == len(set(descriptions))  # one item per (study, question)
    assert max(v.get("repeats", {}).get("n", 1) for v in out["variables"]) >= 5
    assert out["total"] > len(out["variables"])


def test_copd_is_linked():
    out = run(kg.find_variables(["COPD"]))
    assert out["resolved_concepts"][0]["id"] == "MONDO:0005002" and out["total"] >= 300, out["total"]
    assert "MONDO:0005002" in {p["concept"]["id"] for p in run(kg.get_variable("phv00021307"))["evidence_paths"]}


def test_cohort_asthma_copd():
    out = run(kg.find_cohort([["asthma"], ["COPD"]]))
    assert out["total"] >= 20, out["total"]
    assert any("COPDGene" in (s["name"] or "") or "LOTT" in (s["name"] or "") for s in out["studies"])


def test_covid_in_recover():
    out = run(kg.find_variables(["COVID-19"], program="RECOVER"))
    assert out["resolved_concepts"][0]["id"] == "MONDO:0100096"
    assert out["variables"] and all(v["programs"] == ["RECOVER"] for v in out["variables"])


# A term with no concept links in a program whose variables mention it (EKG isn't a builder alias).
THIN = (["EKG"], "RECOVER")


def test_thin_coverage_is_reported_not_merged():
    terms, prog = THIN
    out = run(kg.find_variables(terms, program=prog))
    assert out["total"] == 0 and not out["variables"], out["total"]  # text hits never become results
    assert out["text_matches"] and out["text_total"] >= 100, out.get("text_total")
    assert any("See text_matches" in w for w in out["warnings"]), out["warnings"]
    studies = run(kg.find_studies(terms, program=prog))
    assert studies["total"] == 0 and any(f"find_variables(query='{terms[0]}', program='{prog}')" in w
                                         for w in studies["warnings"]), studies["warnings"]


def test_long_covid_reaches_recover():
    out = run(kg.find_studies(query="long COVID"))
    assert {t["id"] for t in out["title_matches"]} & {"dbGaP:phs003461.v4.p1", "dbGaP:phs003463.v6.p1",
                                                       "dbGaP:phs003768.v4.p1"}
    assert any("program='RECOVER'" in w for w in out["warnings"])


def test_fallback_resolution():
    covid = run(kg.find_variables(["COVID"]))["resolved_concepts"]
    assert covid[0]["id"] == "MONDO:0100096", covid
    out = run(kg.find_variables(["pediatric asthma"]))
    assert out["resolved_concepts"][0]["id"] == "MONDO:0004979", out["resolved_concepts"]
    assert any("'pediatric'" in w for w in out["warnings"]), out["warnings"]
    assert run(kg.find_variables(["heart attack in women"]))["resolved_concepts"][0]["id"] == "MONDO:0005068"


def test_first_page_spreads_across_studies():
    def per_study(out):
        return Counter(v["studies"][0]["id"] for v in out["variables"])
    assert len(per_study(run(kg.find_variables(["asthma"])))) >= 15
    assert max(per_study(run(kg.find_variables(["BMI"]))).values()) <= 3


def test_study_concepts_skip_generic():
    study = run(kg.get_study("phs000284"))
    names = {c["concept_name"] for c in study["concepts"]}
    assert study["concepts"] and not names & {"Study", "Family", "Visit"}, names
    assert study["n_generic_concepts"] > 0


def test_faers_last_and_explained():
    out = run(kg.explain_concept("MONDO:0004979"))
    predicates = [g["predicate"] for g in out["relationships"]]
    assert "biolink:has_adverse_event" in predicates and predicates[0] != "biolink:has_adverse_event"
    assert predicates.index("biolink:has_adverse_event") == len(predicates) - 1
    assert any("FAERS" in w for w in out["warnings"])


def test_get_study_caps_datasets():
    study = run(kg.get_study("phs003461"))
    assert study["n_datasets"] == 6155 and len(study["datasets"]) == 20
    assert study["has_description"] is False and study["description"] is None


def test_compact_payload_size():
    assert len(json.dumps(kg.compact(run(kg.find_studies(["asthma"], limit=10))))) < 25_000  # was ~750 KB-class blowups before caps


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_every_returned_field_is_described():
    """Each key a tool returns (full output) is named in that tool's description, so the LLM can read it."""
    from dug_mcp.app import mcp
    docs = {t.name: t.description for t in run(mcp.list_tools())}
    calls = [
        ("list_programs", kg.list_programs()),
        ("search_concepts", kg.search_concepts("asthma", external=False)),
        ("find_variables", kg.find_variables(["asthma"], "asthma", program="RECOVER")),
        ("find_variables", kg.find_variables(THIN[0], program=THIN[1])),
        ("find_studies", kg.find_studies(["asthma"], "ARIC")),
        ("find_studies", kg.find_studies(query="long COVID")),
        ("find_cohort", kg.find_cohort([["asthma"], ["obesity", "BMI"]])),
        ("get_variable", kg.get_variable("phv00000479")),
        ("get_study", kg.get_study("phs003461")),
        ("get_study", kg.get_study("phs000284")),
        ("explain_concept", kg.explain_concept("MONDO:0004979")),
    ]
    missing = {}
    for name, call in calls:
        doc = docs[name]
        missing[name] = sorted({k for k in _keys(run(call)) if not re.search(rf"\b{re.escape(k)}\b", doc)
                                and not (k.endswith("_qualifier") and "*_qualifier" in doc)} | set(missing.get(name, [])))
    assert not any(missing.values()), missing
