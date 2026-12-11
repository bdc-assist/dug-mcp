"""Pure-function tests for dug_mcp.kg (no Redis, no network)."""

import asyncio
import random
from itertools import pairwise

import pytest

from dug_mcp import kg


def test_fts_terms_strips_query_syntax():
    assert kg.fts_terms("covid-19") == "covid 19"  # '-' would mean NOT
    assert kg.fts_terms("Crohn's disease") == "Crohn s disease"
    assert kg.fts_terms("(a|b)*") == "a b"
    assert kg.fts_terms("  ") == ""
    assert kg.fts_terms("history of heart attack", drop_stopwords=True) == "history heart attack"


def test_normalized_and_curie():
    assert kg.normalized("Heart  Attack!") == kg.normalized("heart attack") == "heart attack"
    assert kg.normalized(None) == ""
    assert kg.is_curie("MONDO:0004979") and kg.is_curie("UMLS:C0037369") and kg.is_curie("dbGaP:phv1.v1.p1")
    assert not kg.is_curie("heart attack") and not kg.is_curie("Alzheimer's disease: early onset")


def test_score_sorts_like_the_ranking_key():
    rng = random.Random(0)
    rows = [{"confidence_tier": rng.choice([1, 2, 3]), "lexical_support": rng.choice(["exact", "token", "none", None]),
             "candidate_rank": rng.choice([None, *range(1, 11)]),
             "program_frequency": rng.choice([None, round(rng.uniform(1e-6, 1), 6)])} for _ in range(10_000)]
    keys = [kg.evidence_key(r) for r in rows]
    by_key = sorted(range(len(rows)), key=lambda i: keys[i])
    scores = [kg.score(keys[i]) for i in by_key]
    assert all(a >= b for a, b in pairwise(scores))
    assert all(0 <= s <= 0.9 for s in scores)
    assert kg.evidence_key({}) == (3, 2, 99, 1.0)


def test_id_filter_variants():
    where, p = kg.id_filter("v", "dbGaP:phv00000479.v1.p1")
    assert where == "v.id = $pid OR v.dug_id = $bare"
    assert p == {"pid": "dbGaP:phv00000479.v1.p1", "bare": "phv00000479.v1.p1"}
    assert kg.id_filter("v", "phv00000479.v1.p1")[1] == p
    # synthetic ids: URL-encoded in id, raw in dug_id
    _, p = kg.id_filter("v", "phs002694_4e-bp1%20comments.v1.p1")
    assert p == {"pid": "dbGaP:phs002694_4e-bp1%20comments.v1.p1", "bare": "phs002694_4e-bp1 comments.v1.p1"}
    where, p = kg.id_filter("s", "phs001062")
    assert where == "s.dug_id >= $lo AND s.dug_id < $hi" and p == {"lo": "phs001062.", "hi": "phs001062/"}
    try:
        kg.id_filter("s", "dbGaP:")
        raise AssertionError("empty id accepted")
    except ValueError:
        pass


def test_version_key():
    ids = ["phs001062.v10.p2", "phs001062.v6.p1", "phs001062.v9.p3"]
    assert sorted(ids, key=kg.version_key) == ["phs001062.v6.p1", "phs001062.v9.p3", "phs001062.v10.p2"]


def test_variable_item_builds_evidence_paths():
    e_good = {"concept": "MONDO:1", "concept_name": "a", "confidence_tier": 1, "lexical_support": "exact",
              "candidate_rank": 1, "program_frequency": 0.01, "matched_spans": ["a"], "span_fields": ["name"]}
    e_weak = {"concept": "MONDO:2", "concept_name": "b", "confidence_tier": 2, "lexical_support": "token",
              "candidate_rank": 4, "program_frequency": 0.2}
    row = {"id": "dbGaP:phv1.v1.p1", "dug_id": "phv1.v1.p1", "name": "X", "description": "", "iri": "https://x",
           "studies": [{"id": "dbGaP:phs1.v1.p1", "name": "S1", "iri": "https://s1"}, {"id": "dbGaP:phs1.v2.p1"}, None],
           "datasets": [None], "n_datasets": 0.0, "evidence": [e_weak, None, e_good]}
    item = kg.variable_item(row)
    assert "description" not in item and item["link"] == "https://x"
    assert [s["id"] for s in item["studies"]] == ["dbGaP:phs1.v1.p1", "dbGaP:phs1.v2.p1"]
    assert item["datasets"] == [] and item["n_datasets"] == 0
    paths = item["evidence_paths"]
    assert [p["concept"]["id"] for p in paths] == ["MONDO:1", "MONDO:2"]
    assert paths[0]["triples"] == [["dbGaP:phv1.v1.p1", "biolink:mentions", "MONDO:1"],
                                   ["dbGaP:phs1.v1.p1", "biolink:has_part", "dbGaP:phv1.v1.p1"],
                                   ["dbGaP:phs1.v2.p1", "biolink:has_part", "dbGaP:phv1.v1.p1"]]
    assert item["relevance_score"] == paths[0]["score"] > paths[1]["score"]
    assert [p["concept"]["id"] for p in kg.variable_item(row, {"MONDO:2"})["evidence_paths"]] == ["MONDO:2"]
    assert "link" not in kg.variable_item({**row, "dug_id": "phs1_X.v1.p1"})  # synthetic ids don't resolve


def test_edge_fields_whitelist():
    props = {"id": "x", "original_edge_id": "y", "negated": True, "frequency_qualifier": "HP:0040283",
             "primary_knowledge_source": "infores:hpo-annotations", "publications": [f"PMID:{i}" for i in range(8)]}
    out = kg.edge_fields(props)
    assert out == {"negated": True, "frequency_qualifier": "HP:0040283",
                   "primary_knowledge_source": "infores:hpo-annotations",
                   "publications": [f"PMID:{i}" for i in range(5)], "n_publications": 8}


def test_first_per_description_keeps_one_per_repeated_question():
    pairs = [["v1", "asthma?"], ["v2", "asthma?"], ["v3", "wheeze"], ["v4", "asthma?"], ["v5", "cough"]]
    assert kg.first_per_description(pairs, 3) == ["v1", "v3", "v5"]
    assert kg.first_per_description(pairs, 1) == ["v1"]
    assert kg.first_per_description([], 3) == []


def test_match_program_and_placeholder():
    names = ["BioLINCC", "RECOVER", "TOPMed"]
    assert kg.match_program("recover", names) == "RECOVER"
    assert kg.match_program(" TopMed ", names) == "TOPMed"
    assert kg.match_program("Researching COVID to Enhance Recovery", names) is None
    assert kg.match_program(None, names) is None
    assert not kg.has_description(kg.PLACEHOLDER) and not kg.has_description("") and not kg.has_description(None)
    assert kg.has_description("A cohort study of ...")


def test_compact_keeps_the_explanation_only():
    path = kg.mention_path("dbGaP:phv1.v1.p1", [{"id": "dbGaP:phs1.v1.p1"}],
                           {"concept": "MONDO:1", "concept_name": "a", "confidence_tier": 1, "lexical_support": "exact",
                            "candidate_rank": 1, "candidate_count": 4, "program_frequency": 0.01,
                            "matched_spans": ["a"], "span_fields": ["name"]})
    result = {"variables": [{"id": "dbGaP:phv1.v1.p1", "datasets": [{"id": "d"}], "n_datasets": 1,
                             "evidence_paths": [path]}],
              "studies": [{"id": "s", "datasets": [{"id": "d"}], "study_evidence": [path]}]}
    small = kg.compact(result)
    assert small["variables"][0] == {"id": "dbGaP:phv1.v1.p1", "n_datasets": 1, "evidence_paths": [
        {"via": "mentions", "concept": {"id": "MONDO:1", "name": "a"}, "matched_spans": ["a"], "span_fields": ["name"],
         "lexical_support": "exact", "confidence_tier": 1, "score": path["score"]}]}
    assert small["studies"][0]["datasets"] == [{"id": "d"}]  # study dataset lists stay (get_study caps them)
    assert "triples" not in small["studies"][0]["study_evidence"][0]
    assert "triples" in result["variables"][0]["evidence_paths"][0]  # input untouched


def test_closeness_tolerates_plurals_and_stopwords():
    assert kg.content_words("Kids with Asthma") == ["kid", "asthma"]
    assert kg.content_words("bus") == ["bus"]  # 3 letters: kept
    assert kg.closeness("covid", "COVID-19", ["severe COVID-19"]) == (1, False)
    assert kg.closeness("covid", "Post-COVID Conditions (Long COVID)", ["Chronic COVID"]) == (1, True)  # name wins ties
    assert kg.closeness("kidney stones", "nephrolithiasis", ["Kidney stone"]) == (0, True)
    assert kg.closeness("pediatric asthma", "asthma", ["Epinephrine; asthma"]) is None  # one name holds them all
    assert kg.closeness("heart attack in women", "heart attack", []) is None
    assert kg.closeness("the", "the end", []) is None


def test_sub_phrases_longest_then_rightmost_then_head_noun():
    assert kg.sub_phrases("heart attack in women") == ["attack in women", "heart attack", "women"]
    assert kg.sub_phrases("pediatric asthma") == ["asthma"]
    assert kg.sub_phrases("kids with asthma") == ["asthma"]  # 'with asthma' / 'kids with' end on a stopword
    assert kg.sub_phrases("severe acute respiratory syndrome") == [
        "acute respiratory syndrome", "severe acute respiratory", "respiratory syndrome", "acute respiratory",
        "severe acute", "syndrome"]
    assert kg.sub_phrases("covid") == [] and kg.sub_phrases("") == []


def test_phrase_query_and_thin_rule():
    assert (kg.phrase_query(["COPD", "chronic obstructive pulmonary disease", "copd", "the", "Crohn's"])
            == '"copd" | "chronic obstructive pulmonary disease" | "crohn s"')
    assert kg.phrase_query(["of the"]) == ""
    assert kg.is_thin(9, 183, 175)            # COPD on bdc-all-v2: 9 linked, 183 mention it
    assert kg.is_thin(0, 5, 5)                # nothing linked at all
    assert not kg.is_thin(1149, 1254, 115)    # asthma
    assert not kg.is_thin(10, 30, 19)         # too few unlinked hits
    assert not kg.is_thin(100, 150, 25)       # links cover at least half
    assert not kg.is_thin(0, 0, 0)


def test_programs_described():
    assert kg.programs_described("long COVID", kg.PROGRAM_INFO) == ["RECOVER"]
    assert set(kg.programs_described("covid", kg.PROGRAM_INFO)) == {"COVID19", "RECOVER"}
    assert kg.programs_described("sickle cell", kg.PROGRAM_INFO) == ["CureSC"]
    assert kg.programs_described("asthma", kg.PROGRAM_INFO) == []
    assert kg.programs_described("the", kg.PROGRAM_INFO) == []


def test_study_concepts_hide_generic_and_rank_specific_first():
    c = [{"concept": "UMLS:study", "confidence_tier": 1, "lexical_support": "exact"},
         {"concept": "HP:common", "confidence_tier": 1, "lexical_support": "exact"},
         {"concept": "HP:rare", "confidence_tier": 1, "lexical_support": "exact"},
         {"concept": "HP:token", "confidence_tier": 1, "lexical_support": "token"},
         {"concept": "HP:weak", "confidence_tier": 2, "lexical_support": "exact"}]
    share = {"UMLS:study": 0.8, "HP:common": 0.05, "HP:rare": 0.006}
    keep, hidden = kg.study_concepts(c, share)
    assert [x["concept"] for x in keep] == ["HP:rare", "HP:common", "HP:token", "HP:weak"]
    assert hidden == 1


def test_check_graph_refuses_a_graph_without_concept_names(monkeypatch):
    async def no_name_index(cypher, **params):
        return [{"label": "biolink:NamedThing"}, {"label": "biolink:StudyVariable"}]

    monkeypatch.setattr(kg, "run", no_name_index)
    with pytest.raises(RuntimeError, match="ConceptName"):
        asyncio.run(kg.check_graph())
