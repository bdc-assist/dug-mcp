# 0002: v2 server on the dug-kg-builder graph

Dec 4, 2026. Replaces `redismcp_server.py`, which can't read the v2 graph (`biolink:` labels, `dbGaP:` ids,
label order) and carries the six bugs listed in `bdc_dug_kg_mcp_architecture_roadmap.html` §02.

| Choice | Why |
| --- | --- |
| New package `dug_mcp/` (`kg.py` queries, `app.py` transports); v2 graph only. The old server stays until cutover. | Nearly every old query needed a rewrite; the old server still serves the `test` graph in dev. |
| One query layer for the MCP tools and the Data Portal REST API (`/docs`). | Milestone 1.4.1 (MOD 29, Dec 30 2026); one ranking and one evidence format for both. |
| `redis==4.6.0` async graph client, read-only queries, parameters only, timeout on every query. | No new dependency (the `falkordb` client needs redis>=8). Parameters stop Cypher injection and enable plan caching. |
| Default filter `confidence_tier <= 2`; order by tier, lexical support, candidate rank, program frequency. | v2 eval: drops 6.7% of mentions and <1% of correct ones; tier 1 alone loses 39–59% of correct ones. Same order the eval judged. |
| Concept search: graph full-text index, exact name/synonym first, then most variables. SRI/SapBERT only without an exact match. | 48 lay terms: hit@1 0.94, hit@10 0.96 locally in ~10 ms, vs two ~10 s external calls on every search before. |
| Cohorts intersected in Cypher, AND across groups, OR within a group. | Matches all 10 eval cohort pairs; the old 20-variable sample missed most studies. |
| Eight task tools; `trapi_query`, path/schema/hub tools and MCP prompts dropped. Raw `cypher` only with `DUG_ENABLE_CYPHER=1`, read-only. | Fewer, evidence-returning tools; the old prompts pointed at tools that no longer exist; the old `cypher_query` could write. |
| Program filter (`program=`) on every search, `list_programs`, and program names in the server instructions. A `find_studies` query that is exactly a program name becomes the filter. | Claude Desktop test: program membership was in every result but undiscoverable; "RECOVER" resolved to the concept "Recovering from". |
| In `find_studies`, `query` resolves to concepts only on an exact match; `concepts=` stays lenient. Title matching = name substring, then full text. | A loose concept swap is noise when the user typed a study or program name; substring catches code-style names (`C4R_ARIC_…`). |
| Repeated variables grouped by (study, description), not by dataset. | RECOVER asks each question per visit with one description. A dataset is a single field in RECOVER but a whole table elsewhere, so grouping by dataset would merge unrelated variables. |
| `compact` output on by default for MCP, off for REST; `get_study` caps datasets at 20. | RECOVER Pediatrics has 6,155 datasets (~750 KB response). LLMs need the matched words, not triples; the Portal and UI keep full evidence. |
| Studies keep about_concept-first ranking; "No Study Description Available" is treated as no description (`has_description: false`). | 43 studies carry that placeholder. Ranking by variable counts alone would put RECOVER (172k variables) on top of most topics. |
| `/mcp` (streamable HTTP, stateless) and `/sse` on the same app. | bdc-assist moves to `/mcp`; `agent_api.py` and old clients keep `/sse` until cutover. |

Query rules learned on the live graph are at the top of `dug_mcp/kg.py` (name every edge: FalkorDB drops rows
after an aggregation otherwise; one indexed start per MATCH; types from `category[0]`).

Cutover (not done yet): load the v2 dump where dev can reach it (FalkorDB 4.22.x), point the chart values
at `bdc-all-v2`, switch the Dockerfile `CMD` to `uvicorn dug_mcp.app:app`, update bdc-assist
(`mcp_servers.yaml` → `/mcp`, `prompts.yaml` tool names) and `agent_api.py`'s prompt, then delete
`redismcp_server.py` and the `reasoner-transpiler` dependency.

Follow-ups for dug-kg-builder: drop the "No Study Description Available" placeholder at build time; add
study-level population metadata (age group, sex) if dbGaP provides it, since there is no way to search
"studies in children" except by text; consider name tokens for code-style study names.

## Review response (Dec 11, 2026)

The team's review of the deployed v2 server. Missing concept links are fixed in the graph (dug-kg-builder#4:
lexical links, tier 1 = exact, `ConceptName` index); the server reports what is left and never mixes text hits
into rankings or counts, so the KG-first rule needs no exception. Numbers are from the rebuilt graph (local
FalkorDB, warm) unless they say `bdc-all-v2` (the Nov 24 build).

| Choice | Why |
| --- | --- |
| Concept search reads the builder's `ConceptName` index (one node per name or synonym, best name per concept), exact name/synonym first, then most variables. No fallback to the `NamedThing` index: the server needs a graph from dug-kg-builder#4 on. | In `NamedThing` a concept's names are one text, so concepts with many synonyms score low: "covid" put COVID-19 about 19th of 183 hits. The 48 lay terms: hit@1 0.958, hit@10 0.958 (misses: preterm birth, blood thinner). Ordering the non-exact hits by closeness gave the same numbers, so `search_concepts` keeps full-text order for them. |
| Loose resolution without an exact match (`find_variables`, `find_cohort`, `find_studies(concepts=)`): (1) closest name: a name or short synonym holding every word of the term, plurals and stopwords aside, fewest extra words, the concept's own name before a synonym, then most variables, read from up to 1,000 full-text hits; (2) exact match on a sub-phrase, longest and rightmost first, single words only as the head noun, with a warning naming the dropped words; (3) Name Resolution / SapBERT. `find_studies(query=)` stays exact-only. | The old pick, the first full-text hit with variables, chose "severe COVID-19" (10 variables) for "COVID" and Epinephrine for "pediatric asthma" (both words spread over two drug-label synonyms). Now COVID → COVID-19, pediatric asthma / kids with asthma → asthma, heart attack in women → myocardial infarction, preterm birth → Birth (warned); 30–160 ms per `find_variables` call. External calls now run only after both local steps fail. **Changed from the plan:** the name-before-synonym tie-break. Without it "COVID" went to long COVID (UMLS:C5706081, 15,060 variables through its synonym "Chronic COVID") over COVID-19 (11,928), both one extra word away. Not counting numbers as words fixed that too but special-cases digits. |
| The server checks for the `ConceptName` full-text index at startup (`kg.check_graph`, in the app lifespan) and refuses to start without it. | FalkorDB answers a query on a missing full-text index with no rows, not an error: on an older graph every text term would resolve to nothing and fall through to Name Resolution / SapBERT. A pod that won't start says so; empty searches don't. |
| `hub` counts only Dug's annotator links (`link_source` absent), as the builder's lexical pass does (`MAX_DUG_VARIABLES`); `n_variables` still counts all links. | With all links, 31 concepts pass 5,000; three are new: long COVID 15,060 (annotator 42), COVID-19 11,928 (887), Systemic arterial pressure 5,062 (475). With annotator links only, the list is the 28 hubs of `bdc-all-v2`, unchanged. Costs 2–11 ms. |
| Thin-coverage report. Probe: variable text (full-text phrases, within `program`) for the input terms and the resolved concepts' names; a CURIE probes the name only. Thin = nothing linked while the text has hits, or fewer linked variables than half the text hits with at least 20 unlinked. `find_variables` warns with both counts and returns `text_matches` (even without `query`) and `text_total`; `find_studies` / `find_cohort` warn with the unlinked count and the `find_variables(query=...)` call. Skipped when every concept is a hub. | Dug's annotator misses abbreviations: on `bdc-all-v2` 9 variables linked to COPD while 361 say "copd", and none of 3,863 RECOVER variables saying "covid" linked to COVID-19. The rebuild fixes those (COPD 450 linked; COVID-19 10,344 in RECOVER) but not every term: EKG has 0 links in RECOVER and 874 text hits; ECG 314 links and 11,234 text hits. Merging text hits into results would make rankings and cohort counts depend on word matches. The probe costs 5–80 ms. |
| Grouped variable pages (`group_repeats`) go round robin across studies within each (tier, lexical support) band: every study's best item, then every study's second, each by the full key. `group_repeats=false` keeps the eval order. | Page 1 tied at score 0.899 and the last tie-breaker, `program_frequency`, sorts the largest programs first, so BioLINCC/RECOVER filled page 1 for every concept. Page 1 now covers 25 studies for asthma, BMI and Symptom, 24 for hypertension; the page query costs about 20 ms more on the Symptom hub (39k variables). |
| `get_study`: description concepts named in at least 10% of study descriptions (any tier) are left out and counted in `n_generic_concepts`; the rest go by tier, exact lexical support, then rarest across descriptions. | "Study" is in 330 of 345 descriptions and 235 concepts are in 10% or more, so they filled the 20 slots. Rarest-first also lifts one-off words ("Morning", "Before"). A biomedical-category proxy over 286 studies scored rarest 0.572, span count then rarity 0.577, span count × rarity 0.581: too close to justify leaving the plan's order. |
| Static one-line program descriptions (`PROGRAM_INFO`, wording to confirm with the team) in `list_programs`. A `find_studies` query whose words all appear in a description adds that program's 5 largest studies to `title_matches`, with a warning suggesting `program=`. | RECOVER studies have code names and placeholder descriptions, so "long COVID" never reached them. |
| `explain_concept` lists `has_adverse_event` groups last and adds a FAERS warning; source metadata is passed through unchanged. | Groups are ordered by edge count and FAERS's 67 edges led asthma's list, labelled knowledge_assertion / manual_agent upstream (to report to ROBOKOP). They are reporting associations. |
| No change for MESA → UMLS:C4300229 or BODE as `biolink:Publication`; the glossary explains Publication. | The MESA concept has the synonym "MESA" and links at tier 1 to the 4 MESA studies. NodeNorm types UMLS intellectual products (indexes, scores, forms) as Publication. |
