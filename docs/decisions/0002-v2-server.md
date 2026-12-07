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
