# DUG MCP Server

## v2 server (`dug_mcp/`), replacing `redismcp_server.py`

MCP tools and the Data Portal REST API over the dug-kg-builder **v2** graph (`bdc-all-v2`), from one
query layer (`dug_mcp/kg.py`). Results are ranked by the edge evidence the v2 build adds
(`confidence_tier` <= 2, then lexical support, candidate rank, program frequency). Every variable/study
carries `evidence_paths`: the matched words, field, tier and the graph triples behind the match.
Decisions: `docs/decisions/0002-v2-server.md`.

The graph must come from dug-kg-builder with concept names (bdc-assist/dug-kg-builder#4 or later): the
server checks for the `ConceptName` index at startup and refuses to start without it. The examples use a
local FalkorDB on port 16381 serving that build as `bdc-all-v2`.

```bash
uv sync
REDIS_HOST=127.0.0.1 REDIS_PORT=16381 REDIS_GRAPH_NAME=bdc-all-v2 uv run uvicorn dug_mcp.app:app --port 8000
#   /mcp  MCP streamable HTTP     /sse  MCP SSE (legacy clients)     /docs  REST OpenAPI     /health
uv run python -m dug_mcp.app --stdio                       # MCP over stdio (Claude Desktop)

uv run python -m pytest                                    # unit tests; live tests skip
DUG_TEST_REDIS=redis://127.0.0.1:16381 uv run python -m pytest tests/test_live.py   # gates vs eval gold data
```

| MCP tool | REST | What |
|---|---|---|
| `list_programs` | `GET /programs` | The 12 BDC programs (RECOVER, TOPMed, BioLINCC, ...) with study/variable counts |
| `search_concepts` | `GET /search/concepts?q=` | Concepts by name/synonym, exact matches first, with variable counts |
| `find_variables` | `GET /variables?concept=&q=` | Variables for concepts/terms, best evidence first; `text_matches` reach unannotated variables |
| `find_studies` | `GET /studies?concept=&q=` | Studies about a topic (description first, then variable counts); title search |
| `find_cohort` | `GET /cohort?group=a,b&group=c` | Studies covering every group (AND), alternatives within a group (OR), intersected in the graph |
| `get_variable` | `GET /variables/{id}` | One variable (prefixed, bare or versionless id): studies, datasets, concept links |
| `get_study` | `GET /studies/{id}` | One study (newest version for `phs…` without version): concepts, datasets, counts |
| `explain_concept` | `GET /concepts/{id}/neighbors` | ROBOKOP neighbours by predicate, negated edges first, with provenance |
| `cypher` | — | Read-only Cypher; registered only with `DUG_ENABLE_CYPHER=1` |

`program=` restricts find_variables / find_studies / find_cohort. find_variables groups a question repeated
at each visit (same description, same study) into one item with `repeats` and takes each study's best item in
turn (`group_repeats=false` to list each, in evidence order). `compact` drops evidence triples and dataset
lists: on by default for MCP tools, off for REST. get_study returns the largest `max_datasets` (20) datasets
plus `n_datasets`, and its description's specific concepts (generic ones counted in `n_generic_concepts`).
When far more variables mention a term than link to its concept, the tools warn ("thin coverage") and
find_variables returns `text_matches`; rankings and counts stay concept-only.

Env: `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`, `REDIS_GRAPH_NAME` (default `bdc-all-v2`),
`DUG_QUERY_TIMEOUT_MS` (5000), `DUG_ENABLE_CYPHER` (0). Text resolves to concepts locally through the
`ConceptName` full-text index, so the graph must come from dug-kg-builder#4 or later. Without an exact match,
a term falls back to the closest name, then to part of the term; Name Resolution SRI / SapBERT are called
only when both fail.

Everything below documents the v1 server (`redismcp_server.py`, old `test` graph), which stays until cutover.

---

A [Model Context Protocol (MCP)](https://modelcontextprotocol.io) server for querying a biomedical knowledge graph stored in Redis (RedisGraph). Supports both **stdio** (Claude Desktop) and **SSE** (HTTP) transports.

## Overview

This server exposes a biomedical knowledge graph as MCP tools and prompts, enabling LLMs and AI agents to:

- Search for diseases, phenotypes, and other biomedical concepts by name
- Enrich searches with synonyms using [Name Resolution SRI](https://name-resolution-sri.renci.org) and [SAP-BERT](https://github.com/cambridgeltl/sapbert)
- Discover study variables connected to a concept via **semantic biolink relationships** — not keyword matching
- Identify studies feasible for multi-condition cohort analysis
- Traverse concept relationships and find paths between entities
- Execute TRAPI and raw Cypher queries for advanced use cases

## How Variable Discovery Works

The key design principle: **the Knowledge Graph decides which variables are relevant.**

```
Natural language query: "asthma"
            │
            ▼
  Step 1 — Synonym Enrichment
    Name Resolution SRI + SAP-BERT
    "asthma" → MONDO:0004979, MONDO:0004784,
               HP:0002099, UMLS:C0004096 ...
            │
            ▼
  Step 2 — KG Semantic Query
    MATCH (concept)-[biolink:related_to]-(variable:StudyVariable)
    WHERE concept.id IN [enriched CURIEs]
    → Only variables with a proven biolink relationship
      are returned. No keyword noise.
            │
            ▼
  Step 3 — Study Resolution
    Variable IDs → Study nodes via KG edges
    → Returns study names, IDs, and matched concepts
```

A variable only appears in results if the Knowledge Graph has established a semantic relationship between the concept and that variable via a biolink edge.

## Architecture

```
User / Claude Desktop / API Client
            │
            ▼
    redis-graph-agent  (port 8080)
      - REST API for natural language queries
      - LLM reasoning via vLLM (tool-calling mode)
            │
            ▼
    redis-mcp-server  (port 8000)
      - MCP tools and prompts over SSE
      - Synonym enrichment: Name Resolution SRI + SAP-BERT
      - KG semantic variable and study discovery
            │
            ▼
      Redis (RedisGraph)
      Knowledge Graph (FalkorDB)
```

---

## Using with Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "redis-graph": {
      "url": "http://localhost:8000/sse"
    }
  }
}
```

Restart Claude Desktop after updating the config.

---

## Using the Agent API

### Via Swagger UI

Navigate to `/docs` on the running agent service.

### Via curl

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"query": "find study variables related to asthma"}'
```

### Request body

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | Natural language question |
| `max_results` | int | 20 | Max results per tool call |
| `system_prompt` | string | built-in | Override the system prompt |

### Response

```json
{
  "answer": "Found 20 study variables related to asthma...",
  "tools_used": ["search_concepts"],
  "tool_results": [...]
}
```

---

## Available Tools

All tools return JSON. Below is each tool, what it does, and a concrete example.

---

### `search_concepts`

Search for biomedical concepts by name, or find study variables related to a concept with **automatic synonym enrichment**.

When `find_variables=true`, the term is expanded via Name Resolution SRI and SAP-BERT (up to 10 results each). The combined CURIEs and labels are used to search the graph for connected `StudyVariable` nodes. Results are **deduplicated by variable** — each variable appears once with a `matched_concepts` array showing which concepts matched and via which predicate. The `limit` applies to unique variables, not raw rows. If either enrichment service is unavailable, a `warnings` field is included in the response so partial results are never silent.

**Find concepts by name:**
```json
{ "search_term": "asthma" }
```

**Filter by node type:**
```json
{ "search_term": "asthma", "node_type": "Disease" }
```

**Find variables with synonym enrichment:**
```json
{ "search_term": "asthma", "find_variables": true, "limit": 20 }
```

Example response shape for `find_variables=true`:
```json
{
  "search_term": "asthma",
  "enrichment": { "curies": ["MONDO:0004979", "..."], "labels": ["asthma", "..."] },
  "total_results": 20,
  "variables": [
    {
      "variable_id": "phv00425822.v1.p1",
      "variable_name": "p_asth",
      "variable_description": "lung, asthma/wheezing/reactive airway",
      "matched_concepts": [
        { "concept_id": "MONDO:0004979", "concept_name": "asthma", "concept_type": "biolink:Disease", "predicate": "biolink:related_to" },
        { "concept_id": "MONDO:0004784", "concept_name": "allergic asthma", "concept_type": "biolink:Disease", "predicate": "biolink:related_to" }
      ]
    }
  ]
}
```

---

### `get_concept_graph`

Get the subgraph around a concept. Also works when the starting node is a **variable** (`phv…` or `phs…_…`) — in that case the query is flipped to return the concepts and study the variable belongs to.

- **Depth 1** — returns all directly connected nodes of any type
- **Depth 2** — traverses concept → StudyVariable → Study, with a count of how many other concepts each variable links to
- **Variable as input** — returns concepts linked to the variable and its parent study

**Direct neighbors:**
```json
{ "concept_id": "MONDO:0004979", "expand_depth": 1 }
```

**Variables and studies:**
```json
{ "concept_id": "MONDO:0004979", "expand_depth": 2, "limit": 50 }
```

**Starting from a variable:**
```json
{ "concept_id": "phv00425822.v1.p1", "expand_depth": 2 }
```

---

### `get_concept_connections`

List every entity directly connected to a node — relationship direction (`in`/`out`), relationship type (in `biolink:` notation), node type, name, and ID. Also returns the **concept name** and a type-count summary. Works with both concept CURIEs and variable IDs. Optionally filter by node type.

**All connections:**
```json
{ "concept_id": "MONDO:0004979" }
```

**Only connected studies:**
```json
{ "concept_id": "MONDO:0004979", "node_type_filter": "Study" }
```

**Only connected variables:**
```json
{ "concept_id": "MONDO:0004979", "node_type_filter": "StudyVariable" }
```

**Inspect a variable's connections:**
```json
{ "concept_id": "phv00430345.v1.p1" }
```

---

### `search_variables_by_name`

Search for `StudyVariable` nodes by name fragment or by partial ID. Unlike `search_concepts`, this targets only variables and supports ID prefix matching.

**By name fragment:**
```json
{ "search_term": "bmi" }
```

**By partial phv ID:**
```json
{ "search_term": "phv00430" }
```

---

### `find_highly_connected_variables`

Find `StudyVariable` nodes with the most connections to biomedical concepts — useful for discovering the most broadly relevant variables across disease areas.

```json
{ "min_connections": 5, "limit": 20 }
```

---

### `expand_concept`

Traverse the concept graph N hops from a starting node, returning related concepts with hop distance and path relationship types. Optionally filter by relationship type.

**All related concepts within 2 hops:**
```json
{ "concept_id": "MONDO:0004979", "max_hops": 2 }
```

**Filter by relationship type:**
```json
{ "concept_id": "MONDO:0004979", "max_hops": 2, "relationship_types": ["related_to"] }
```

---

### `find_concept_paths`

Find the shortest path(s) between two biomedical concepts. The path is tried in both directions (forward then reverse) since FalkorDB only supports directed `shortestPath`.

```json
{
  "source_id": "MONDO:0004979",
  "target_id": "CHEBI:28534",
  "max_path_length": 3
}
```

Returns `node_ids`, `node_names`, `node_types`, and `relationship_types` for each hop along the path. Example result:

```json
{
  "total_paths": 1,
  "paths": [
    {
      "path_length": 2,
      "node_ids":   ["MONDO:0004979", "NCBIGene:2944", "CHEBI:28534"],
      "node_names": ["asthma", "HSP90AA1", "homogentisic acid"],
      "node_types": ["biolink.NamedThing", "biolink.NamedThing", "biolink.NamedThing"],
      "relationship_types": ["biolink.related_to", "biolink.related_to"]
    }
  ]
}

---

### `list_graph_schema`

List all node types in the graph with counts. Recommended as a first step for any LLM to understand what data is available.

```json
{ "show_counts": true }
```

---

### `trapi_query`

Query the knowledge graph using a standard [TRAPI (Translator Reasoner API)](https://github.com/NCATSTranslator/ReasonerAPI) query graph. Automatically handles the biolink predicate hierarchy — querying a parent predicate like `biolink:related_to` also matches all child predicates. Returns clean JSON with `category`, `id`, and `name` fields for each node.

**Disease → StudyVariable (by CURIE):**
```json
{
  "qgraph": {
    "nodes": {
      "disease": {"ids": ["MONDO:0004979"], "categories": ["biolink:Disease"]},
      "variable": {"categories": ["biolink:StudyVariable"]}
    },
    "edges": {
      "e0": {"subject": "disease", "object": "variable"}
    }
  },
  "limit": 10
}
```

**PhenotypicFeature → StudyVariable:**
```json
{
  "qgraph": {
    "nodes": {
      "phenotype": {"categories": ["biolink:PhenotypicFeature"]},
      "variable": {"categories": ["biolink:StudyVariable"]}
    },
    "edges": {
      "e0": {"subject": "phenotype", "object": "variable"}
    }
  }
}
```

The `cypher_used` field in the response shows the generated Cypher for transparency and debugging.

---

### `find_variables`

Find study variables semantically linked to a biomedical concept using the knowledge graph. Automatically enriches the keyword with synonyms and related CURIEs via Name Resolution SRI + SAP-BERT, then queries the KG to return only variables with a proven biolink relationship to the concept.

**Use this when you have a keyword and want to discover which study variables relate to it.** Unlike `search_variables_by_name` (which matches on variable name text), this tool understands medical synonyms — searching "heart attack" also finds variables linked to "myocardial infarction", "MI", "STEMI", etc.

**By keyword (semantic enrichment, default):**
```json
{ "keyword": "asthma", "semantic": true, "limit": 20 }
```

**By phv IDs (look up specific variables in the KG):**
```json
{ "phv_ids": ["phv00425822", "phv00347788"], "limit": 20 }
```

**By keyword, literal match only:**
```json
{ "keyword": "asthma", "semantic": false, "limit": 10 }
```

**Recommended chain for single-concept variable discovery:**
```
find_variables(keyword) → review variables → use variable IDs with get_concept_connections or find_cohort_variables
```

---

### `find_cohort_variables`

Find study variables for **multiple biomedical concepts simultaneously** and identify which studies contain variables for all of them — the core tool for multi-condition cohort feasibility analysis.

For each concept, synonym enrichment finds matching variables in the KG. Variables are then resolved to studies directly via the Knowledge Graph (no PIC-SURE dependency). Studies are grouped by which concepts they cover: `feasible_studies` have variables for all concepts; `partial_studies` are missing at least one.

Each variable's `matched_concepts` entry carries both the concept name and the top enriched CURIEs used to find it.

**Asthma AND obesity cohort:**
```json
{ "concepts": ["asthma", "obesity"], "limit": 10 }
```

**Three-condition query:**
```json
{ "concepts": ["asthma", "obesity", "hypertension"], "variables_per_concept": 30 }
```

Example response shape:
```json
{
  "concepts_searched": ["asthma", "COPD"],
  "enrichment_summary": [
    { "concept": "asthma", "curies_found": 12, "variables_in_kg": 20 },
    { "concept": "COPD",   "curies_found": 8,  "variables_in_kg": 15 }
  ],
  "feasible_studies_count": 2,
  "feasible_studies": [
    {
      "study_id":        "phs000007.v31.p12",
      "study_name":      "Framingham Cohort",
      "concepts_found":  ["asthma", "COPD"],
      "concepts_missing": [],
      "variables": [
        {
          "variable_id":   "phv00009088.v9.p15",
          "variable_name": "D360",
          "study_id":      "phs000007.v31.p12",
          "matched_concepts": [
            {
              "concept": "asthma",
              "curies":  ["MONDO:0004979", "MONDO:0004784", "MONDO:0001491"]
            }
          ]
        }
      ]
    }
  ],
  "partial_studies": [...],
  "_sources": [
    { "title": "Framingham Cohort", "link": "https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000007", "type": "dbgap-study" }
  ]
}
```

**Recommended chain for multi-condition cohort building:**
```
find_cohort_variables(concepts) → review feasible_studies → use variable IDs with get_concept_connections or find_variables
```

---

### `cypher_query`

Execute a raw Cypher query directly against RedisGraph. Use backticks for biolink labels containing dots.

**Count all diseases:**
```cypher
MATCH (n:`biolink.Disease`) RETURN COUNT(n)
```

**Find concepts connected to a variable:**
```cypher
MATCH (v:`biolink.StudyVariable` {id: "phv00430345.v1.p1"})--(c)
RETURN labels(c)[0] AS type, c.name AS name, c.id AS id
LIMIT 20
```

---

## Provenance — `_sources`

Every tool that touches study data appends a `_sources` array to its response. Each entry is a dbGaP study link:

```json
"_sources": [
  {
    "title": "Framingham Cohort",
    "link":  "https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000007",
    "type":  "dbgap-study"
  }
]
```

This makes provenance machine-readable and uniform across all tools — downstream agents or UIs can aggregate `_sources` from multiple tool calls to show a consolidated list of studies that contributed to an answer, without needing to parse each tool's specific response structure.

Tools that emit `_sources`: `search_concepts`, `get_concept_graph`, `find_cohort_variables`.

---

## Available Prompts

When connected via Claude Desktop or another MCP client, these prompts appear as guided workflows:

| Prompt | Arguments | Description |
|---|---|---|
| `find_variables_for_concept` | `concept` | Synonym-enriched search for study variables |
| `explore_concept` | `concept_id` | Full exploration: connections, studies, subgraph |
| `find_studies_for_disease` | `disease_name` | End-to-end: disease name → matching studies |
| `explain_variable` | `variable_id` | Plain-language explanation of what a variable measures |
| `find_path_between_concepts` | `concept_a_id`, `concept_b_id` | Relationship path between two concepts |

---

## Local Development

### Prerequisites

- Python 3.12+
- Redis with RedisGraph module running locally

### Installation

```bash
uv sync                      # from pyproject.toml + uv.lock
source .venv/bin/activate    # or prefix the commands below with `uv run`
```

### Run MCP server (stdio mode)

```bash
REDIS_HOST=localhost \
REDIS_PORT=6379 \
REDIS_PASSWORD=<password> \
REDIS_GRAPH_NAME=<graph_name> \
  python3 redismcp_server.py
```

### Run MCP server (SSE mode)

```bash
REDIS_HOST=localhost \
REDIS_PORT=6379 \
REDIS_PASSWORD=<password> \
REDIS_GRAPH_NAME=<graph_name> \
  python3 redismcp_server.py --transport sse --port 8000
```

### Run agent

```bash
MCP_SERVER_URL=http://localhost:8000/sse \
VLLM_URL=<your_vllm_endpoint>/v1 \
MODEL=<model_name> \
  uvicorn agent_api:app --host 0.0.0.0 --port 8080
```

### Container image

CI builds `ghcr.io/bdc-assist/dug-mcp:sha-<commit>` on every push to `main` (see `.github/workflows/ci.yml`). A merge whose PR title is `feat:`, `fix:` or breaking (`!`) is also released: tag `vX.Y.Z`, a GitHub Release, image tags `X.Y.Z` / `X.Y` on the same digest, and the Helm chart in `chart/` published as `oci://ghcr.io/bdc-assist/charts/dug-mcp` with the same version. Environments (hosts, Redis, vLLM) live in the private `bdc-assist/deploy` repo; `k8s/` is superseded by `chart/`. One image runs both processes, listening on `$PORT` (default `8000`), as UID `10001`:

```bash
docker run -p 8000:8000 --env-file .env <image>                       # MCP server (SSE); health: /health
docker run -p 8000:8000 --env-file .env <image> \
  sh -c 'exec uvicorn agent_api:app --host 0.0.0.0 --port ${PORT:-8000}'   # agent API; health: /health
```

---

## Kubernetes Deployment

Helm chart `chart/` deploys MCP server + agent (+ ingresses); one release per Redis graph backend, resources named `<release>-mcp` / `<release>-agent`. It renders through the bdc-assist/ci `common` chart (digest-only image, UID 10001, read-only root, probes, limits) and is published with each release as `oci://ghcr.io/bdc-assist/charts/dug-mcp`. `server: legacy` (default) runs `redismcp_server.py`; `server: v2` runs `dug_mcp.app` (`/mcp`, `/sse`, REST) for a v2 graph. Values: `chart/values.yaml`; the Redis password reaches only the MCP server.

New releases and their values live in the private `bdc-assist/deploy` repo. The two below were installed from this chart's earlier version (`k8s/chart`); their `k8s/values-*.yaml` still work with `chart/` plus an `image.digest`. The new chart's label selectors differ, and a Deployment's selector can't change, so moving them onto it means reinstalling, not `helm upgrade`.

| Release | Values | Backend | Hosts |
|---|---|---|---|
| `dug-search` | `k8s/values-search.yaml` | `search-redis-master.bdc-search-dev`, graph `test` | `dug-mcp` / `dug-agent.apps.renci.org` |
| `dug-bdc-all` | `k8s/values-bdc-all.yaml` | `dug-redis` (`k8s/redis.yaml`), graph `bdc-all` | `dug-mcp-bdc-all` / `dug-agent-bdc-all.apps.renci.org` |

```bash
kubectl apply -f k8s/redis.yaml   # FalkorDB backend for dug-bdc-all; dump-loading steps in file header
helm dependency build chart       # fetches the common chart
helm upgrade --install dug-search chart -n bdc-assist-dev -f k8s/values-search.yaml --set image.digest=sha256:<digest>
helm upgrade --install dug-bdc-all chart -n bdc-assist-dev -f k8s/values-bdc-all.yaml --set image.digest=sha256:<digest>
# a new digest rolls the pods; images are pinned by digest, never :latest
```

Namespace quota is `limits.memory=8Gi`; `dug-redis` takes 4Gi, each release 1Gi.

---

## Configuration

### MCP Server

| Variable | Description |
|---|---|
| `REDIS_HOST` | Redis hostname |
| `REDIS_PORT` | Redis port |
| `REDIS_PASSWORD` | Redis auth password |
| `REDIS_GRAPH_NAME` | RedisGraph graph name |

### Agent

| Variable | Description |
|---|---|
| `MCP_SERVER_URL` | SSE endpoint of the MCP server (e.g. `http://redis-mcp-server:8000/sse`) |
| `VLLM_URL` | vLLM OpenAI-compatible endpoint |
| `MODEL` | LLM model name served by vLLM |
| `MAX_TOOL_TURNS` | Max tool call iterations per query (default: `5`) |
