# 0001: Adopting the bdc-assist image standard

Nov 30, 2026. Step 2 (pilot) of `bdc-assist/ci` `STANDARD.md`. Packaging and CI, plus one dependency bump (`mcp`); no application code changed.

| Choice | Why |
| --- | --- |
| Dependencies moved from `requirements.txt` + the Dockerfile's inline `pip install` into `pyproject.toml` with `uv.lock`. `redis==4.6.0` pin kept. | Spec: install only from a lockfile. |
| `mcp` pin moved from `==1.27.1` (set Sep 3 to match bdc-search-dev) to `==1.30.0`. | Clears four HIGH CVEs Trivy reports on 1.27.1 (CVE-2026-52869, -52870, -59950, -115563). Decided Nov 30. Tested locally: the agent connects to the MCP server over SSE with a non-localhost Host header and loads all 12 tools. Not tested against bdc-search-dev. |
| `version = "0.0.0"`, not maintained. | Versions live in git tags, image tags and GitHub Releases, cut on every `feat:`/`fix:`/breaking merge (ci v1.2.0, `STANDARD.md` decision 0003); the first release is `v0.1.0`. |
| The container listens on `$PORT` through `sh -c 'exec …'` in `CMD` (and in the agent command). | Spec requires `PORT`; `redismcp_server.py` takes `--port` and uvicorn has no `PORT` variable. `exec` makes the server PID 1, so SIGTERM stops it cleanly (tested: exit 0). |
| Both processes keep their existing `/health` endpoint. | Spec: keep an existing health endpoint and declare it in the chart. |
| CI `test` step is an import check of both entrypoints. | No test suite on `main` yet. |
| Ruff findings in `agent_api.py` and `redismcp_server.py` are ignored per file, not fixed. | They predate CI; fixing them changes code. `dug_mcp/` replaces `redismcp_server.py` (see 0002). |
| `linux/amd64` only (was amd64 + arm64). | Decided Nov 30: nobody needs arm64. |
| `k8s/` manifests left as they are (still `:latest`). | The deploy repo replaces them in step 7; nothing deploys from new tags until then. `:latest` stays untouched per spec. |
| `chart/` is #5's chart moved from `k8s/chart`: same values (`redis`, `agent`, `ingress.mcpHost/agentHost`) and names (`<release>-mcp` / `<release>-agent`, agent on 8080), rendered through the bdc-assist/ci `common` chart (1.5.0). Adds `image.repository` + `image.digest` (no `:latest`, no pull secret: the image is public) and `server: legacy \| v2`. | #5 is the starting point (decided Dec 7); `common` enforces the standard centrally. The Redis password goes to the MCP server only (per-process `secretEnv`). The `server` switch lets one chart run the legacy server or the v2 `dug_mcp.app` per release until the cutover. |
