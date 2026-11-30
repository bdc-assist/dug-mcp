# 0001: Adopting the bdc-assist image standard

Nov 30, 2026. Step 2 (pilot) of `bdc-assist/ci` `STANDARD.md`. Packaging and CI only; no application code changed.

| Choice | Why |
| --- | --- |
| Dependencies moved from `requirements.txt` + the Dockerfile's inline `pip install` into `pyproject.toml` with `uv.lock`. Existing exact pins (`mcp==1.27.1`, `redis==4.6.0`) kept. | Spec: install only from a lockfile. Pins kept so behavior does not change. |
| `version = "0.0.0"`. | release-please owns the version from step 6; first release is `v0.1.0`. |
| The container listens on `$PORT` through `sh -c 'exec …'` in `CMD` (and in the agent command). | Spec requires `PORT`; `redismcp_server.py` takes `--port` and uvicorn has no `PORT` variable. `exec` makes the server PID 1, so SIGTERM stops it cleanly (tested: exit 0). |
| Both processes keep their existing `/health` endpoint. | Spec: keep an existing health endpoint and declare it in the chart. |
| CI `test` step is an import check of both entrypoints. | No test suite on `main` yet. |
| Ruff findings in `agent_api.py` and `redismcp_server.py` are ignored per file, not fixed. | They predate CI; fixing them changes code. `dug_build/`/`dug_serve/` will replace both files. |
| `linux/amd64` only (was amd64 + arm64). | Decided Nov 30: nobody needs arm64. |
| `k8s/` manifests left as they are (still `:latest`). | The deploy repo replaces them in step 7; nothing deploys from new tags until then. `:latest` stays untouched per spec. |
