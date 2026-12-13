# AskGMP

## 1. General Information

| Field | Value |
| --- | --- |
| Project name | AskGMP |
| GitHub repo | [Alinme-Co/AskGMP](https://github.com/Alinme-Co/AskGMP) |
| Maintainer | Sepehr Radmard (sepehrr80@gmail.com) |
| Backup maintainer | Pending platform assignment |
| Criticality | Low for internal reference and evaluation |
| Tech stack | Python 3.12.13, FastAPI, Uvicorn, Streamlit, Qdrant 1.20.0, Docker Swarm |

### Short Description

AskGMP answers pharmaceutical GMP questions for quality teams. It cites the indexed regulations supporting each answer. It can also summarize or search uploaded documents.

## 2. Relations to Other Services

AskGMP is a self-contained stack with three services.

| Service | Direction | Protocol | Purpose |
| --- | --- | --- | --- |
| Browser | Calls Streamlit | HTTPS and WebSocket through Dokploy | Chat and file uploads |
| FastAPI | Called by Streamlit | Internal HTTP | Retrieval, chat and summaries |
| Qdrant | Called by FastAPI and the indexer | Internal HTTP | Dense and sparse regulatory retrieval |
| OpenRouter | Called by FastAPI and the indexer | HTTPS | Answers, summaries and default embeddings |
| OpenAI | Called by FastAPI and the indexer when configured | HTTPS | Optional direct embeddings |

## 3. Branching and Environments

| Environment | Branch | Auto-deploy |
| --- | --- | --- |
| Stage | `main` | No. Deploy the published image digest to the stage stack for verification. |
| Production | `main` | No. Manually promote the same digest after approval and backup. |

This project uses a main-only exception to the standard branching workflow. Merge approved PRs into `main`. GitHub Actions publishes the image to GHCR. Keep stage and production in separate Dokploy stacks with independent secrets and storage. Tag verified production releases `vMAJOR.MINOR.PATCH`.

## 4. Domains and Networking

| Item | Stage | Production |
| --- | --- | --- |
| Hostname | Platform assignment pending | Platform assignment pending |
| Route | `/` to `frontend:8501` | `/` to `frontend:8501` |
| Protocol | HTTPS and WebSocket at ingress, HTTP internally | HTTPS and WebSocket at ingress, HTTP internally |
| Access | Private network or authenticated ingress | Private network or authenticated ingress |
| Frontend health | `GET /_stcore/health` | `GET /_stcore/health` |
| Internal endpoints | `api:8000`, `qdrant:6333` | `api:8000`, `qdrant:6333` |

Apply the ingress access policy before routing traffic. The UI shares a billable provider key, and uploads may contain internal documents. Only attach the frontend to ingress. Keep host ports unpublished. Check the Dokploy preview for frontend connectivity to both Traefik and the private API.

## 5. Docker

| Item | Value |
| --- | --- |
| Dockerfile | [Dockerfile](./Dockerfile), build context repository root |
| Stack | [docker-compose.yml](./docker-compose.yml), Dokploy Docker Stack mode |
| Images | Python `3.12.13-slim-bookworm` and Qdrant `v1.20.0-unprivileged` |
| Runtime users | UID/GID `10001` for Python, Qdrant's unprivileged user for Qdrant |
| Health checks | Frontend `/_stcore/health`, API liveness `/api/config`, Qdrant `/readyz` |
| Persistent storage | `app-data` for uploads, extraction cache and index checkpoints. Separate Qdrant storage and snapshot volumes. Read-only host corpus mounted at `/corpus`. |

The stack pins all three services to `ASKGMP_STORAGE_NODE` because Docker volumes are node-scoped. Use the Swarm hostname shown by `docker node ls`. Give stage and production distinct stack names, storage and corpus directories. Preserve volume ownership when restoring backups. If the storage node is unavailable, restore the data to a healthy node before moving the stack.

## 6. Resources

| Service | Environment | CPU reservation | CPU limit | Memory reservation | Memory limit | Replicas |
| --- | --- | --- | --- | --- | --- | --- |
| Streamlit | Stage and production | 0.25 | 2 | 256 MiB | 2 GiB | 1 |
| FastAPI | Stage and production | 0.5 | 2 | 512 MiB | 2 GiB | 1 |
| Qdrant | Stage and production | 0.5 | 2 | 512 MiB | 2 GiB | 1 |

Local Docker smoke checks measured about 53, 37 and 16 MiB for Streamlit, FastAPI and Qdrant respectively with an empty index and under 1% CPU per service at idle. The initial allocations allow for OCR, index refreshes and the cached core. Measure peak usage during stage indexing and concurrent uploads before promotion. Streamlit sessions and upload indexes are process-local.

## 7. Third-Party Services

| Service | Stage | Production | Size and notes |
| --- | --- | --- | --- |
| Qdrant 1.20.0 | Dedicated service and key | Dedicated service and key | Start with 2 GiB of disk for vectors and 2 GiB for working snapshots. Measure after indexing. |
| OpenRouter API | Dedicated key with a spend cap | Dedicated key with a spend cap | Receives chat questions and relevant excerpts. Requests may include uploaded material. |
| OpenAI embeddings | Optional dedicated key | Optional dedicated key | Receives text for embeddings. Keep model and dimensions consistent with Qdrant. |
| GHCR | Main commit image | Verified stage digest | Give Dokploy package read access if the package is private. Retain the current and previous image digests. |

Back up the Qdrant collection, `app-data` and the corpus daily and before corpus or production changes. Copy backups off the storage node with restricted access. Use an initial 14-day retention period subject to the upload policy. Confirm the environment's data policy before accepting real uploads.

## 8. Observability

- [ ] Alloy metrics
- [x] Alloy logs requested
- [ ] Alloy traces

| Item | Value |
| --- | --- |
| Instrumentation | Container stdout/stderr. Docker health checks report process status. |
| Metrics endpoint | N/A |
| Log format | Native Python, Uvicorn, Streamlit and Qdrant logs |
| Access | Maintainer and platform operators need stage and production container logs. |

Check unhealthy containers, recurring provider errors and storage growth. Use `/api/health` internally to check collection connectivity, indexed points and the last request's CAG cache usage.

## 9. Configuration and Secrets

| Variable | Required | Secret | Purpose |
| --- | --- | --- | --- |
| `ASKGMP_IMAGE` | Yes | No | GHCR image reference. Use the digest from the workflow summary. |
| `ASKGMP_CORPUS_PATH` | Yes | No | Absolute source directory on the Swarm node. The API reads it from `/corpus`. |
| `ASKGMP_STORAGE_NODE` | Yes | No | Swarm hostname of the node that holds the corpus and persistent volumes. |
| `OPENROUTER_API_KEY` | Yes | Yes | Chat, summaries and default embeddings. |
| `QDRANT_API_KEY` | Yes | Yes | Internal Qdrant credential. The stack sets `QDRANT__SERVICE__API_KEY` from the same value. |
| `OPENAI_API_KEY` | No | Yes | Use OpenAI directly for embeddings. |
| `ASKGMP_CHAT_MODEL`, `CAG_ENABLED` | No | No | Chat model and cached-core switch. |
| `ASKGMP_KNOWLEDGE_BASE_DIR`, `ASKGMP_API_URL`, `QDRANT_URL` | Set by the stack | No | Corpus location and internal service URLs. |
| `STREAMLIT_SERVER_ADDRESS`, `STREAMLIT_SERVER_PORT`, `STREAMLIT_SERVER_HEADLESS`, `STREAMLIT_SERVER_MAX_UPLOAD_SIZE`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS` | Set by the stack | No | Listener, 100 MiB upload cap and telemetry. |
| `QDRANT__TELEMETRY_DISABLED` | Set by the stack | No | Disable Qdrant telemetry. |
| `COLLECTION_NAME` / `QDRANT_COLLECTION`, `QDRANT_TIMEOUT` | No | No | Collection alias and Qdrant timeout. |
| `EMBED_MODEL`, `EMBED_DIM`, `LLM_BASE_URL`, `ASKGMP_TEMPERATURE` | No | No | Embedding model and dimensions, chat endpoint and temperature. |
| `CAG_CORE_DOCUMENTS`, `CAG_CACHE_TTL`, `CAG_SESSION_ID` | No | No | Core document IDs, cache duration and routing key. |
| `REG_MAX_CHUNK_TOKENS`, `REG_MIN_CHUNK_TOKENS` | No | No | Chunk sizing. |
| `KB_EXTRACT_WORKERS`, `KB_EMBED_BATCH_SIZE`, `KB_UPLOAD_BATCH_SIZE`, `KB_THIN_DOCUMENT_TOKENS` | No | No | Indexing concurrency, batch sizes and the thin-document threshold. |
| `ASKGMP_CANDIDATE_LIMIT`, `ASKGMP_PREFETCH_LIMIT`, `ASKGMP_MAX_CONTEXT_CHUNKS`, `ASKGMP_MAX_CHUNKS_PER_DOCUMENT`, `ASKGMP_MAX_CHUNK_CHARS`, `ASKGMP_MIN_SCORE`, `ASKGMP_MIN_RESULTS_FOR_ANSWER`, `ASKGMP_EFFECTIVE_ONLY`, `ASKGMP_EFFECTIVE_STATUS` | No | No | Retrieval candidate, context and regulatory-state settings. |
| `ASKGMP_MAX_DOCUMENT_CHUNKS`, `ASKGMP_MAX_SUMMARY_CHUNKS`, `ASKGMP_UPLOAD_OCR`, `ASKGMP_MAX_UPLOAD_BYTES` | No | No | Upload retrieval, summary, OCR and application size limits. |
| `ASKGMP_API_HOST`, `ASKGMP_API_PORT` | No | No | Fallback host and port for the local frontend API URL. |

[.env.example](./.env.example) lists the settings. Save real keys in Dokploy and scope registry credentials to image pulls. Pass advanced application overrides explicitly to the relevant service in the stack configuration. See [app/config.py](./app/config.py) for defaults.

## 10. Operations

1. **Prepare stage.** Assign the storage node, DNS and authenticated ingress. Place the regulatory source files in the host directory following the registry's `local_path` values. [The README](./README.md) lists the corpus downloaders. Give UID `10001` read access. The image includes the registry CSV.
2. **Deploy.** Select `main` and root `docker-compose.yml` in [Dokploy Docker Stack mode](https://docs.dokploy.com/docs/core/docker-compose/domains#docker-stack-configuration). Set the image digest and environment variables before deploying. Route HTTPS `/` to the frontend service on port `8501`.
3. **Build the index.** From the API container terminal on the storage node, run the commands below. Inspect missing files before indexing and review the summary for skipped documents or failures. Indexing uses the environment's embedding key and can incur charges.

   ```sh
   python -m scripts.index_knowledge_base --list
   python -m scripts.index_knowledge_base --workers 2
   ```

   Fresh volumes have empty checkpoints, so the indexer selects an initial run. Use the same command for later delta runs and run one indexer at a time. If restoring a checkpoint to a fresh Qdrant without its matching snapshot, use `--mode init` on the empty collection. Restart the API after indexing to reload the cached core.

4. **Verify.** Check all three container health statuses. From the API container, read `GET http://127.0.0.1:8000/api/health` and require `status: ok`, connected Qdrant and a positive point count. When CAG is enabled, verify that each configured core document was loaded:

   ```sh
   python -c 'from app.cag.core import CoreLibrary; core = CoreLibrary(); missing = set(core.document_ids) - {chunk.document_id for chunk in core.chunks()}; assert not missing, sorted(missing)'
   ```

   Open the protected stage URL, confirm the Streamlit session connects, and ask a core question and a long-tail question covered by the installed corpus. Check the source links and try a synthetic upload and summary. Check resource use and logs before promotion.
5. **Promote or roll back.** Before changing an existing production stack, securely export its Dokploy configuration, save the active image digest, and back up the Qdrant collection and matching application data. Deploy the reviewed `main` image and repeat the stage checks. For an application rollback, restore the previous image digest and matching stack configuration. If data changed, restore the matching Qdrant snapshot and checkpoint together before reopening traffic.

Database migrations and scheduled jobs are N/A. Index refreshes are operator-run. If a green frontend cannot answer, check API health, corpus coverage and provider credentials. If uploads fail on one service, check the shared volume and UID `10001` write access. Container restarts clear in-memory sessions and indexes.

## 11. Checklist

- [x] Dockerfile, image health checks and Swarm stack defined.
- [x] Resources declared for both environments.
- [x] Third-party dependencies and observability needs declared.
- [x] Example environment file provided.
- [ ] Confirm stage and production domains, access policy and backup maintainer.
- [ ] Verify branch protection on `main` with required PR approval and CI check.
- [ ] Platform review recorded.
- [ ] Stage smoke test and production backup completed.
