# ADR 0003: Embedding backend — hosted EmbeddingGemma-2 (llama-server)

Status: accepted (branch `feat/embeddinggemma`) · Date: 2026-10-10
Supersedes the model choice in ADR 0001 · Related: ADR 0002 (vector storage, still pending)

## Context

SigLIP2 (ADR 0001) shipped and the stack worked, but the model class failed the
actual job: text query → helmet-cam cycling frames. Documented in
`docs/findings/2026-08-26_findings_siglip2_limitations.md`:

- anisotropic space: image-image cosine ~0.79, all text-image scores 0.04–0.15,
  absolute values meaningless
- item-level queries ("red gloves") return noise at any model size (so400m identical)
- prompt templates had zero effect; scene-level queries only

Root cause: narrow visually-homogeneous corpus vs a general web-photo similarity
model. Needed: a retrieval-tuned model with an asymmetric text→image space.

EmbeddingGemma-2 (Google DeepMind, Apache-2.0, 740M / 440M text+vision) maps
text and images into one shared 768d space, trained with task prefixes
(`task: search result | query: …`), MIEB lite 64.64, on-device design. The owner
already hosts it externally: llama-server + `embeddinggemma-2-Q8_0.gguf` +
`--mmproj` projector, OpenAI-compatible `/v1/embeddings`. Probed live 2026-10-10:
text and image embedding both return 768d; cosine sanity shows healthy absolute
values (0.59–0.69 vs random thumbs) — not SigLIP2's compressed band.

## Decision

**The app talks HTTP to the hosted llama-server. No local ML stack.**

- Backend: `encoders/llama_server.py` — stdlib `urllib.request` against
  `{EMBEDDINGS_SERVER_URL}/v1/embeddings`; numpy-only dependency surface
- Text queries: `task: search result | query: {text}` prefix
- Images: base64 `data:image/jpeg` content-array payloads, batched
- Identity: `EMBEDDINGS_MODEL` (default `embeddinggemma-2-Q8_0`); store
  `model_id` column = `llama-cpp/{model}` — model switch rebuilds automatically
- Store path defaults to `.cache/embeddings_{model-slug}.npz` so the SigLIP2
  `.cache/embeddings.npz` artifacts survive the migration untouched
- Health: `server_ready()` pings `/v1/models`; UI warmup is a background ping,
  search page stops with an actionable warning when the server is down
- torch / transformers / pillow, the `embeddings` extra, `MODEL_CACHE_DIR`,
  `EMBEDDINGS_DEVICE`: deleted from this branch — zero ML packages in the tree

Server lifecycle (docker flags, mmproj file, restarts, GPU) is **out of repo
scope** — the contract is one reachable URL. "Offline" now means "your network,
your machine", not "the Python process computes vectors itself"; the original
no-telemetry constraint holds (server is self-hosted).

## Why GGUF via llama-server over native transformers/sentence-transformers

The server already runs (owner-side, GPU). Native path would add back the
440M torch stack this decision removes. If the hosted route ever disappoints,
native `google/embeddinggemma-2` via sentence-transformers is the documented
fallback — same model, same 768d space family, different process.

## Consequences

- Search quality depends on an external process; failure mode is a clean
  `EmbeddingBackendError`, never a crash at import/UI startup
- Indexing speed is server-bound (~0.5s/frame measured warm; GPU host)
- Q8_0 quantization vs Google's BF16 benchmark numbers: accepted tax, matches
  what is actually deployed
- ADR 0002 (sqlite vector store) unchanged and still pending — orthogonal
- Formal quality eval (`eval_labels.json` + `scripts/eval_search.py`) remains
  available through the same `build_encoders()` path; owner defers the labeling
