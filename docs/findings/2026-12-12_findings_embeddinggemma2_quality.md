# EmbeddingGemma 2 on cycling footage: quality not accepted

Date: 2026-12-12
Branch: `feat/embeddinggemma`
Backend: hosted llama-server, `embeddinggemma-2-Q8_0` + `mmproj-Q8_0`
Hardware: NVIDIA GT 1030 2 GB (CUDA), AMD Vega 11 for display

## Verdict

Owner eyeball verdict: **results are meh / bad**. The concrete complaint:
a `forest` query returns grass or ambiguous grass-and-forest clips, not
clearly forest.

This is a **quality rejection**, not a plumbing failure. The backend is
reachable, returns 768d vectors, and the search page renders results. The
output is not good enough to call semantic search done.

This supersedes nothing from the SigLIP2 findings. SigLIP2 was rejected for
anisotropy. EmbeddingGemma 2 was the replacement. It now has its own quality
problem on this corpus.

## Setup under test

- EmbeddingGemma 2 Q8_0 GGUF, 768d output, mean pooling, task prefix
  `task: search result | query: {text}`.
- Frames sampled across videos, stored as `_search/{stem}.fNNNN.jpg`, embedded
  into the npz store.
- Search groups frame hits to the best moment per video and offers playback
  from that timestamp.
- Current server settings: `ctx-size 4096`, `batch-size 2048`,
  `ubatch-size 2048`, `image-min/max-tokens 280`, `parallel 1`.
- GT 1030 2 GB is the bottleneck for indexing speed and limits batch size.
  It should not change ranking quality.

## What was actually measured

**Nothing quantitative.** No completed EG-2 eval run exists:

- `eval_labels.json` still has empty `relevant` lists for all queries.
- `.cache/eval/` contains only SigLIP2 CSVs from 2026-08-26.
- No clean full-store re-embed was recorded after the final server config.
- Local repo store `.cache/embeddings_default.npz` held **192 frames / 16
  videos** at last inspection. Docker uses a separate `mess-data` volume, so
  the store searched in the UI may differ from the file in the repo.

So the verdict is an owner eyeball test, not a benchmark. It is still enough
to block calling the feature good.

## Observed symptoms

1. `forest` returns grass, or clips that are grass with scattered trees.
2. General results read as "meh": plausible greenery, weak separation.
3. Results cards may show the wrong image. `005_search.py` renders
   `sorted(frames_root.glob(f"{video}.f*.jpg"))[0]`, which is frame 0 of the
   video, not the matched frame. A clip that starts on grass but contains a
   forest moment will look wrong even when ranking is right.
4. The UI caption calls a number "corpus median", but it is the median of the
   top `max(k * 6, 36)` hits only. The displayed margin is not a corpus-wide
   separation measure.
5. A name filter is applied after top-k retrieval, not before. Narrow filters
   can produce weak results even when matching frames exist lower in the store.

## Ranked causes

1. **UI preview bug (confirmed).** Users judge the result by a thumbnail that
   is not the matched moment. This is the first thing to fix before any
   quality conclusion.
2. **Index state unverified.** Partial store, stale vectors from the old
   server config, or a name-filtered scope can all produce bad results.
   Re-embed from a clean store with the final model and settings.
3. **Scene granularity.** Forest and grass are both green vegetation. At 280
   vision tokens and wide-angle helmet-cam framing, a frame dominated by
   ground cover will land near grass even if trees are present. This is a
   plausible model-class limit, not a bug.
4. **Vision token budget.** 280 is the model default. Higher budgets (560,
   1120) improve fine-grained visual understanding, at more compute. The
   GT 1030 makes this expensive but it is testable on a small frame set.
5. **Per-video grouping.** Results are grouped to the best moment per video.
   A video can be mostly meadow and still surface because one frame scores
   well. The video-level card then represents the wrong scene.
6. **No labels.** "Forest" has no agreed definition in the eval set. Without
   labels there is no way to separate a bad query from a bad model.

## What is verified working

- llama-server health and `/v1/models` listing.
- Text and image embeddings return 768d finite vectors.
- Mean pooling and query prefix are configured correctly.
- Image payload path works through the OpenAI-compatible content array.
- Store identity (`model_id`) and per-model store slug exist.
- UI search, grouping, playback seeking, and progress rendering work.
- None of the above proves ranking quality on this footage.

## Gate before any further tuning

Run this and only this:

1. Fix the result preview to show the matched frame (use the hit timestamp,
   not frame 0).
2. Clean re-embed into a fresh store with the final server config. Record
   frame count, video count, model id, and wall time.
3. Pick 10 frames that are clearly forest and 10 that are clearly grass.
4. Query `forest` and `grass meadow`. Precision@10 on each set.
5. Repeat at `image-max-tokens 560` on the same frames.

Pass: forest query puts mostly forest in top-10, grass query puts mostly grass
in top-10, and the two sets separate. Fail: both queries return the same
mixed greenery. If it fails at 280 and 560, more GPU, batching, or context
will not fix it.

## If the gate fails

Options, in increasing cost:

- Accept coarse scene search only. Do not promise fine vegetation classes.
- Image-to-image search: query with a known forest frame. Not implemented.
  This bypasses the text ambiguity and is the cheapest real improvement.
- Caption frames with a VLM (Gemma 4 E2B/E4B class), then embed captions with
  EG-2. Needs more than 2 GB VRAM and adds hallucination risk.
- Fine-tune or distill on labeled cycling frames. No labels today, no data
  pipeline, not a quick fix.

Do not reopen the autotag track. It was declined on 2026-08-26 and this
result does not change that decision.

## Decision

- Keep the EmbeddingGemma 2 backend work. It is a clean replacement for the
  local torch stack and removes a large dependency surface.
- Do **not** ship semantic search as a quality feature, merge it to main, or
  present it as solved until the gate above passes.
- Do **not** spend more time on GPU batch/context tuning before the label
  test. Those knobs change speed, not whether forest and grass separate.
- If the gate fails, record it as a model/corpus limit and stop. The honest
  outcome may be that global embeddings are only good for coarse scene
  filtering on this library.

## Artifacts

- Search page: `src/library_of_mess/ui/pages/005_search.py`
- Moment grouping: `src/library_of_mess/moment_search.py`
- Eval: `scripts/eval_search.py`, `src/library_of_mess/search_eval.py`
- Labels: `eval_labels.json` (empty `relevant`, so metrics are not meaningful)
- Prior limitations: `docs/findings/2026-08-26_findings_siglip2_limitations.md`
- Backend decision: `docs/adr/0003-embeddinggemma-backend.md`
