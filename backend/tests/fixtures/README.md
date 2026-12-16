# Test fixtures

## `aft010_quick_matrix_baseline.json`

The trusted historical baseline for the AFT-011 regression tests in
`tests/test_embedding_service_integration.py`: the AFT-010 quick-matrix
results of runs r03 (MiniLM, 256 tokens), r04 (MiniLM, 512) and r07 (BGE
Small, 512).

| | |
| --- | --- |
| Source report | `data/processed/experiments/aft-010.report.json` (git-ignored) |
| Source SHA-256 | `333b90914c6bf9a78acc5fe70e0531a2d379228d9c3694dea46813593fa9cb73` |
| Report generated | 2026-12-13T16:25:16-0500, by the AFT-010 code (a37c77b, PR #18), before any AFT-011 code |
| Fixture extracted | 2026-12-16, with `extract_aft010_baseline.py` |
| Fixture SHA-256 | `9b09be8df184e67936b07a8f41bb14415a6f6a0721543330ef5b4de23f03bc99` |

**What it holds:** for each run, its configuration and model signature;
checkpoint, chunk-id and vector SHA-256s; truncation counts; retrieval metrics;
and per query: identity and evidence ranks, evidence groups found, top-5 chunk
ids and content classes, and answer-visibility token offsets.

**What it does not hold:** no publication text, no query text, no vectors, no
model data. Chunk and section ids are heading-derived identifiers of the same
kind already committed in `queries.v1.json`.

**Extraction procedure.** From the repository root, with the original report:

```bash
python3 -I backend/tests/fixtures/extract_aft010_baseline.py \
  data/processed/experiments/aft-010.report.json /tmp/baseline.json
cmp /tmp/baseline.json backend/tests/fixtures/aft010_quick_matrix_baseline.json
```

The output is identical byte for byte. Use this only to audit or re-create the
fixture **from the original report** (check its SHA-256 first). Never
regenerate the fixture from a report produced by current code: it would then
compare the implementation with itself.
