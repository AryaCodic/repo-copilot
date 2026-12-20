# RepoPulse

Hybrid Codebase & Documentation Copilot — AST chunking, BM25 + Dense RRF, reranking, grounded citations & Redis cache[span_9](start_span)[span_9](end_span)[span_10](start_span)[span_10](end_span)[span_11](start_span)[span_11](end_span).

## Quick Run (Week 1)
1. Install dependencies: `pip install -r requirements.txt`[span_12](start_span)[span_12](end_span)
2. Run AST chunker: `python app/ingest/github_ast_chunker.py`[span_13](start_span)[span_13](end_span)
3. Output chunks are written to `data/chunks.jsonl`[span_14](start_span)[span_14](end_span)
