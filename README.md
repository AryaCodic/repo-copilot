# RepoPulse

Hybrid Codebase & Documentation Copilot — AST chunking, BM25 + Dense RRF, reranking, grounded citations & Redis cache.

## Quick Run (Week 1)
1. Install dependencies: `pip install -r requirements.txt`
2. Run AST chunker: `python app/ingest/github_ast_chunker.py`
3. Output chunks are written to `data/chunks.jsonl`
