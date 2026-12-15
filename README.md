# arxiv-graphrag

Graph-augmented retrieval over **3,500 arXiv papers** on retrieval-augmented generation. Four retrievers compared with LLM-as-judge evaluation. The **dual_v2** prompt intervention closes a **+24.6 point faithfulness gap** without changing retrieval.

**Live demo:** https://huggingface.co/spaces/25Sad/arxiv-graphrag

## Contributions

1. **Hybrid dual-pattern retrieval** — BGE-base embeddings fused with Neo4j method-bridge traversal via adaptive RRF. +21.8% Recall@10 over vector baseline.
2. **The dual_v2 prompt intervention** — atomic claims + verify-before-cite discipline. +24.6 pts faithfulness (causal, pre-registered).
3. **Reproducible LLM-judge evaluation pipeline** — SHA-256 keyed cache, 349 verdicts across 4 retrievers × 14 gold questions.
4. **Live demo** — dark dashboard aesthetic with mint citation grounding visualization.

## Headline Results

| Retriever | Recall@10 | Faithfulness | Coverage | Avg Cites |
|-----------|----------:|-------------:|---------:|----------:|
| vector    | 0.601 | 0.644 | 0.304 | 4.21 |
| graph     | 0.258 | 0.654 | 0.240 | 3.84 |
| dual      | 0.732 | 0.619 | 0.438 | 5.57 |
| **dual_v2** | **0.732** | **0.865** | **0.393** | **3.43** |

## Documentation

- [Full project writeup](docs/arxiv-graphrag-project.md) — 12-day development log, evaluation methodology, statistical findings
- [Deployment debugging saga](docs/deployment-saga.md) — case study on the 8-hour production debugging session

## Quick Start (local)

```bash
# Set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, GROQ_API_KEY in .env
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack

Python 3.11 · Streamlit · Neo4j 5.x (AuraDB Free in production) · BGE-base-en-v1.5 · Groq gpt-oss-120b (`GROQ_MODEL` to override; Llama-3.3-70B was retired by Groq on 16 Aug 2026) · Docker (HF Spaces) · $0 infrastructure cost

## Author

**Sadman Rahman** — BSc CSE, BRAC University (June 2026)
