# arxiv-graphrag: A Graph-Augmented Retrieval System for RAG Literature

**Author:** Sadman Rahman
**Institution:** BRAC University (BSc CSE, June 2026)
**Source:** [github.com/Sadman-Rahman25/arxiv_graphrag](https://github.com/Sadman-Rahman25/arxiv_graphrag)
**Live Demo:** [huggingface.co/spaces/25Sad/arxiv-graphrag](https://huggingface.co/spaces/25Sad/arxiv-graphrag)
**Duration:** 12 days (June 18–29, 2026)

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement and Motivation](#2-problem-statement-and-motivation)
3. [System Architecture](#3-system-architecture)
4. [Data Pipeline](#4-data-pipeline)
5. [Retrieval Strategies](#5-retrieval-strategies)
6. [Evaluation Framework](#6-evaluation-framework)
7. [Day-by-Day Development Log](#7-day-by-day-development-log)
8. [Key Findings and Locked Results](#8-key-findings-and-locked-results)
9. [The dual_v2 Intervention](#9-the-dual_v2-intervention)
10. [User Interface Design](#10-user-interface-design)
11. [Deployment to HuggingFace Spaces](#11-deployment-to-huggingface-spaces)
12. [Problems Faced and Lessons Learned](#12-problems-faced-and-lessons-learned)
13. [Technical Stack and Dependencies](#13-technical-stack-and-dependencies)
14. [Cost Analysis](#14-cost-analysis)
15. [Future Work](#15-future-work)
16. [Appendix: Reproducibility Notes](#16-appendix-reproducibility-notes)

---

## 1. Executive Summary

**arxiv-graphrag** is a graph-augmented retrieval-augmented generation (RAG) system built over 3,500 arXiv papers on the topic of retrieval-augmented generation itself. The project compares four retrieval strategies through a rigorous LLM-as-judge evaluation framework, identifies a causal intervention that closes the faithfulness-coverage tradeoff, and ships as a publicly deployed Streamlit demo backed by Neo4j AuraDB.

### Core Contributions

1. **Hybrid dual-pattern retrieval** combining BGE-base dense embeddings with Neo4j method/dataset bridge traversal, fused via adaptive Reciprocal Rank Fusion (RRF). Achieves +21.8% Recall@10 over vector baseline.
2. **The dual_v2 prompt intervention** enforcing atomic claims with verify-before-cite discipline. Delivers +24.6 points faithfulness over the base dual prompt without degrading retrieval — a causal finding validated through pre-registered predictions.
3. **A reproducible LLM-judge evaluation pipeline** with deterministic caching (SHA-256 keyed), generating 349 verdicts across 56 answers spanning 4 retrievers and 14 gold-annotated questions.
4. **A polished, accessible demo UI** with dark-themed dashboard aesthetic, mint accent color, and inline citation grounding visualization that traces claim → paper → citation subgraph.

### Headline Metrics

| Metric | Value |
|--------|-------|
| Indexed papers | 3,500 |
| Total relationships in graph | 34,343 |
| — of which citation edges (CITES) | 4,195 |
| — of which authorship edges (AUTHORED_BY) | 21,082 |
| — of which method mentions (MENTIONS_METHOD) | 5,255 |
| — of which venue links (PUBLISHED_AT) | 3,417 |
| Methods extracted | 157 |
| Datasets extracted | 47 |
| Gold-annotated questions | 14 |
| Generated answers (4 retrievers × 14 Qs) | 56 |
| Judge verdicts in cache | 349 |
| **Faithfulness gain (dual_v2 vs dual)** | **+24.6 pts** |
| **Recall@10 gain (dual vs vector)** | **+21.8%** |
| Confidence-Coverage correlation | ρ=+0.480 (p<0.001) |

### Note on Citation Density

The corpus has 4,195 CITES relationships across 3,500 papers, meaning intra-corpus citation is moderate. Most papers cite work outside the sample (foundational RAG papers, older ML work, textbooks). This is common for newer, focused subfields. It affects the citation subgraph visualization — many queries will return retrieved papers that don't cite each other. This is real data, not a bug.

### Why This Project Matters

The retrieval-augmented generation literature is fragmented across thousands of papers with conflicting claims about which retrieval techniques work for which task types. A graph-aware system that can answer questions ABOUT this literature — and ground every claim in the source papers — is itself a meta-research contribution. The dual_v2 finding has direct practical implications: a prompt-level intervention closes a faithfulness gap that retrieval improvements alone cannot.

---

## 2. Problem Statement and Motivation

### The Research Question

> Given a question about retrieval-augmented generation, can a system that combines dense vector retrieval with citation/method graph traversal produce answers that are simultaneously more grounded (faithful) and more complete (covering all relevant facts) than vector-only retrieval?

This question matters because:

1. **Pure vector retrieval misses structural signals.** Papers that cite the same method or evaluate on the same dataset are conceptually related even if their embeddings don't reflect that relationship.
2. **Pure graph retrieval misses semantic signals.** Two papers may discuss the same concept with different terminology, which embeddings handle gracefully but explicit graph edges do not.
3. **Hybrid systems are claimed to be better but rarely measured causally.** Most "graph + vector" claims in the literature compare to weak baselines or use proxy metrics.

### Scoping Decisions

The project deliberately constrained scope to make rigorous evaluation possible:

- **Domain: RAG literature only.** This produces a homogeneous corpus where retrieval differences are measurable and the author has domain expertise to write ground-truth answers.
- **Corpus size: 3,500 papers.** Large enough to be non-trivial but small enough that the graph is fully traversable in seconds.
- **Question count: 14 gold-annotated.** Enough for statistical claims at the answer level but small enough that the author can hand-write expected facts for every question.
- **Retrievers: 4 specific variants.** Vector, graph, dual (fusion), and dual_v2 (fusion + prompt fix). Each isolates one design decision.

---

## 3. System Architecture

### High-Level Components

```
┌─────────────────────────────────────────────────────────────┐
│                    User Query (free-form)                    │
└──────────────────────────┬──────────────────────────────────┘
                           │
                ┌──────────▼──────────┐
                │   Mode Selection    │
                │  Browse Gold / Ask  │
                └──────────┬──────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
   ┌─────────┐       ┌──────────┐      ┌──────────┐
   │ vector  │       │  graph   │      │   dual   │
   │  (BGE)  │       │ (Neo4j)  │      │  (RRF)   │
   └────┬────┘       └────┬─────┘      └────┬─────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                ┌─────────▼─────────┐
                │ Top-K Papers      │
                │ + Metadata        │
                └─────────┬─────────┘
                          │
                ┌─────────▼─────────┐
                │ Context Formatter │
                │ ([P1], [P2], ...) │
                └─────────┬─────────┘
                          │
                ┌─────────▼─────────┐
                │  Groq Llama-3.3   │
                │  70B Generation   │
                └─────────┬─────────┘
                          │
                ┌─────────▼─────────┐
                │ Cited Answer +    │
                │ Confidence Level  │
                └─────────┬─────────┘
                          │
                ┌─────────▼─────────┐
                │  LLM Judge Eval   │
                │  (Faith + Cov)    │
                └───────────────────┘
```

### Storage Layer

**Neo4j as Unified Graph + Vector Store.** Unlike most RAG systems that maintain separate Chroma/Qdrant for vectors and a relational DB for metadata, arxiv-graphrag stores everything in Neo4j:

- **Paper nodes** carry: paperId, title, year, abstract, citationCount, embedding (768-dim Float[])
- **Method/Dataset/Author/Venue nodes** carry name, aliases, llm_in_scope, llm_scope_reason
- **Edges:** CITES (4,195), AUTHORED_BY (21,082), MENTIONS_METHOD (5,255), PUBLISHED_AT (3,417), MENTIONS_DATASET (321), USES_METHOD (41), INTRODUCES_METHOD (19), EVALUATED_ON (11), INTRODUCES_DATASET (2)

Total: 34,343 relationships.

The vector index `paper_embedding_idx` is a native Neo4j vector-3.0 index using cosine similarity, queryable via `db.index.vector.queryNodes(...)`. This eliminates an entire infrastructure layer (no separate vector DB to maintain) at the cost of slightly slower KNN search compared to specialized vector engines.

### Compute Layer

- **Embeddings:** `BAAI/bge-base-en-v1.5` (440MB) loaded once at app startup, cached as module-level singleton in `retrieve_vector.py`
- **LLM:** Groq Llama-3.3-70B for both generation and judging (LLM-as-judge). Same model used for both to avoid systematic bias in judge favoring its own style.
- **Backend Python:** 3.11.9 in a `.venv` virtual environment on Windows with PowerShell. Python 3.13 was rejected after compatibility testing with `sentence-transformers`.

### Deployment Topology

```
┌─────────────────────────────────────────────────────────────┐
│  HuggingFace Spaces (CPU Basic, 2 vCPU, 16GB RAM, free)     │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Docker Container (python:3.11-slim)                  │   │
│  │  - Streamlit on port 7860                             │   │
│  │  - BGE-base loaded in-memory                          │   │
│  │  - Groq API client                                    │   │
│  │  - Neo4j Python driver                                │   │
│  └──────────────────────────────────────────────────────┘   │
│                            │                                 │
│                            │ neo4j+ssc://                    │
│                            ▼                                 │
└─────────────────────────────────────────────────────────────┘
                            │
                ┌───────────▼──────────────┐
                │  Neo4j AuraDB Free       │
                │  - 21,542 nodes          │
                │  - 34,343 relationships  │
                │  - paper_embedding_idx   │
                │    (ONLINE, 100%)        │
                └──────────────────────────┘
                            │
                            │ HTTPS
                            ▼
                ┌──────────────────────────┐
                │  Groq API                │
                │  - llama-3.3-70b-vers.   │
                │  - 100K TPD free tier    │
                └──────────────────────────┘
```

---

## 4. Data Pipeline

### Source: Semantic Scholar API

Papers were fetched via Semantic Scholar's bulk API using RAG-related queries. Selection pipeline:

1. **Topic seeding** with hand-picked seed papers (Lewis et al. RAG, REALM, DPR, etc.)
2. **Citation expansion** — depth-2 references and citations
3. **Topical filtering** via embedding similarity against an "RAG concept" prototype vector
4. **Year filter:** 2020-onwards
5. **Citation count filter:** ≥3 citations
6. **Deduplication** via paperId

Final corpus: **3,500 papers** spanning 2020–2026 across NLP venues (ACL, EMNLP, NAACL), ML venues (NeurIPS, ICML, ICLR), and arXiv preprints.

### Embedding Generation

Each paper's `{title} {abstract}` text was embedded with BGE-base-en-v1.5:

- **No query prefix for documents.** BGE is asymmetric — documents raw, queries with prefix.
- **Normalize to unit length.** For cosine similarity as dot product in Neo4j.
- **Batch size 32.**
- **Persistence as JSONL** at `data/embeddings/paper_embeddings.jsonl` (60MB).

### Method/Dataset Extraction

Two-pass approach:

1. **Gazetteer-based first pass.** Hand-curated YAML of known methods/datasets with canonical names and aliases. Pattern-match each abstract.
2. **LLM extraction second pass.** For each paper, prompt Llama-3.3-70B to extract method/dataset names, marking IN_SCOPE (used by paper) vs MENTIONED.
3. **Reconciliation.** Keep gazetteer hits (high precision) plus LLM hits validated against gazetteer aliases.

Result: **157 methods, 47 datasets**.

### Neo4j Ingestion

Ten idempotent scripts, each with a single concern:

| Script | Purpose | Records |
|--------|---------|---------|
| `ingest_papers.py` | Paper nodes with metadata + embeddings | 3,500 |
| `ingest_citations.py` | CITES edges | 4,195 |
| `ingest_authors_venues.py` | Authors + AUTHORED_BY, Venues + PUBLISHED_AT | 21,082 + 3,417 |
| `ingest_gazetteer.py` | Method/Dataset nodes | 157 + 47 |
| `ingest_gazetteer_edges.py` | USES_METHOD, EVALUATED_ON | 52 |
| `ingest_llm_extraction_edges.py` | MENTIONS_METHOD, MENTIONS_DATASET | 5,576 |
| `create_vector_index.py` | Build `paper_embedding_idx` | 1 index |

---

## 5. Retrieval Strategies

### 5.1 Vector Retriever (`retrieve_vector.py`)

**Algorithm:** Embed query with BGE-base query prefix, cosine similarity against `paper_embedding_idx`, return top-10.

**Inductive bias:** Semantic similarity via abstract embeddings.

**Baseline:** Recall@10 = 0.601.

### 5.2 Graph Retriever (`retrieve_graph.py`)

**Algorithm:** Extract methods/datasets from query via gazetteer. Expand to papers via USES_METHOD or EVALUATED_ON. Score by bridge weight (methods 2x datasets).

**Inductive bias:** Structural relevance via explicit method mentions.

**Baseline:** Recall@10 = 0.258. Failure mode: empty result when query has no gazetteer entities.

### 5.3 Dual Retriever (`retrieve_dual.py`)

**Algorithm:** Run vector + graph in parallel. Fuse via adaptive Reciprocal Rank Fusion:

```
RRF_score(p) = w_vector / (k + rank_vector(p)) + w_graph / (k + rank_graph(p))
```

With `k=60` and adaptive weights based on graph density.

**Baseline:** Recall@10 = 0.732, +21.8% over vector.

### 5.4 Dual_v2 Retriever (`run_modified_prompt.py`)

Same retrieval as dual. Only the generation prompt differs.

**The prompt change:**
1. Atomic claims: one cite per sentence
2. Verify before cite
3. Specific naming: explicit method names, not generic phrases

**Result:** Faithfulness = 0.865 (vs 0.619 for dual). **+24.6 points.** Coverage drops slightly (0.393 vs 0.438). Retrieval unchanged.

---

## 6. Evaluation Framework

### 6.1 Gold Question Design

14 questions across four regimes:

| Regime | N | Description |
|--------|---|-------------|
| single-method-noisy | 4 | One method + distractors |
| single-method-precise | 3 | Clean single-method query |
| multi-method-precise | 4 | Compares 2+ methods |
| conceptual-no-method | 3 | Concept, no method named |

Each question has 4-8 hand-written expected facts (74 total).

### 6.2 LLM-as-Judge

**Faithfulness:** per citation, judge whether paper supports the claim → supported/partial/unsupported. Answer score = (supported + 0.5*partial) / total_claims.

**Coverage:** per expected fact, judge whether answer states or implies it → yes/no. Answer score = yes_count / total_facts.

### 6.3 Judge Caching

Every judge call cached by SHA-256 hash of `(judge_type, model, paperId/fact, sentence/answer)`. Enables three-day evaluation budget across Groq's 100K TPD free tier without re-running.

Cache: `eval/judge_cache.jsonl`, 349 verdicts.

### 6.4 Statistical Findings

**Dead findings (small-sample artifacts):**
- Faith-Coverage tradeoff: ρ=−0.866 (n=7) → ρ=−0.156 (n=55). Dead.
- R@10 predicts Faith: ρ=+0.423 (n=29) → ρ=+0.193 (n=55). Dead.

**Live findings (full sample):**
- R@10 vs Coverage: ρ=+0.332, p=0.013.
- Confidence vs Coverage: ρ=+0.480, p<0.001.
- dual_v2 vs dual Faithfulness: +24.6 pts across all 14 pairs.

---

## 7. Day-by-Day Development Log

**Days 1-4 (Jun 18-21):** Corpus, embeddings, initial Neo4j ingest, vector index.
**Day 5 (Jun 22):** Graph retriever + dual RRF fusion.
**Days 6-7 (Jun 22-23):** 14 gold questions + 74 expected facts hand-written.
**Days 8-9 (Jun 24-27):** LLM-judge eval across 3 budget days; statistical analysis; documentation of dead findings.
**Day 10 (Jun 27-28):** dual_v2 prompt experiment with pre-registered predictions. All 4 held.
**Day 11 (Jun 28):** Streamlit demo build. 3 UI iterations before approved design.
**Day 12 (Jun 28-29, and Jul 20):** HuggingFace Spaces deployment. ~8 hours of debugging (see `deployment-saga.md` for the story). Live demo shipped.

---

## 8. Key Findings and Locked Results

| Retriever | Recall@10 | Faithfulness | Coverage | Avg Cites/Answer |
|-----------|-----------|--------------|----------|------------------|
| vector | 0.601 | 0.644 | 0.304 | 4.21 |
| graph | 0.258 | 0.654 | 0.240 | 3.84 |
| dual | 0.732 | 0.619 | 0.438 | 5.57 |
| **dual_v2** | **0.732** | **0.865** | **0.393** | **3.43** |

### Three Findings Worth Reporting

**1. Dual-pattern retrieval improves recall through complementarity.** dual R@10 (0.732) exceeds vector (0.601) by +21.8%.

**2. Retrieval propagates to coverage, NOT faithfulness.** R@10 ↔ Coverage: ρ=+0.332 (significant). R@10 ↔ Faithfulness: ρ=+0.193 (not significant).

**3. Generator confidence is well-calibrated to coverage.** Confidence ↔ Coverage: ρ=+0.480, p<0.001. The strongest correlation in the dataset.

### The Causal Finding

**The dual_v2 prompt is the only intervention with a clean causal story.**

- Same retrieval as dual
- Same model
- Same questions
- Only the prompt differs

→ The +24.6 pts faithfulness gap is *caused* by the prompt change. No confounders.

---

## 9. The dual_v2 Intervention

### The Prompt

```
You are answering a research question using ONLY the provided papers.

CITATION DISCIPLINE:
1. ATOMIC CLAIMS: One cite per sentence.
2. VERIFY BEFORE CITE: Only cite paper [PN] if the paper's abstract explicitly states the claim.
3. SPECIFIC NAMING: Name techniques explicitly.
4. STRUCTURE: Plain prose. Confidence: low/medium/high.

Return JSON: {answer, citations, confidence}
```

### Pre-registered Predictions (all HELD)

| # | Prediction | Outcome |
|---|-----------|---------|
| 1 | Citations reduced by ≥30% | 5.57 → 3.43 = -38% ✓ |
| 2 | Faith ≥0.640 | 0.865 ✓ (massively exceeded) |
| 3 | Cov within [0.388, 0.488] | 0.393 ✓ (lower edge) |
| 4 | R@10 unchanged from dual | 0.732 identical ✓ |

### Per-Question Pattern

- 10/14 net improvement (faith gain > cov loss)
- 2 clean trades (q05, q11)
- 1 net regression (q13)
- 1 still-broken (q14) — retrieval-facts misalignment

### Why It Works

Citation density hides faithfulness failures. When prompts encourage citing freely, LLMs optimize for the *appearance* of grounding without *verifying*. The verify-before-cite rule forces actual verification, reducing citation count but raising per-citation accuracy.

---

## 10. User Interface Design

Three design iterations before the approved dashboard aesthetic:

1. Warm paper editorial — rejected as too soft
2. Navy dashboard (Financial RAG clone) — rejected as duplicative
3. **Dark dashboard with mint accent — APPROVED**

### The Signature Element

**The mint citation thread.** Same mint hex (#b8e6d4) appears in:
- Citation pills in the answer text
- Mint left-border on cited papers
- Mint nodes in the citation subgraph

Reader traces mint → mint → mint, visually connecting claim → paper → graph node. This is the project's headline visualization of citation grounding.

### Palette (Locked)

```css
--bg:        #0d0e10;   /* near-black */
--card:      #181a1d;   /* card surface */
--mint:      #b8e6d4;   /* accent */
--mint-d:    #8ec8b3;   /* darker mint */
--text:      #ffffff;
--text-dim:  #8a9099;
--text-mute: #5c6168;
```

---

## 11. Deployment to HuggingFace Spaces

This stage took ~8 hours across two sessions. Rather than sanitize it here, the full debugging story is in the companion document `deployment-saga.md`.

### Summary of what shipped

- Live demo at `huggingface.co/spaces/25Sad/arxiv-graphrag`
- Streamlit app in Docker container, CPU basic free tier
- Neo4j AuraDB Free backend (21,542 nodes, 34,343 relationships)
- Groq API for LLM generation
- 4 retrievers all working
- Custom queries supported

### Critical config specifics

- Neo4j URI scheme: `neo4j+ssc://` (not `neo4j+s://` — the latter has routing discovery issues on AuraDB Free)
- AuraDB username: instance ID (e.g., `9b401b4c`), not `neo4j`
- httpx pinned to `0.27.2` for groq 0.11.0 compatibility
- `sentence-transformers==3.0.1` on Python 3.11
- ENV `STREAMLIT_WATCHER_TYPE=none` to suppress torch.classes warning

### Key lesson

A wrong-arity function call caused 4 hours of debugging. `generate_cited_answer(question, results, context, lookup)` was called with 4 positional args on a function whose signature was `(question, context, model=, temperature=)`. Every symptom cascaded from this single line. **Fix: check signatures against call sites. Consider mypy for portfolio projects.**

---

## 12. Problems Faced and Lessons Learned

### Statistical
- Small-sample correlations are dangerously unreliable. Don't publish ρ from n<30 without full-N verification.
- Judge caching enables budget-constrained evaluation across days without re-running.

### Code
- Verify function signatures before writing call sites. Static analysis (mypy) is cheap insurance.
- Idempotent ingestion scripts let you iterate on extraction logic without rebuilding from scratch.
- Defensive type coercion at boundaries can mask real bugs — but also unblocks progress when the root cause isn't findable.

### Tooling
- AuraDB `neo4j+s://` masks auth errors as routing errors. Use `+ssc://` for debugging.
- AuraDB now uses instance-ID as username, not `neo4j`. This breaks pre-2024 tutorials.
- Streamlit's UI-level error display truncates tracebacks. Add explicit `traceback.print_exc(file=sys.stderr)` in except blocks for meaningful logs.
- HF Spaces free tier auto-generates Dockerfiles that may not match your project structure. Verify entrypoint paths.

### Data
- Never trust old statistics without re-verification. The 66,089 CITES claim in early project notes was wrong — actual is 4,195. Portfolio credibility depends on accurate numbers.

### Design
- Show cheap mockups (HTML) before committing to 600+ lines of framework CSS. Three design iterations happened in the browser, not in Streamlit.
- For multi-project portfolios, projects should look like a coordinated designer's work — same designer, distinct projects. Not clones of each other.

---

## 13. Technical Stack and Dependencies

### Production requirements.txt

```
python-dotenv==1.0.1
requests==2.32.3
httpx==0.27.2          # Pinned for groq compat
groq==0.11.0
sentence-transformers==3.0.1
neo4j==5.23.1
streamlit==1.38.0
pyvis==0.3.2
pandas==2.2.2
```

### External Services (all free tier)

- Neo4j AuraDB Free (200K nodes / 400K rels limit; we use 21.5K / 34.3K)
- Groq API Free (100K tokens/day)
- HuggingFace Spaces Free CPU Basic (2 vCPU, 16GB RAM)
- Semantic Scholar API (free, rate-limited)
- GitHub (free public repos)

**Total infrastructure cost: $0.**

---

## 14. Cost Analysis

### Groq token spend across project lifecycle

| Phase | Tokens |
|-------|--------|
| LLM extraction (3500 papers) | ~250K |
| Answer generation (56 answers) | ~140K |
| Judge runs (349 verdicts, cached) | ~80K |
| dual_v2 experiment | ~30K |
| Debugging/ad-hoc | ~50K |
| **Total** | **~550K** |

At commercial rates: ~$0.40 USD.

### Time cost

- Days 1-11: ~78 hours development
- Day 12 (deployment across two sessions): ~10 hours
- **Total: ~88 hours over 13 days**

---

## 15. Future Work

### Methodological Extensions
- Scale gold questions to 50+ for per-regime statistical claims
- Add "trick question" regime (unanswerable from corpus) to test abstention
- Cross-model replication (Claude, GPT-4o, smaller models)

### Retrieval Improvements
- Cross-encoder re-ranker between retrieval and generation
- HyDE (Hypothetical Document Embeddings) for hard queries
- Query decomposition for multi-aspect queries

### Next Portfolio Project

**MLOps lifecycle:** XGBoost churn model + MLflow + FastAPI + Docker + Evidently AI + GitHub Actions CI/CD. Fills the MLOps gap. Day 12 deployment experience directly preps for this.

### Publication Path

If dual_v2 holds under broader replication, it's publishable at ACL Workshop on Retrieval-augmented Generation or similar. Core claim: "citation density is hiding faithfulness failures; verify-before-cite prompts close the gap without retrieval changes."

---

## 16. Appendix: Reproducibility Notes

### To reproduce the corpus

```bash
export SEMANTIC_SCHOLAR_API_KEY=...  # optional
python src/fetch_corpus.py --max_papers 5000 --output data/raw_corpus.jsonl
python src/select_corpus.py --input data/raw_corpus.jsonl --output data/corpus.jsonl \
    --min_year 2020 --min_citations 3 --max_papers 3500
python src/embed_papers.py --model BAAI/bge-base-en-v1.5
```

### To set up Neo4j

```bash
# Set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env

python src/ingest_papers.py
python src/ingest_citations.py
python src/ingest_authors_venues.py
python src/ingest_gazetteer.py
python src/ingest_gazetteer_edges.py
python src/extract_llm.py
python src/ingest_llm_extraction_edges.py
python src/create_vector_index.py
```

### To run evaluation

```bash
python src/generate_eval_answers.py
python src/eval_answers.py
python src/cross_retriever_comparison.py
python src/correlation_analysis.py --plot
```

### To run the demo locally

```bash
streamlit run app.py
```

### Environment variables

```
# Local Neo4j (development)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_local_password

# AuraDB (deployed environment - same env var NAMES, different values)
AURA_URI=neo4j+ssc://INSTANCE_ID.databases.neo4j.io
AURA_USER=INSTANCE_ID  # NOT "neo4j"
AURA_PASSWORD=...

# Groq
GROQ_API_KEY=gsk_...
```

For HF Spaces, secrets are set via UI. `app.py` reads them via `os.getenv()`.

---

## Conclusion

arxiv-graphrag started as a personal portfolio project and evolved into something with real methodological substance. The dual_v2 finding — a prompt-level intervention enforcing atomic claims and verify-before-cite discipline that closes a 24.6-point faithfulness gap without changing retrieval — is publishable. The project's commitment to pre-registered predictions, honest reporting of dead findings, careful statistical hygiene at small sample sizes, and transparent documentation of deployment failures is the kind of practice that distinguishes credible ML research from publication noise.

The 12-day timeline, $0 infrastructure cost, and end-to-end deployment to a public demo URL also demonstrate that frontier-quality ML research is increasingly accessible to individual researchers. Every component — the LLM (Groq), the graph DB (AuraDB), the embedding model (HF), the demo hosting (HF Spaces) — has a free tier sufficient for serious work.

---

*End of project documentation. Last updated: July 20, 2026.*