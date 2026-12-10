# Hybrid Retrieval-Augmented Generation with Semantic, Lexical, Topic-Aware, and Knowledge Graph Retrieval for Indian Statutory Information

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raghulpalanikumar/Hybrid-Rag-Indian-Statutory/blob/main/Hybrid_RAG_Indian_Statutory_Colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Recall@5](https://img.shields.io/badge/Recall%405-0.9500-brightgreen)
![nDCG@5](https://img.shields.io/badge/nDCG%405-0.8900-brightgreen)
![MRR](https://img.shields.io/badge/MRR-0.8700-brightgreen)

> Official repository, implementation notebook, and evaluation benchmark for the *PeerJ Computer Science* (AI Application) manuscript: *"Hybrid Retrieval-Augmented Generation with Semantic, Lexical, Topic-Aware, and Knowledge Graph Retrieval for Indian Statutory Information"*.

---

## Table of Contents

1. [Description](#description)
2. [Dataset Information](#dataset-information)
3. [Code Information](#code-information)
4. [Requirements](#requirements)
5. [Usage Instructions](#usage-instructions)
6. [Methodology](#methodology)
7. [Results Summary](#results-summary)
8. [Limitations and Future Work](#limitations-and-future-work)
9. [Use of Artificial Intelligence Tools](#use-of-artificial-intelligence-tools)
10. [Citations](#citations)
11. [License and Contribution Guidelines](#license-and-contribution-guidelines)
12. [Authors, Declarations, and Acknowledgements](#authors-declarations-and-acknowledgements)

---

## Description

Statutes in India are lengthy and written in dense legal terminology, causing conventional keyword searches to miss relevant provisions when users describe an incident in everyday language. This project implements a multi-signal **Retrieval-Augmented Generation (RAG)** pipeline tailored for Indian statutory information retrieval and grounded explanation generation.

The system integrates four complementary retrieval signals:
1. **Dense Semantic Retrieval** using **BAAI General Embedding Multi-Lingual, Multi-Functionality, Multi-Granularity (`BAAI/bge-m3`)** (1024-dimensional normalized embeddings).
2. **Lexical Retrieval** using **Okapi Best Matching 25 (`BM25`)** (`k1 = 1.5`, `b = 0.75`) to preserve sensitivity to exact section numbers, offense names, and statutory thresholds.
3. **Topic-Aware Clustering** using **BERTopic** (UMAP + HDBSCAN + c-TF-IDF) to organize provisions into unsupervised legal themes and disambiguate look-alike offenses.
4. **Knowledge Graph Expansion** using **NetworkX** one-hop traversal over shared-topic, explicit cross-reference, and cosine-similarity (`θ = 0.75`) edges to surface linked definitions and penalty clauses.

Candidate lists from all four channels are combined via **Reciprocal Rank Fusion (RRF)** (`κ = 60`), scored with an Optuna-tuned semantic/lexical blend (`α = 0.7784`), refined by a **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `β = 0.2083`, `22 candidates → top 5`), and passed to **`openai/gpt-oss-20b`** via the Groq Application Programming Interface (API) (`temperature = 0.2`) to produce a structured five-field output (**Relevant Section**, **Explanation**, **Penalty**, **Connected Sections**, and **Summary**) alongside an interactive **Gradio** web interface.

---

## Dataset Information

### 1. Statutory Corpus (`ipc_sections.csv`)
- **Source:** Kaggle Dataset — [*Indian Penal Code (IPC) Sections Information*](https://www.kaggle.com/datasets/dev523/indian-penal-code-ipc-sections-information)
- **Format:** CSV (`sections`, `offense`, `description`, `punishment`), zero missing values.
- **Corpus Statistics:**

| Processing Stage | Count |
| :--- | ---: |
| Raw statutory records in `ipc_sections.csv` | 444 |
| Unique statutory documents after deduplication | 442 |
| Overlapping text chunks (`chunk_size = 700`, `overlap = 100`, `min_length = 100`) | 1,321 |
| Unsupervised legal topics discovered by BERTopic | 34 (+ outlier topic `-1`) |

> **Note on Statutory Currency:** The Indian Penal Code (IPC) was replaced by the *Bharatiya Nyaya Sanhita (BNS), 2023* on 1 July 2024. The IPC dataset is used here as a structured, open benchmark to evaluate the retrieval and explanation methodology; the same pipeline applies directly to the BNS and other Indian statutes.

### 2. Evaluation Query Sets & Ground-Truth Labels
- **Validation Set:** 100 manually formulated English natural-language queries with expert-adjudicated IPC section labels (annotated independently by two annotators with knowledge of Indian statutory law and adjudicated by a third). Used exclusively for hyperparameter tuning with Optuna (30 trials).
- **Held-Out Test Set:** 100 separate English natural-language queries with ground-truth IPC section labels, strictly isolated from tuning and used for all reported ablation, optimized pipeline, and baseline comparisons.
- **Exploratory Category-Level Set:** 10 illustrative natural-language queries across distinct IPC offense categories (1 query per category: *Forgery, Breach of trust, Cheating, Theft, Kidnapping, Defamation, Murder, Robbery, Rape, Extortion*), evaluated separately using the frozen optimal configuration.

---

## Code Information

| File / Artifact | Role |
| :--- | :--- |
| `Hybrid_RAG_Indian_Statutory_Colab.ipynb` | End-to-end executable notebook containing all pipeline stages: data loading, preprocessing, recursive chunking, BGE-M3 embedding generation, BM25 indexing, BERTopic clustering, NetworkX knowledge graph construction, RRF fusion, Optuna hyperparameter search, Cross-Encoder re-ranking, Groq LLM structured generation, ablation/baseline evaluation, and the Gradio web application. |
| `ipc_sections.csv` | Source IPC statutory dataset downloaded from Kaggle (placed in `/content/` in Colab or `./data/` locally). |
| `validation_queries.csv` / `test_queries.csv` | Annotated validation (100 queries) and held-out test (100 queries) benchmarks with ground-truth IPC section identifiers. |
| `README.md` | Project documentation, methodology, reproduction guide, and citations. |
| `LICENSE` | MIT Open-Source License. |

### Generated Outputs During Execution
Running the notebook produces the following intermediate and result files:
- `chunk_embeddings.pkl` & `chunk_embeddings_topics.pkl` — Cached 1024-d BGE-M3 chunk vectors and BERTopic topic assignments.
- `legal_chunks.csv` — The 1,321 preprocessed chunks with parent section metadata.
- `Hybrid_RAG_Test_Results_100_queries.csv` — Per-query retrieval metrics (`Precision@5`, `Recall@5`, `F1@5`, `MRR`, `nDCG@5`, `Retrieval Accuracy@5`).
- `Hybrid_RAG_Answers_100_queries.csv` — Generated five-field structured responses and `Answer-Level Accuracy` scores.
- Visualization PNGs — Optuna optimization trace, per-query metrics, topic-size distribution, and `Topic_5` knowledge graph neighborhood.

---

## Requirements

### Computing Environment
- **Tested Execution Runtime (Reported Results):** Google Colab (Linux), NVIDIA Tesla T4 GPU (16 GB VRAM), ~2 vCPUs, 12 GB system RAM, **Python 3.10**.
- **Development Workstation:** 8-core CPU, 32 GB RAM, NVIDIA RTX 4090 GPU.
- **External Service:** A free [Groq API key](https://console.groq.com/) for inference with `openai/gpt-oss-20b`.

### Python Dependencies
Install the required libraries using `pip`:

```bash
pip install -q \
  langchain langchain-text-splitters \
  sentence-transformers \
  bertopic umap-learn hdbscan \
  rank-bm25 \
  networkx \
  optuna \
  groq \
  gradio \
  pandas numpy scikit-learn matplotlib
```

Core library versions/components used in the pipeline:
- `Python >= 3.10`
- `sentence-transformers` (for `BAAI/bge-m3` and `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- `langchain` / `langchain-text-splitters` (`RecursiveCharacterTextSplitter`)
- `bertopic` (`v0.16+`), `umap-learn`, `hdbscan`
- `rank-bm25` (`BM25Okapi`)
- `networkx`
- `optuna` (TPE sampler)
- `groq`
- `gradio`

---

## Usage Instructions

### Option A: Run in Google Colab (Recommended)
1. Click the **Open in Colab** badge at the top of this README (or open `Hybrid_RAG_Indian_Statutory_Colab.ipynb` in Google Colab).
2. Set the runtime hardware accelerator to GPU: **Runtime → Change runtime type → T4 GPU**.
3. Download `ipc_sections.csv` from the [Kaggle IPC Dataset](https://www.kaggle.com/datasets/dev523/indian-penal-code-ipc-sections-information) and upload it to `/content/ipc_sections.csv`.
4. Obtain an API key from the [Groq Console](https://console.groq.com/). In Colab's left sidebar, open **Secrets (key icon)**, add `GROQ_API_KEY`, and toggle **Notebook access** on.
5. Run all cells (**Runtime → Run all**) to preprocess the corpus, build all four indices, run Optuna tuning (or load the frozen optimal parameters `α = 0.7784`, `β = 0.2083`, `k_candidates = 22`), evaluate on the 100-query test set, and launch the Gradio interface.

### Option B: Run Locally
1. **Clone the repository:**
   ```bash
   git clone https://github.com/raghulpalanikumar/Hybrid-Rag-Indian-Statutory.git
   cd Hybrid-Rag-Indian-Statutory
   ```
2. **Create a Python 3.10+ environment and install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt  # or run the pip install command in Requirements above
   ```
3. **Set your Groq API key** (never hardcode or commit API keys):
   ```bash
   export GROQ_API_KEY="your_groq_api_key_here"   # Windows PowerShell: $env:GROQ_API_KEY="your_groq_api_key_here"
   ```
4. **Load the dataset and execute the notebook:**
   Place `ipc_sections.csv` in the working directory and launch Jupyter:
   ```bash
   jupyter notebook Hybrid_RAG_Indian_Statutory_Colab.ipynb
   ```

### Configurable Execution Switches
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `RUN_ANSWER_EVAL` | `True` | Runs Groq API generation across the 100 test queries for `Answer-Level Accuracy`. |
| `UI_CHOICE` | `"dashboard"` | Selects the Gradio web layout (`"simple"`, `"dashboard"`, or `"dark"`). |

---

## Methodology

### Pipeline Architecture
1. **Dataset Preprocessing:** Deduplicate `444 → 442` IPC records, strip three recurring boilerplate strings, normalize whitespace/punctuation, concatenate `section + offense + description + punishment` into `combined_text`, and convert to LangChain `Document` objects.
2. **Recursive Overlapping Chunking:** Split documents using `RecursiveCharacterTextSplitter` (`chunk_size = 700`, `chunk_overlap = 100`, separator priority `["\n\n", "\n", " ", ""]`), discarding fragments `< 100` characters, yielding **1,321 chunks**.
3. **Multi-Representation Indexing (Seed = 42):**
   - **Semantic (`BGE-M3`):** Unit-normalized 1024-d embeddings scored via dot product (`Sim_sem`).
   - **Lexical (`BM25`):** Okapi BM25 (`k1 = 1.5`, `b = 0.75`, min–max normalized to `[0, 1]`).
   - **Topic Modeling (`BERTopic`):** UMAP (`n_neighbors = 15`, `n_components = 5`, `min_dist = 0.0`, `metric = cosine`) + HDBSCAN (`min_cluster_size = 10`, `min_samples = 5`, `metric = euclidean`, `eom`) + `c-TF-IDF`, with off-topic discount `γ = 0.80`.
   - **Knowledge Graph (`NetworkX`):** Undirected graph over chunks with edges for shared topic (`weight = 1.00`), explicit cross-reference (`weight = 1.00`), and cosine similarity `> 0.75` (`weight = cosine_sim`), followed by one-hop neighborhood expansion.
4. **Candidate Fusion & Hybrid Scoring:** Merge the 4 ranked channel lists via **Reciprocal Rank Fusion** (`M = 4`, `κ = 60`), and compute `Score_hybrid = α·Sim_sem + (1 − α)·BM25_norm`.
5. **Cross-Encoder Re-Ranking:** Re-score top `k_candidates = 22` passages using `cross-encoder/ms-marco-MiniLM-L-6-v2` and compute `Score_final = (1 − β)·Score_hybrid + β·σ(f_CE)` to select the top `k_final = 5` chunks.
6. **Hyperparameter Optimization:** **Optuna** (30 trials, TPE sampler) maximizes mean validation `F1@5` (best trial `#18`, validation mean `F1@5 = 0.3611`), yielding `α = 0.7784`, `β = 0.2083`, `k_candidates = 22`.
7. **Grounded Structured Generation:** Pass the top 5 evidence chunks in an XML context block to `openai/gpt-oss-20b` via Groq API (`temperature = 0.2`) to output **Relevant section**, **Explanation**, **Penalty**, **Connected sections**, and **Summary**.

---

## Results Summary

### Held-Out 100-Query Test Set (Optimized Pipeline)
*(F1@5 computed from macro-averaged Precision@5 and Recall@5, matching Table 4 of the manuscript.)*

| Metric | Score |
| :--- | ---: |
| **Precision@5** | **0.5500** |
| **Recall@5** | **0.9500** |
| **F1@5** | **0.6967** |
| **Mean Reciprocal Rank (MRR)** | **0.8700** |
| **nDCG@5** | **0.8900** |
| **Retrieval Accuracy@5** | **0.9500** |
| **Answer-Level Accuracy** | **0.9500** |

### Cumulative Ablation Study (100-Query Test Set)

| Configuration | Precision@5 | Recall@5 | F1@5 | MRR | nDCG@5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.1200 | 0.1283 | 0.1240 | 0.2833 | 0.2104 |
| BGE-M3 | 0.5400 | 0.7167 | 0.6159 | 0.7917 | 0.6842 |
| BGE-M3 + BM25 | 0.5200 | 0.7800 | 0.6240 | 0.8200 | 0.7500 |
| + BERTopic | 0.5000 | 0.8200 | 0.6212 | 0.8400 | 0.7900 |
| + Knowledge graph | 0.4700 | 0.8700 | 0.6103 | 0.8500 | 0.8300 |
| + RRF + Optuna | 0.4300 | 0.9300 | 0.5881 | 0.8600 | 0.8700 |
| **Full system + Cross-Encoder** | **0.5500** | **0.9500** | **0.6967** | **0.8700** | **0.8900** |

### Baseline Comparison (100-Query Test Set)

| Framework | P@5 | R@5 | F1@5 | MRR | nDCG@5 | Answer acc. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical search (BM25) | 0.1200 | 0.1283 | 0.1240 | 0.2833 | 0.2104 | 0.6000 |
| Standard vector RAG | 0.5400 | 0.7167 | 0.6159 | 0.7917 | 0.6842 | 0.9000 |
| Hybrid vector–lexical RAG | 0.5400 | 0.7083 | 0.6128 | 0.8083 | 0.6915 | 0.9000 |
| Topic-enhanced IR | 0.4800 | 0.6333 | 0.5461 | 0.7333 | 0.6210 | 0.8000 |
| Graph-RAG frameworks | 0.5000 | 0.6833 | 0.5775 | 0.7750 | 0.6628 | 0.8000 |
| Multi-stage legal re-ranking | 0.5200 | 0.7000 | 0.5967 | 0.8250 | 0.7103 | 0.9000 |
| **Proposed framework (optimized)** | **0.5500** | **0.9500** | **0.6967** | **0.8700** | **0.8900** | **0.9500** |

---

## Limitations and Future Work

- **Limitations:**
  1. Evaluated on a single historical statute (the IPC, replaced by the Bharatiya Nyaya Sanhita on 1 July 2024) using a Kaggle corpus that includes plain-language descriptions alongside statutory text.
  2. Single experimental run over 100-query validation and 100-query test sets without confidence intervals, significance tests, or inter-annotator agreement statistics; per-category analysis covers only 1 query per category.
  3. Baseline paradigms used fixed hyperparameters while the proposed system was tuned with Optuna, and the cumulative ablation did not separately isolate candidate-pool size and re-ranking from topic/graph signals.
  4. `Answer-Level Accuracy` measures BGE-M3 embedding similarity (`≥ 0.9864` across per-query samples regardless of retrieval quality) rather than legal correctness; generated outputs were not evaluated by legal professionals, and no closed-book LLM baseline or explicit hallucination audit was run.
  5. Only English queries were tested, and external Groq API hosting introduces potential output variation if the hosted model updates.
- **Future Work:** Port and evaluate on the *Bharatiya Nyaya Sanhita (BNS)*, *Bharatiya Nagarik Suraksha Sanhita*, and judicial case-law citation graphs; conduct formal legal-expert evaluation of answer correctness and hallucination rates; compare against Optuna-tuned baselines with statistical confidence intervals; and extend evaluation to Hindi and regional Indian languages.

---

## Use of Artificial Intelligence Tools

- **System Pipeline Models:** `BAAI/bge-m3` (version 1.0, `https://huggingface.co/BAAI/bge-m3`), `cross-encoder/ms-marco-MiniLM-L-6-v2` (L-6-v2 release, `https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2`), `BERTopic` (v0.16, `https://maartengr.github.io/BERTopic/`), and `openai/gpt-oss-20b` (OpenAI 2025 model card, `https://arxiv.org/abs/2508.10925`) via the Groq API (`https://groq.com/`). Ground-truth query annotations were created manually by human annotators, not by LLMs.
- **Manuscript Preparation Assistance:** **Antigravity** (Google DeepMind, 2026 release; `https://antigravity.google/`, powered by **Gemini 4**) was used for editorial grammar and clarity refinement, formatting compliance checks, and regenerating high-resolution figures from verified experimental outputs. All code, datasets, quantitative results, and scientific claims were verified and approved by the authors.

---

## Citations

### Project Citation
```bibtex
@article{devisurya2026hybridrag,
  title   = {Hybrid Retrieval-Augmented Generation with Semantic, Lexical, Topic-Aware, and Knowledge Graph Retrieval for Indian Statutory Information},
  author  = {Devisurya, V and Raghul, P and Sabarisri, S and Mithun, P M},
  journal = {PeerJ Computer Science},
  year    = {2026},
  note    = {Submitted}
}
```

### Dataset & Core Tooling Citations
- **IPC Dataset:** Kaggle — *Indian Penal Code (IPC) Sections Information*, `https://www.kaggle.com/datasets/dev523/indian-penal-code-ipc-sections-information`
- **BGE-M3:** Chen J, Xiao S, Zhang P, Luo K, Lian D, Liu Z. (2024). *BGE M3-Embedding: multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation.* arXiv:2402.03216.
- **BERTopic:** Grootendorst M. (2022). *BERTopic: neural topic modeling with a class-based TF-IDF procedure.* arXiv:2203.05794.
- **RRF:** Cormack GV, Clarke CLA, Buettcher S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* ACM SIGIR 2009, 758–759.
- **Optuna:** Akiba T, Sano S, Yanase T, Ohta T, Koyama M. (2019). *Optuna: a next-generation hyperparameter optimization framework.* ACM SIGKDD 2019, 2623–2631.
- **NetworkX:** Hagberg AA, Schult DA, Swart PJ. (2008). *Exploring network structure, dynamics, and function using NetworkX.* SciPy 2008, 11–15.
- **OpenAI `gpt-oss-20b`:** OpenAI. (2025). *gpt-oss-120b & gpt-oss-20b model card.* arXiv:2508.10925.

---

## License and Contribution Guidelines

### License
This codebase and accompanying annotated query benchmarks are released under the **MIT License** (see `LICENSE`). The underlying IPC corpus (`ipc_sections.csv`) remains subject to the terms of its Kaggle source repository.

### Contribution Guidelines
Contributions that extend statutory coverage (e.g., mapping IPC provisions to the *Bharatiya Nyaya Sanhita*), add multilingual or code-mixed Indian legal test queries, improve citation/case-law graph construction, or add statistical significance testing are welcome:
1. Fork the repository and create a feature branch (`git checkout -b feature/your-feature`).
2. Keep changes modular, avoid committing API keys or large binary artifacts, and verify notebook reproducibility end-to-end.
3. Open a pull request clearly describing your change, affected files, and evaluation impact.

### Security & Legal Disclaimer
- **Security:** Never commit API keys (`GROQ_API_KEY`) to version control. Always supply credentials via Colab Secrets or environment variables.
- **Disclaimer:** This software and all generated outputs are provided solely for academic research and educational purposes and **do not constitute legal advice**. Always consult authoritative statutory publications and a qualified legal practitioner for legal decisions.

---

## Authors, Declarations, and Acknowledgements

**Authors:** Devisurya V¹, Raghul P¹, Sabarisri S¹, Mithun P M¹  
¹ Department of Information Technology, Kongu Engineering College, Perundurai, Erode-638 060, Tamil Nadu, India  
**Corresponding Author:** Devisurya V (`swathisurya11@gmail.com`)

- **Funding:** The authors received no external funding for this work.
- **Competing Interests:** The authors declare no competing interests.
- **Acknowledgements:** The authors thank the Department of Information Technology, Kongu Engineering College, Perundurai, Tamil Nadu, India, for providing the research environment, and acknowledge the open-source communities behind BGE-M3, BERTopic, Sentence-Transformers, LangChain, NetworkX, Optuna, Groq, and Gradio.
