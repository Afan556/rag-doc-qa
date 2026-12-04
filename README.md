# RAG Document Q&A System with Evaluation

A question-answering system over a set of research papers. It finds the passages relevant to a question, reranks them, and (in progress) has an LLM answer using only those passages, with citations to the source file and page number. The project also includes an evaluation harness for comparing chunk sizes, embedding models, and retrieval strategies with measured results instead of guesses.

> **Project status: work in progress.** The ingestion, embedding, vector search, reranking, and LLM connection are built and tested. Answer generation with citations, the UI, and the full evaluation are in progress. See the [status table](#project-status). Nothing in this README claims a result that has not been measured.

## Why this project

Large language models don't know your private or recent documents, and they can state wrong things with confidence. Retrieval-Augmented Generation (RAG) addresses this by retrieving relevant text at question time and giving it to the model as evidence.

Most RAG demos stop at "it answers questions". This project focuses on the parts that decide whether a RAG system is actually good: clean ingestion, a retrieval stage that can be measured, and an evaluation that compares design choices.

## Project status

| Component | Status |
|---|---|
| PDF ingestion, text cleaning, chunking, reference/table filtering | Done, unit tested |
| Embeddings and FAISS vector index | Done |
| Dense retrieval | Done |
| Cross-encoder reranking | Done |
| LLM connection (Groq, OpenAI-compatible API) | Done (wrapper + smoke test) |
| Grounded prompt with `[source p#]` citations, `answer()` function | In progress |
| Streamlit UI | Planned |
| Evaluation set (30-50 questions) and experiments | Planned (3 seed questions exist) |
| Deployment and screenshots | Planned |

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Offline indexing (run once)"]
        A["PDFs"] --> B["Extract and clean text"]
        B --> C["Chunk: 800 chars, 100 overlap"]
        C --> D["Filter references and tables"]
        D --> E["Embed with MiniLM (384-dim)"]
        E --> F[("FAISS index")]
    end
    subgraph Query["Online query"]
        Q["Question"] --> QE["Embed question"]
        QE --> R["FAISS: top 20 chunks"]
        R --> RR["Cross-encoder rerank: top 5"]
        RR --> P["Grounded prompt"]
        P --> L["LLM (Groq)"]
        L --> ANS["Answer with citations"]
        ANS --> UI["Streamlit UI"]
    end
    F --> R
    classDef planned stroke-dasharray: 5 5
    class P,ANS,UI planned
```

Dashed boxes are not built yet.

## Tech stack

Python, pypdf, sentence-transformers (`all-MiniLM-L6-v2` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker), FAISS, Groq API via the OpenAI Python SDK, pytest, ruff, Git/GitHub. Planned: Streamlit.

## Document set

Ten open-access arXiv papers on retrieval and RAG: BERT (1810.04805), Sentence-BERT (1908.10084), Dense Passage Retrieval (2004.04906), ColBERT (2004.12832), RAG (2005.11401), HyDE (2212.10496), Lost in the Middle (2307.03172), RAGAS (2309.15217), a RAG survey (2312.10997), and Self-RAG (2310.11511).

The PDFs are not committed to this repository. Download them from `https://arxiv.org/pdf/<id>` into `data/raw/`. The pipeline reads every `.pdf` in that folder.

After ingestion: **702 chunks** (about 800 characters each, 100 overlap).

## How to run

Requires Python 3.10 or newer.

```bash
# 1. Clone and enter the project
git clone https://github.com/Afan556/rag-doc-qa.git
cd rag-doc-qa

# 2. Create and activate a virtual environment
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 3. Install dependencies (the first run downloads PyTorch and two small models)
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env        # Windows: copy .env.example .env
# Edit .env and set GROQ_API_KEY and GROQ_MODEL (free key from console.groq.com)

# 5. Put the PDFs in data/raw/, then build the chunks and the index
python scripts/ingest.py
python scripts/build_index.py

# 6. Search (add --rerank to use the cross-encoder)
python scripts/search.py "How does ColBERT late interaction work?" --rerank
```

Other useful commands:

```bash
python -m pytest                    # unit tests
python scripts/check_chunks.py      # data quality report for the chunk file
python scripts/rank_check.py        # where does the correct chunk rank, with and without reranking?
python scripts/list_models.py       # list models available on your Groq account
python scripts/llm_test.py          # check that the LLM connection works
```

## Project structure

```
rag-doc-qa/
├── app/            # Streamlit UI (planned)
├── data/
│   ├── raw/        # source PDFs (not committed)
│   └── processed/  # chunks and FAISS indexes (not committed)
├── docs/           # diagrams and screenshots
├── eval/           # evaluation questions and results
├── scripts/        # command-line entry points
├── src/rag/        # library code: ingest, index, rerank, llm
└── tests/          # unit tests
```

## Key design decisions and trade-offs

- **Local embeddings and reranker, hosted LLM.** Embedding and reranking run on CPU for free, which keeps indexing private and makes comparing embedding models free. Only the retrieved passages are sent to the LLM. The whole project runs at no cost on a free LLM tier.
- **FAISS with exact search (`IndexFlatIP`).** With about 700 vectors, exact search is instant, so approximate indexes would add complexity for no gain. Vectors are normalized so inner product equals cosine similarity. At large scale I would switch to an approximate index (HNSW or IVF) or a vector database.
- **Two-stage retrieval.** A fast bi-encoder search fetches a wide candidate set (top 20). A slower but more accurate cross-encoder reorders it (top 5). The reranker can only reorder what the first stage returns, so final quality is capped by first-stage recall.
- **Chunking by characters, per page.** Simple and predictable, and it keeps page numbers exact for citations. The cost: a sentence crossing a page break is split, and character counts are only a rough proxy for tokens. The 800-character size also fits the 256-token limit of the embedding model, which truncates longer inputs.
- **Heuristic text cleaning.** Unicode normalization fixes ligatures, and de-hyphenation rejoins split words. De-hyphenation can wrongly merge real hyphenated compounds.
- **Gold answers defined by (paper, key phrase), not chunk IDs,** so evaluation questions stay valid when the chunk size changes.
- **Provider-swappable LLM.** The LLM is called through the OpenAI-compatible API behind a small wrapper (`src/rag/llm.py`), so changing providers is a configuration change.
- **`temperature=0`** for reproducible comparisons between configurations.

## Challenges and what I learned

- **Dirty PDF text.** The first chunks contained `ﬁ` ligatures (breaking exact matches), words split across lines, and chunks cut mid-word. Fixed with Unicode normalization, de-hyphenation, and word-boundary chunking.
- **Bibliographies in the index.** Reference lists were being indexed and would have been retrieved and cited. A first fix based on counting years per chunk missed many citation chunks, and a page-level version failed because related-work pages are as citation-dense as reference pages. The working fix anchors on the "References" heading and keeps appendices. Result: 888 to 702 chunks, and chunks containing "arXiv preprint" dropped from 52 to 0.
- **Table chunks.** Chunks that are mostly digits embed poorly, so they are filtered.
- **Verifying data instead of trusting the pipeline.** A data-quality script caught problems that unit tests did not. A Windows console encoding issue made a clean file look corrupted, which I diagnosed by checking the file with Python instead.
- **A reranker cannot fix a recall failure.** See the early findings below.

## Early findings (3 seed questions, not a real evaluation)

These come from three hand-written questions and are only indicative. The real evaluation will use 30-50 questions.

| Question | Dense search: rank of first correct chunk | After reranking a pool of 20 |
|---|---|---|
| How does ColBERT late interaction work? | 6 | 2 |
| What does Lost in the Middle say about where relevant documents are placed? | 1 | 3 |
| What metrics does RAGAS use to measure faithfulness? | not in top 50 | not in top 20 |

Observations: reranking rescued the ColBERT answer, slightly hurt the Lost in the Middle ranking, and could not help the RAGAS question because the correct chunk never reached the reranker. That chunk mixes a prompt description with the faithfulness definition, which dilutes its embedding. This is a motivating case for testing keyword search (BM25), smaller chunks, or query rewriting.

## Evaluation plan

A test set of 30-50 questions with known source (paper and page) and reference answers, including some questions whose answer is not in the documents.

| Metric | What it measures |
|---|---|
| Hit@k | Is a correct chunk in the top k results? |
| MRR | How high is the first correct chunk ranked? |
| Faithfulness | Is every claim in the answer supported by the retrieved text? |
| Answer correctness | Does the answer match the reference? |

Experiments to run: chunk size (e.g. 400, 800, 1200 characters), embedding model, and retrieval strategy (dense only, dense with reranking, hybrid with BM25).

| Configuration | Hit@5 | MRR | Faithfulness |
|---|---|---|---|
| _Results pending_ | | | |

## Limitations

- Tables and figures from PDFs come out as jumbled text; they are partly filtered, not parsed.
- Reference and table filters are heuristics and can occasionally remove good text or miss bad text.
- Sentences crossing page boundaries are split.
- The evaluation set is small and written by one person, so results will be noisy. LLM-based judging has its own biases.
- The free LLM tier has rate limits that may change.

## Screenshots and demo

_Coming soon: Streamlit UI screenshots and a short demo._

## Future improvements

- Hybrid retrieval (BM25 plus dense with reciprocal rank fusion)
- Token- or sentence-aware chunking
- Layout-aware PDF parsing for tables
- Conversation memory for follow-up questions
- Docker image and CI (ruff and pytest on every push)
- A larger test set with a second annotator

## Acknowledgments

Built on the research papers listed above and the open-source `sentence-transformers`, FAISS, and pypdf libraries.
