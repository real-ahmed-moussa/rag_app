# 📌 RAG App: Hybrid Retrieval Question Answering

> A production-style RAG system that converts PDF folders into a queryable knowledge base via hybrid BM25 + FAISS retrieval and a FastAPI endpoint.

## 📖 Overview
 - Implements a six-stage RAG pipeline: PDF ingestion → chunking → dual indexing → query expansion → hybrid retrieval → grounded generation.
 - Goes beyond a basic RAG reference implementation by adding multi-query rewriting, HyDE (Hypothetical Document Embeddings), and Reciprocal Rank Fusion across all retrieval variants.
 - Built in Python with a clean modular layout separating `ingestion/`, `indexing/`, `retriever/`, `generation/`, and `app/` concerns.
 - Overlapping parent/child chunks with page-level metadata prevent context loss at chunk boundaries and enable source-attributed answers.

## 🏢 Business Impact
Organizations routinely have critical knowledge locked in static PDF files that are unsearchable programmatically and unsafe to query with a generic LLM. This system converts any PDF folder into a queryable knowledge base in a single command, then exposes a JSON API endpoint that can be plugged directly into dashboards, chatbots, or internal tools. Document-constrained generation eliminates hallucination by grounding every answer in retrieved passages, making the system operationally trustworthy for domains where accuracy matters — financial reports, scientific literature, regulatory documents, and technical manuals.

## 🚀 Features
✅ **Six-Stage Ingestion Pipeline:** Extracts page-aware text from PDFs, chunks into overlapping passages, and builds both BM25 and FAISS indexes in a single `pipeline_runner.py` run.  
✅ **Hybrid Retrieval:** Combines BM25 lexical search (Whoosh) and dense semantic search (FAISS) to handle both exact keyword matches and conceptual similarity queries.  
✅ **Multi-Query Expansion + HyDE:** Rewrites each question into 3 paraphrases and a hypothetical answer, then retrieves across all 5 query variants to close vocabulary gaps between questions and documents.  
✅ **Reciprocal Rank Fusion:** Merges results from all retrieval lists by rank rather than raw score, eliminating calibration problems when combining BM25 and cosine similarity outputs.  
✅ **Grounded Generation:** Feeds only the top-5 fused passages to GPT-4o-mini, constraining the response to actual document content and eliminating hallucination.  
✅ **FastAPI Service:** Exposes a `/ask` POST endpoint with Swagger UI and ReDoc docs; accepts any question and returns a JSON-formatted grounded answer.  

## ⚙️ Tech Stack
| Technology                      | Purpose                                                           |
| ------------------------------- | ----------------------------------------------------------------- |
| `Python`                        | Core language for all pipeline and API components                 |
| `FastAPI` + `Uvicorn`           | Web framework exposing the `/ask` question-answering endpoint     |
| `OpenAI API` (GPT-4o-mini)      | LLM for multi-query rewriting, HyDE generation, and final answer |
| `OpenAI Embeddings` (text-embedding-3-small) | Dense vector embeddings for semantic FAISS indexing  |
| `FAISS`                         | Dense vector index for semantic similarity retrieval              |
| `Whoosh`                        | BM25 lexical index for keyword-based retrieval                    |
| `LangChain`                     | Document splitting, vectorstore integration, and embeddings layer |
| `PyPDF2`                        | Page-aware text extraction from PDF files                         |
| `python-dotenv`                 | Loads `OPENAI_API_KEY` from environment file at runtime           |
| `Pydantic`                      | Request model validation for the FastAPI `/ask` endpoint          |

## 📂 Project Structure
<pre>
📦 RAG App
 ┣ 📂 app
 ┃ ┣ 📜 __init__.py
 ┃ ┗ 📜 main_app.py
 ┣ 📂 data
 ┃ ┗ 📂 pdfs
 ┃   ┣ 📜 1_2022 Annual Report.pdf
 ┃   ┣ 📜 2_Comet Tales.pdf
 ┃   ┣ 📜 3_Edwin Hubble - The Surveyor of the Universe.pdf
 ┃   ┣ 📜 4_EE Barnard and His Dark Nebula.pdf
 ┃   ┣ 📜 5_Galileo - the First Optical Astronomer.pdf
 ┃   ┣ 📜 6_Observing NGC5139 - Omega Centauri.pdf
 ┃   ┣ 📜 7_Star Hopping.pdf
 ┃   ┗ 📜 8_The Ferret of Comets.pdf
 ┣ 📂 generation
 ┃ ┣ 📜 __init__.py
 ┃ ┗ 📜 generate_answer.py
 ┣ 📂 indexing
 ┃ ┣ 📜 __init__.py
 ┃ ┗ 📜 bm25_index.py
 ┣ 📂 ingestion
 ┃ ┣ 📜 __init__.py
 ┃ ┣ 📜 chunk_text.py
 ┃ ┣ 📜 embed_store.py
 ┃ ┗ 📜 extract_text.py
 ┣ 📂 retriever
 ┃ ┣ 📜 __init__.py
 ┃ ┗ 📜 query_retriever.py
 ┣ 📂 vectorstores
 ┃ ┣ 📂 bm25_index
 ┃ ┗ 📂 faiss_topic
 ┣ 📜 pipeline_runner.py
 ┣ 📜 requirements.txt
 ┣ 📜 LICENSE
 ┗ 📜 README.md
</pre>

> **Why separate `vectorstores/`?** The BM25 (Whoosh) and FAISS indexes are auto-generated artifacts that must persist between the indexing run and the API process. Isolating them under `vectorstores/` makes it easy to wipe and rebuild indexes without touching source code, and to gitignore the binary index files while committing everything else.

## 🛠️ Installation

1️⃣ **Clone the Repository**
<pre>
git clone https://github.com/real-ahmed-moussa/rag_app.git
cd rag_app
</pre>

2️⃣ **Create a Virtual Environment and Install Dependencies**
<pre>
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell
pip install -r requirements.txt
</pre>

3️⃣ **Configure Your OpenAI API Key**
<pre>
cp .env.example keys.env
# Edit keys.env and set: OPENAI_API_KEY=sk-...
</pre>

4️⃣ **Add PDFs and Build the Indexes**
<pre>
# Place your PDF files in data/pdfs/, then run:
python pipeline_runner.py
</pre>

This runs the full ingestion pipeline (extract → chunk → embed → FAISS → BM25) and writes persisted indexes to `vectorstores/`.

5️⃣ **Start the API**
<pre>
export OPENAI_API_KEY="sk-..."
export KMP_DUPLICATE_LIB_OK=TRUE     # required on macOS with MKL
uvicorn app.main_app:app --reload
</pre>

The service runs at `http://127.0.0.1:8000`. Interactive docs are available at `/docs` (Swagger UI) and `/redoc`.

6️⃣ **Query the API**
<pre>
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "When was Galileo born and when did he die?"}'

curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the total assets in the 2022 Annual Report?"}'
</pre>

## 📊 Results
 - **Task:** Document question-answering over a corpus of 8 astronomy and financial PDF documents via a REST API.
 - **Hybrid retrieval coverage:** BM25 and FAISS each search 60 candidate chunks per query variant; RRF fusion across 5 query formulations (3 paraphrases + 1 HyDE + original) produces a final top-5 context window.
 - **Hallucination control:** Grounded-generation prompt restricts GPT-4o-mini to retrieved passages only; the model returns an explicit "I don't have that information" when the answer is absent from the indexed documents.
 - **Pipeline automation:** A single `python pipeline_runner.py` command executes all 6 ingestion stages and produces ready-to-serve FAISS and BM25 indexes with no manual steps.
 - **API operability:** FastAPI service accepts arbitrary natural-language questions and returns JSON-formatted answers; Swagger UI available for interactive testing without a client.

## 📝 License
This project is shared for portfolio purposes only and may not be used for commercial purposes without permission.
