# Verbatim Lab — Mini RAG Workbench

**Submission Links**
- **Live URL:** `<ADD_YOUR_VERCEL_PRODUCTION_URL_HERE>`
- **Public GitHub Repo:** `https://github.com/AMODADARSH/predusk-mini-rag`
- **Candidate Resume:** `<ADD_YOUR_RESUME_LINK_HERE>`

Verbatim Lab is a production-minded Mini RAG web application built with React, TypeScript, Express, **Firebase Cloud Firestore (Spark free tier — no credit card required)**, and the Google `@google/genai` SDK. Users ingest pasted text or upload `.txt`, `.md`, and `.pdf` files into a cloud-hosted vector store, query their corpus through a transparent **Hybrid Dense + Okapi BM25 RRF + MMR → Calibrated Reranker → Citation-Grounded LLM → Sentence-Level Claim Faithfulness Verifier** pipeline, explore their live vector space in an **Interactive 2D PCA Embedding Atlas**, inspect per-stage latency and rough token/cost estimates, and validate quality with a built-in **5-Q/A Gold Evaluation Suite** with JSON report export.

---

## Architecture Diagram

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                      React + Tailwind Frontend (Vite)                      │
│  · Query & Citations (inline [1], [2], Claim Audit, timing/cost telemetry) │
│  · Pipeline Inspection (Retrieved vs Reranked + live 2D PCA Embedding Map) │
│  · Knowledge Corpus (paste text, .txt/.md/.pdf upload, chunk inspector)    │
│  · 5-Q/A Eval Suite (Recall@4, Citation Precision, Faithfulness, JSON)     │
└──────────────┬──────────────────────────────────────────┬──────────────────┘
               │ Firebase Client SDK + vectorMath.ts      │ HTTPS /api/rag/*
               │ (Hybrid BM25+Dense RRF, MMR, 2D PCA)     │ (Firebase ID Token)
               ▼                                          ▼
┌─────────────────────────────────────┐    ┌─────────────────────────────────┐
│   Cloud Firestore (Spark Free Tier) │    │  Express API (api/index.js)     │
│  · users/{uid}                      │    │  · RS256 Firebase JWT verifier  │
│  · users/{uid}/documents/{sha256}   │    │  · In-memory PDF/MD/TXT parser  │
│  · users/{uid}/chunks/{sha256}_{pos}│    │  · Heading-aware chunker (900t) │
│    (768d L2 vector + metadata)      │    │  · Server-side @google/genai +  │
│  · users/{uid}/queryLogs/{logId}    │    │    automatic Groq fallback:     │
└─────────────────────────────────────┘    │    - gemini-embedding-2 (768d)  │
                                           │    - gemini-decision-1 (rerank) │
                                           │    - gemini-4-hydrogen (answer) │
                                           │    - llama-3.3-70b / 3.1-8b     │
                                           └─────────────────────────────────┘
```

---

## Cloud Vector Store & Schema Configuration

- **Hosted Provider:** Firebase Cloud Firestore (Spark free tier, zero credit card required; daily free allowance of 50k read units and 40k write units)
- **Collection Paths & Schema (`firebase-blueprint.json` + `firestore.rules`):**
  - `users/{uid}` — Private verified user profile
  - `users/{uid}/documents/{contentHash}` — Indexed document metadata (`title`, `source`, `sourceType`, `contentHash`, `chunkSize`, `chunkOverlap`, `chunkCount`, `totalTokens`, `createdAt`, `updatedAt`)
  - `users/{uid}/chunks/{contentHash}_{position}` — Vector chunks storing `embedding` (`number[768]`, ~6 KB per chunk) + citation metadata (`documentId`, `title`, `source`, `section`, `position`, `charStart`, `charEnd`, `tokenCount`, `content`)
  - `users/{uid}/queryLogs/{logId}` — Immutable per-user query timing, token, and rough cost history
- **Embedding Dimensionality:** `768` dimensions (Matryoshka truncation from `gemini-embedding-2`, L2-normalized prior to storage so inner product equals exact cosine similarity)
- **Upsert & Deduplication Strategy:**
  - Normalized document text is hashed with SHA-256 (`contentHash`) and used directly as the Firestore document ID.
  - Re-ingesting identical content updates the parent `documents/{contentHash}` metadata in place, deletes prior chunks, and writes the new chunks atomically in batched commits—guaranteeing zero duplicate vectors while letting users tune chunk size or overlap cleanly.
- **Security Rules & Session Isolation (`firestore.rules`):**
  - Default-deny catch-all, per-user owner isolation (`request.auth.uid == userId`) supporting zero-friction **Firebase Anonymous guest sessions** (`sign_in_provider == 'anonymous'`) alongside optional verified Google accounts (`email_verified == true`), strict key allowlists (`hasAll`/`hasOnly`), parent existence checks (`existsAfter`), immutable chunk/log protections, strict `embedding.size() == 768` validation, and a server-side per-user API rate limiter.

---

## Chunking, Retriever, Reranker & LLM Settings

| Stage | Provider / Algorithm | Default Configuration |
| :--- | :--- | :--- |
| **Chunking** | Heading-aware recursive splitter (`api/index.js`) | `900` target tokens (configurable `300–1200`), `15%` overlap (`~135` tokens). Captures Markdown/numbered headings as `section` metadata alongside `source`, `title`, `position`, `charStart`, `charEnd`, and `tokenCount`. |
| **Embeddings** | Google `gemini-embedding-2` | `768` dims, `RETRIEVAL_DOCUMENT` at ingest, `RETRIEVAL_QUERY` at query time, L2-normalized. |
| **Retriever** | Hybrid Dense Cosine + Okapi BM25 RRF + MMR (`src/lib/vectorMath.ts`) | Combines exact 768d cosine similarity with technical-aware Okapi BM25 (`k1 = 1.5`, `b = 0.75`) via Reciprocal Rank Fusion (`α = 0.65`, `k = 60`, toggleable to Dense Only), then applies MMR (`λ = 0.70`) to select Top-`8` diverse candidates. |
| **Reranker** | Google `gemini-decision-1` (fallback: Groq `llama-3.3-70b-versatile`) | Scores all `8` MMR candidates in a single batched zero-output-token call against a 5-level relevance rubric (`0–4`, normalized to `0.00–1.00`). Keeps Top-`4` chunks with `rerankScore >= 0.28`. |
| **Answering LLM** | Google `gemini-4-hydrogen` (`ThinkingLevel.LOW`, fallback: `gemini-3.1-flash-lite` → Groq `llama-3.3-70b-versatile` → `llama-3.1-8b-instant`) | Strict JSON schema (`answer`, `grounded`, `citedIndices`, `noAnswerReason`). Enforces inline `[1]`, `[2]` citations mapped to snippets below the answer and graceful no-answer abstention when evidence is missing. |
| **Claim Verifier** | Google `gemini-decision-1` (`noul` Entailment, fallback: Groq `llama-3.1-8b-instant`) | Splits grounded answers into atomic sentences and verifies each claim against the retrieved context in one batched zero-output-token pass, reporting calibrated `P(entailed)` (`Verified ≥ 0.72`, `Partial ≥ 0.45`, `Unsupported < 0.45`). |
| **Embedding Atlas** | Exact 2D Power-Iteration PCA (`src/lib/vectorMath.ts`) | Projects the corpus's real 768-dim L2-normalized chunk vectors and live query vector into an interactive 2D SVG map showing PC1/PC2 variance explained, kept citations, and reranker-filtered candidates. |

---

## Minimal Evaluation (5 Gold Q/A Pairs)

Verbatim Lab includes a built-in **Evaluation Suite** tab that seeds the 3-document technical sample corpus (`rag-architecture-guide.md`, `reranking-evaluation-notes.md`, `llm-grounding-policy.md`) and evaluates 5 gold-set Q/A pairs live:

| # | Gold Question | Expected Source | Ground-Truth Summary |
| :--- | :--- | :--- | :--- |
| **Q1** | What HNSW index parameters and embedding dimensionality are recommended for pgvector cosine retrieval? | `rag-architecture-guide.md` | 768-dim Matryoshka vectors with HNSW `m = 16`, `ef_construction = 64`, and `vector_cosine_ops`. |
| **Q2** | How does Maximal Marginal Relevance (MMR) reduce chunk redundancy, and what lambda value is recommended? | `rag-architecture-guide.md` | Balances query relevance against similarity to already-selected chunks; fetching 15–20 and selecting Top-8 with `lambda = 0.7`. |
| **Q3** | Why does two-stage retrieval combine a bi-encoder with a reranker instead of relying only on vector search? | `reranking-evaluation-notes.md` | Bi-encoders deliver high recall quickly but lose fine-grained token interaction; rerankers jointly score candidates to boost top-rank precision. |
| **Q4** | How does the ingestion pipeline prevent duplicate chunks when the same document is uploaded twice? | `llm-grounding-policy.md` | Computes a SHA-256 content hash with deterministic document ID upsert and replaces chunks atomically. |
| **Q5** | What was the Q3 2025 quarterly revenue of Stripe across European markets? | *None (Out of corpus)* | Graceful no-answer abstention (`grounded = false`, zero citations). |

### Precision, Recall, Faithfulness & Export Notes
- **Retrieval Recall@4 (Answerable Queries):** Evaluates whether the ground-truth source document lands inside the Top-4 reranked chunks passed to the answering LLM (target: `100%` across Q1–Q4).
- **Citation Precision:** Measures the fraction of inline citations (`[1]`, `[2]`) generated by the LLM that map back to the expected ground-truth source document.
- **Claim Faithfulness (NLI):** Computes mean sentence-level calibrated entailment probability (`gemini-decision-1`) across grounded answers to detect unsupported claims even when citations are formatted properly.
- **No-Answer Restraint (Q5):** Verifies that out-of-scope queries either short-circuit at the `0.28` reranker cutoff (saving LLM synthesis cost) or return `grounded = false` with zero fabricated citations.
- **Exportable Report:** Evaluators can download the complete timestamped evaluation results as a structured JSON artifact directly from the Evaluation Suite UI.

---

## Quick Start & Local Development

1. **Install dependencies:**
   ```bash
   npm install
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and supply your `GEMINI_API_KEY`. Firebase client settings live in `firebase-applet-config.json`.
3. **Enable Anonymous Auth in Firebase Console (one-time):**
   Open **Firebase Console → Authentication → Sign-in method → Anonymous** and toggle **Enable** so visitors land directly inside an isolated guest workspace with zero login friction.
4. **Run in development (Express + Vite on port 3000):**
   ```bash
   npm run dev
   ```
5. **Production build & Node start:**
   ```bash
   npm run build
   NODE_ENV=production npm start
   ```

## Deploying to Vercel (Recommended — Free Hobby Tier)

Verbatim Lab includes `vercel.json` and a self-contained pure Node.js 22 ESM Express handler (`api/index.js`) with zero relative imports or TypeScript runtime compilation so the Vite frontend deploys to Vercel's CDN while `/api/*` runs as a Serverless Function (`maxDuration: 60s`):

1. Push this repository to a public GitHub repo.
2. In **Vercel → Add New Project**, import your GitHub repository (Vercel auto-detects `vercel.json`, `buildCommand: npm run build`, and `outputDirectory: dist`).
3. Under **Project Settings → Environment Variables**, add:
   - `GEMINI_API_KEY` = your Google AI Studio Gemini API key
   - *(Optional, recommended for zero-downtime fallback)* `GROQ_API_KEY` = your Groq API key (automatically used for reranking, grounded synthesis, and claim verification with `llama-3.3-70b-versatile` whenever Gemini returns a temporary `503`/`429` spike)
4. Click **Deploy**.
5. *(For optional Google account linking)* Add your `*.vercel.app` domain under **Firebase Console → Authentication → Settings → Authorized domains**.

---

## Remarks (Trade-Offs, Limits & What I'd Do Next)

- **No-Credit-Card Hosted Vector Storage:** Using Firebase Cloud Firestore on the Spark free tier avoids mandatory cloud billing while providing persistent multi-device cloud storage, hybrid Dense + BM25 RRF retrieval, and live 2D PCA vector projection over 768-dim L2-normalized vectors. For very large corpora (10,000+ chunks), switching to Firestore native KNN vector indexes (`findNearest`) or a dedicated ANN index (Qdrant / pgvector HNSW) is the next scaling step.
- **Single-Call Rubric Reranker & Claim Verifier vs. Third-Party APIs:** Using `gemini-decision-1` for both rubric reranking and sentence-level entailment auditing avoids extra vendor API keys while delivering calibrated, zero-output-token probability scores in minimal latency.
- **PDF Extraction Scope:** Server-side PDF parsing uses `unpdf` in memory (5 MB cap) for selectable text PDFs; scanned image-only PDFs would require an OCR/multimodal pre-processing pass.
- **What I'd Do Next:**
  1. Stream grounded synthesis over Server-Sent Events (SSE) to reduce time-to-first-token on longer answers.
  2. Add per-document and date-range metadata filters directly in the query bar.
  3. Add multimodal OCR/table extraction for scanned PDFs and slide decks.
