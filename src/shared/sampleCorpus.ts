import type { EvalPairDefinition } from './types.ts';

export interface SampleDocumentDefinition {
  title: string;
  source: string;
  content: string;
}

export const SAMPLE_CORPUS_DOCUMENTS: SampleDocumentDefinition[] = [
  {
    title: 'Production RAG Architecture & Vector Indexing Handbook',
    source: 'rag-architecture-guide.md',
    content: `# Production RAG Architecture & Vector Indexing Handbook

## 1. Vector Database & HNSW Index Configuration
When hosting a Retrieval-Augmented Generation (RAG) knowledge base on PostgreSQL with the pgvector extension, selecting the right vector index and embedding dimensionality is essential for low-latency semantic search. Because pgvector's standard vector HNSW index supports up to 2,000 dimensions, truncating Matryoshka embeddings from Gemini Embedding 2 down to 768 dimensions provides an ideal balance of recall fidelity, memory efficiency, and fast approximate nearest-neighbor lookup.

For cosine similarity retrieval, create an HNSW index using the vector_cosine_ops operator class. The recommended baseline HNSW construction parameters are m = 16 maximum bi-directional links per node and ef_construction = 64 candidate list size during graph build. Compared to IVFFlat, HNSW requires no separate training step, handles incremental upserts cleanly, and maintains sub-20ms query latency even as document chunks scale into the tens of thousands.

## 2. Semantic Chunking & Overlap Strategy
Raw documents should be segmented before embedding so each vector captures a focused topic rather than diluted multi-topic prose. A widely effective chunking window targets 800 to 1,200 tokens per chunk (with 900 tokens as a strong default) paired with 10% to 15% token overlap between consecutive chunks.

Overlap prevents critical facts that sit near paragraph boundaries from losing surrounding context during retrieval. Chunkers should split along natural structural boundaries first—markdown headings, blank-line paragraph breaks, and sentence endings—before falling back to character windows. Every stored chunk must preserve citation metadata including source filename, document title, nearest section heading, 0-based position index, and character offsets.

## 3. Maximal Marginal Relevance (MMR) Retrieval
Pure top-k cosine similarity often returns three or four overlapping chunks from the exact same paragraph, crowding out complementary evidence from other sections. Maximal Marginal Relevance (MMR) addresses this redundancy by iteratively selecting chunks that maximize:

MMR(d) = lambda * Sim(query, d) - (1 - lambda) * max_{s in Selected} Sim(d, s)

In production RAG pipelines, fetching 15 to 20 initial nearest neighbors from pgvector and rerunning MMR with lambda = 0.7 to select the top 8 diverse candidates consistently improves multi-hop coverage without sacrificing topical precision.`,
  },
  {
    title: 'Two-Stage Retrieval, Calibrated Reranking & Offline Evaluation',
    source: 'reranking-evaluation-notes.md',
    content: `# Two-Stage Retrieval, Calibrated Reranking & Offline Evaluation

## 1. Why Pair a Bi-Encoder Retriever with a Reranker
Vector databases rely on bi-encoder embeddings, which compress the query and each document chunk into separate fixed-length vectors independently. Bi-encoders excel at high-recall candidate generation across millions of chunks in milliseconds, but compressing text into a single vector loses fine-grained token-to-token interaction between the question and candidate evidence.

A two-stage pipeline solves this trade-off by running fast bi-encoder retrieval (plus MMR diversification) first, and then passing the top 6 to 10 candidate chunks to a relevance reranker that evaluates each query-chunk pair jointly. Joint cross-attention or calibrated rubric scoring sharply boosts precision at the top ranks (Top-3 / Top-4), demoting lexically similar distractors before the LLM ever sees the context window.

## 2. Calibrated Rubric Scoring & Cutoff Thresholds
Unlike unconstrained LLM prompting that emits noisy free-text scores, a calibrated rubric reranker scores every candidate chunk against a 5-point ordered relevance scale—from 0 (completely irrelevant) to 4 (directly answers the query with concrete facts)—producing a probability-weighted expected score normalized to [0.00, 1.00].

Applying a strict minimum relevance cutoff (such as 0.28 normalized score) before synthesis acts as an automatic circuit breaker against hallucination. If zero chunks pass the cutoff, the pipeline short-circuits into a graceful no-answer state without invoking the synthesis LLM at all.

## 3. Offline Evaluation Metrics for Mini RAG
Even a compact 5-question gold evaluation set provides meaningful quality telemetry when it tests both answerable factual lookups and out-of-scope negative queries. Three core metrics anchor evaluation:
- Retrieval Recall@K: The percentage of answerable gold questions where the ground-truth source document appears in the reranked context passed to the LLM.
- Citation Precision: The fraction of inline citations ([1], [2]) generated by the LLM that map back to valid, ground-truth supporting sources.
- No-Answer Accuracy: Whether the system cleanly abstains without fabricating facts or citations when asked a question absent from the indexed corpus.`,
  },
  {
    title: 'Citation Grounding, Cost Estimation & Operational Guardrails',
    source: 'llm-grounding-policy.md',
    content: `# Citation Grounding, Cost Estimation & Operational Guardrails

## 1. Grounded Synthesis with Inline Citations
To make every generated statement auditable, the answering LLM receives reranked context passages prefixed with sequential bracketed identifiers ([1], [2], [3], [4]) alongside their document title and section heading. The system instruction enforces strict closed-book grounding: every factual claim must attach an inline citation like [1] or [1][2], and claims unsupported by the snippets are forbidden.

When the provided context cannot substantiate an answer, the model must return grounded = false with an empty citation list and explicitly inform the user that the indexed documents lack sufficient evidence.

## 2. Idempotent Upserts & Content-Hash Deduplication
Re-uploading or re-pasting the same document during iterative testing can pollute a vector index with duplicate chunks, skewing similarity rankings and wasting embedding quota. To guarantee idempotent ingestion, the backend computes a SHA-256 content hash over the normalized document text and enforces a composite unique constraint on (user_id, content_hash).

When an identical document hash is submitted again, the upsert strategy updates the existing document record in place and atomically replaces its chunk rows inside a database transaction—allowing users to tune chunk size or overlap cleanly without creating duplicate vectors.

## 3. Request Telemetry, Latency Budgeting & Security Boundaries
Transparent operational telemetry helps engineers spot bottlenecks immediately. Each query tracks four distinct wall-clock timings—query embedding, pgvector retrieval with MMR, reranking, and LLM synthesis—alongside approximate token counts and rough USD cost estimates.

All model API keys and database credentials must remain strictly server-side behind authenticated API routes. Never expose GEMINI_API_KEY or database passwords in browser bundles, and always parameterize vector and relational queries to isolate each user's corpus safely.`,
  },
];

export const GOLD_EVAL_SET: EvalPairDefinition[] = [
  {
    id: 'eval-1',
    question:
      'What HNSW index parameters and embedding dimensionality are recommended for pgvector cosine retrieval?',
    expectedAnswerSummary:
      '768-dimensional Matryoshka embeddings from Gemini Embedding 2 with HNSW parameters m = 16, ef_construction = 64, and vector_cosine_ops.',
    expectedSource: 'rag-architecture-guide.md',
    expectedKeywords: ['768', '16', '64', 'HNSW'],
    expectNoAnswer: false,
  },
  {
    id: 'eval-2',
    question:
      'How does Maximal Marginal Relevance (MMR) reduce chunk redundancy, and what lambda value is recommended?',
    expectedAnswerSummary:
      'MMR balances query similarity against redundancy with already-selected chunks; fetching 15–20 candidates and selecting top 8 with lambda = 0.7 is recommended.',
    expectedSource: 'rag-architecture-guide.md',
    expectedKeywords: ['0.7', 'relevance', 'diversity', 'MMR'],
    expectNoAnswer: false,
  },
  {
    id: 'eval-3',
    question:
      'Why does two-stage retrieval combine a bi-encoder with a reranker instead of relying only on vector search?',
    expectedAnswerSummary:
      'Bi-encoders give fast high-recall retrieval but lose fine-grained query-chunk token interaction; rerankers jointly score top candidates to boost top-rank precision and demote distractors.',
    expectedSource: 'reranking-evaluation-notes.md',
    expectedKeywords: ['bi-encoder', 'recall', 'precision', 'reranker'],
    expectNoAnswer: false,
  },
  {
    id: 'eval-4',
    question:
      'How does the ingestion pipeline prevent duplicate chunks when the same document is uploaded twice?',
    expectedAnswerSummary:
      'It computes a SHA-256 content hash over normalized text with a unique constraint on (user_id, content_hash), upserting the document and replacing its chunks atomically.',
    expectedSource: 'llm-grounding-policy.md',
    expectedKeywords: ['SHA-256', 'hash', 'upsert', 'duplicate'],
    expectNoAnswer: false,
  },
  {
    id: 'eval-5',
    question:
      'What was the Q3 2025 quarterly revenue of Stripe across European markets?',
    expectedAnswerSummary:
      'Graceful no-answer: the indexed corpus contains no financial or revenue information about Stripe.',
    expectedSource: null,
    expectedKeywords: [],
    expectNoAnswer: true,
  },
];
