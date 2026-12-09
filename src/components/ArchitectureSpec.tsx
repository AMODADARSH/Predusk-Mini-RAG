export function ArchitectureSpec() {
  return (
    <div className="space-y-8">
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <h2 className="text-lg font-semibold text-slate-900">
          System Architecture & Vector Store Specification
        </h2>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl leading-relaxed">
          Reference specification for the hosted{' '}
          <span className="font-mono text-slate-800">Cloud Firestore</span> (Spark free tier)
          vector store, Hybrid Dense + BM25 Reciprocal Rank Fusion retriever, calibrated reranker,
          sentence-level claim faithfulness verifier, and live 2D PCA embedding atlas.
        </p>

        <pre className="mt-5 p-4 bg-slate-50 border border-slate-200 rounded-lg text-xs font-mono text-slate-800 overflow-x-auto leading-relaxed">
{`User Query / Document Upload (React Client + Firebase Auth)
         │
         ├──▶ Cloud Firestore (Spark Free Tier, Strict Owner Rules)
         │     · users/{uid}/documents/{sha256}
         │     · users/{uid}/chunks/{sha256}_{pos}  (768d L2 vector + metadata)
         │     · users/{uid}/queryLogs/{logId}
         │
         ├──▶ Client-Side Retrieval & Vector Geometry (src/lib/vectorMath.ts)
         │     · Hybrid Dense Cosine + Okapi BM25 (k1=1.5, b=0.75) via RRF (α=0.65)
         │     · Maximal Marginal Relevance diversification (λ=0.70, Top-8)
         │     · Exact Power-Iteration 2D PCA projection over 768d vectors + query
         │
         └──▶ Express API (/api/rag/*, Firebase ID Token Verified)
               1. Parse (.txt / .md / .pdf / text) & chunk (900t, 15% overlap)
               2. Embed chunks & queries via Gemini Embedding 2 (768d L2)
               3. Gemini Decision 1 calibrated rubric reranker (cutoff 0.28)
               4. Gemini 4 Hydrogen grounded synthesis ([1], [2] + no-answer)
               5. Gemini Decision 1 claim-level NLI faithfulness audit (noul)`}
        </pre>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="border border-slate-200 rounded-xl bg-white p-6">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            Cloud Vector Database & Schema Details
          </h3>
          <dl className="divide-y divide-slate-200 text-sm">
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Cloud Vector Store</dt>
              <dd className="font-mono text-slate-900 text-right">
                Firebase Cloud Firestore (Spark free tier)
              </dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Collections</dt>
              <dd className="font-mono text-slate-900 text-right">
                users/&#123;uid&#125;/documents &amp; /chunks
              </dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Dimensionality & Metric</dt>
              <dd className="font-mono text-slate-900 tabular-nums text-right">
                768d L2 · Hybrid Cosine + BM25 RRF + MMR
              </dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Upsert Strategy</dt>
              <dd className="font-mono text-slate-900 text-right">
                SHA-256 doc ID + atomic batch chunk replace
              </dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Security Isolation</dt>
              <dd className="font-mono text-slate-900 text-right">
                Isolated guest/Google UID rules + API rate limit
              </dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Stored Citation Metadata</dt>
              <dd className="font-mono text-slate-900 text-right">
                source, title, section, position, charStart, charEnd
              </dd>
            </div>
          </dl>
        </section>

        <section className="border border-slate-200 rounded-xl bg-white p-6">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            Models, Chunking & Verification Parameters
          </h3>
          <dl className="divide-y divide-slate-200 text-sm">
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Embedding Model</dt>
              <dd className="font-mono text-slate-900">gemini-embedding-2</dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Reranker & Claim Verifier</dt>
              <dd className="font-mono text-slate-900">gemini-decision-1 (v1beta)</dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Answering LLM</dt>
              <dd className="font-mono text-slate-900">gemini-4-hydrogen</dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Default Chunking</dt>
              <dd className="font-mono text-slate-900 tabular-nums">
                900 tokens · 15% overlap (~135 tokens)
              </dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Hybrid Retriever + MMR</dt>
              <dd className="font-mono text-slate-900 tabular-nums">
                RRF (α = 0.65, k = 60) → MMR Top-8 (λ = 0.70)
              </dd>
            </div>
            <div className="py-3 flex justify-between gap-4">
              <dt className="text-slate-500">Reranker & Audit Cutoffs</dt>
              <dd className="font-mono text-slate-900 tabular-nums">
                Top-4 · rerank ≥ 0.28 · entailment ≥ 0.70
              </dd>
            </div>
          </dl>
        </section>
      </div>

      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <h3 className="text-base font-semibold text-slate-900 mb-3">
          Engineering Remarks, Trade-Offs & Next Steps
        </h3>
        <div className="space-y-3 text-sm text-slate-600 leading-relaxed max-w-4xl">
          <p>
            <strong className="text-slate-900 font-medium">
              Hybrid Dense + BM25 Reciprocal Rank Fusion:
            </strong>{' '}
            Dense bi-encoder embeddings capture conceptual paraphrases, while Okapi BM25
            (<span className="font-mono text-slate-800">k1=1.5, b=0.75</span>) preserves exact
            matches for technical identifiers like{' '}
            <span className="font-mono text-slate-800">ef_construction</span>,{' '}
            <span className="font-mono text-slate-800">SHA-256</span>, or version strings. Users
            can toggle Hybrid RRF vs. Dense Only live and inspect both signals side-by-side.
          </p>
          <p>
            <strong className="text-slate-900 font-medium">
              Zero-Output-Token Claim-Level Faithfulness Audit:
            </strong>{' '}
            Beyond inline citation formatting, every answer sentence is audited in a single batched{' '}
            <span className="font-mono text-slate-800">gemini-decision-1</span> entailment pass
            (<span className="font-mono text-slate-800">noul</span>), surfacing calibrated
            entailment probabilities (<span className="font-mono text-slate-800">P(entailed)</span>)
            to catch subtle hallucinations before users trust a claim.
          </p>
          <p>
            <strong className="text-slate-900 font-medium">
              Cloud Firestore Spark Free Tier & Live 2D PCA Atlas:
            </strong>{' '}
            Storing 768d L2-normalized vectors in per-user Cloud Firestore collections eliminates
            mandatory billing while enabling exact Power-Iteration PCA projection over the entire
            corpus in under 10ms. For 100k+ chunks, Firestore native KNN vector indexes (
            <span className="font-mono text-slate-800">findNearest</span>) or an ANN index (Qdrant
            / pgvector HNSW) would replace bounded collection reads.
          </p>
          <p>
            <strong className="text-slate-900 font-medium">What to build next:</strong> Add SSE
            token streaming for long grounded answers, document-level metadata filters on the query
            bar, and OCR ingestion for scanned image-only PDFs.
          </p>
        </div>
      </section>
    </div>
  );
}
