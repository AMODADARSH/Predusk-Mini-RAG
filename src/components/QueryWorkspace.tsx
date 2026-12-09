import React, { useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Minus,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import { EmbeddingAtlas } from './EmbeddingAtlas.tsx';
import type {
  DocumentSummary,
  QueryHistoryItem,
  RAGQueryResponse,
  RetrievalMode,
} from '../shared/types.ts';

interface QueryWorkspaceProps {
  documents: DocumentSummary[];
  history: QueryHistoryItem[];
  onRunQuery: (params: {
    query: string;
    retrievalMode: RetrievalMode;
    hybridAlpha: number;
    topK: number;
    mmrLambda: number;
    rerankTopN: number;
    minRerankScore: number;
    verifyClaims: boolean;
  }) => Promise<RAGQueryResponse>;
  onSeedSample: () => Promise<void>;
  seedingSample: boolean;
  onNavigateToCorpus: () => void;
}

const SAMPLE_PROMPTS = [
  'What HNSW index parameters and embedding dimensionality are recommended for pgvector?',
  'How does MMR reduce redundancy and what lambda value is recommended?',
  'Why combine a bi-encoder retriever with a calibrated reranker?',
  'What was the Q3 2025 revenue of Stripe in European markets?',
];

export function QueryWorkspace({
  documents,
  history,
  onRunQuery,
  onSeedSample,
  seedingSample,
  onNavigateToCorpus,
}: QueryWorkspaceProps) {
  const [queryText, setQueryText] = useState('');
  const [showSettings, setShowSettings] = useState(false);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('hybrid');
  const [hybridAlpha, setHybridAlpha] = useState(0.65);
  const [verifyClaims, setVerifyClaims] = useState(true);
  const [topK, setTopK] = useState(8);
  const [mmrLambda, setMmrLambda] = useState(0.7);
  const [rerankTopN, setRerankTopN] = useState(4);
  const [minRerankScore, setMinRerankScore] = useState(0.28);

  const [isQuerying, setIsQuerying] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RAGQueryResponse | null>(null);
  const [activeTab, setActiveTab] = useState<'sources' | 'trace' | 'atlas'>('sources');
  const [showFaithfulness, setShowFaithfulness] = useState(true);
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [expandedChunks, setExpandedChunks] = useState<Record<number, boolean>>({});

  const sourceRefs = useRef<Record<number, HTMLDivElement | null>>({});

  const totalChunks = useMemo(
    () => documents.reduce((acc, doc) => acc + doc.chunkCount, 0),
    [documents]
  );

  const executeQuery = async (textToRun: string) => {
    const trimmed = textToRun.trim();
    if (!trimmed) return;
    setError(null);
    setIsQuerying(true);
    setHighlightedCitation(null);
    setExpandedChunks({});

    try {
      const data = await onRunQuery({
        query: trimmed,
        retrievalMode,
        hybridAlpha,
        topK,
        mmrLambda,
        rerankTopN,
        minRerankScore,
        verifyClaims,
      });
      setResult(data);
      setActiveTab('sources');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query execution failed.');
    } finally {
      setIsQuerying(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await executeQuery(queryText);
  };

  const handleCitationClick = (citationNumber: number) => {
    setActiveTab('sources');
    setHighlightedCitation(citationNumber);
    setExpandedChunks((prev) => ({ ...prev, [citationNumber]: true }));

    setTimeout(() => {
      const target = sourceRefs.current[citationNumber];
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }, 40);
  };

  const renderAnswerWithCitations = (text: string, validCitations: number[]) => {
    const validSet = new Set(validCitations);
    const parts = text.split(/(\[\d+\])/g);

    return parts.map((segment, index) => {
      const match = segment.match(/^\[(\d+)\]$/);
      if (match) {
        const num = Number(match[1]);
        if (validSet.has(num)) {
          return (
            <button
              key={`cit-${index}-${num}`}
              type="button"
              onClick={() => handleCitationClick(num)}
              className="inline-flex items-center justify-center mx-0.5 px-1.5 py-0.5 text-xs font-mono font-medium text-indigo-700 bg-indigo-50 hover:bg-indigo-100 border border-indigo-200 rounded transition-colors align-baseline cursor-pointer focus-visible:outline-2 focus-visible:outline-indigo-600"
              title={`Jump to source [${num}]`}
            >
              [{num}]
            </button>
          );
        }
      }
      return <React.Fragment key={`txt-${index}`}>{segment}</React.Fragment>;
    });
  };

  return (
    <div className="space-y-8">
      {/* Empty Corpus Onboarding Banner */}
      {documents.length === 0 && (
        <div className="p-6 bg-slate-50 border border-slate-200 rounded-xl flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              No documents indexed yet
            </h2>
            <p className="text-sm text-slate-600 mt-1 max-w-2xl">
              Load the 3-document RAG architecture sample corpus to start querying immediately, or
              add your own text, Markdown, or PDF files in Knowledge Corpus.
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={onNavigateToCorpus}
              className="px-4 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Upload Documents
            </button>
            <button
              type="button"
              onClick={onSeedSample}
              disabled={seedingSample}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              {seedingSample ? 'Indexing Sample Corpus...' : 'Load Sample Corpus'}
            </button>
          </div>
        </div>
      )}

      {/* Query Composer */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Ask Your Knowledge Corpus
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              {documents.length} {documents.length === 1 ? 'document' : 'documents'} · {totalChunks}{' '}
              {totalChunks === 1 ? 'vector chunk' : 'vector chunks'} indexed in Cloud Firestore
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowSettings((s) => !s)}
            className={`inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              showSettings
                ? 'bg-indigo-50 text-indigo-700 border-indigo-200'
                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Retrieval Settings
          </button>
        </div>

        {showSettings && (
          <div className="mb-5 p-4 bg-slate-50 border border-slate-200 rounded-lg space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200">
              <div>
                <div className="text-xs font-medium text-slate-700 mb-1.5">
                  First-Stage Retrieval Mode
                </div>
                <div className="inline-flex items-center p-1 bg-slate-200/70 rounded-lg">
                  <button
                    type="button"
                    onClick={() => setRetrievalMode('hybrid')}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                      retrievalMode === 'hybrid'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Hybrid (Dense + BM25 RRF)
                  </button>
                  <button
                    type="button"
                    onClick={() => setRetrievalMode('dense')}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                      retrievalMode === 'dense'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Dense Cosine Only
                  </button>
                </div>
              </div>

              <label className="inline-flex items-start gap-2.5 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={verifyClaims}
                  onChange={(e) => setVerifyClaims(e.target.checked)}
                  className="mt-0.5 rounded accent-indigo-600 cursor-pointer"
                />
                <span>
                  <span className="block text-xs font-medium text-slate-800">
                    Claim-Level Faithfulness Audit
                  </span>
                  <span className="block text-[11px] text-slate-500">
                    Verify each answer sentence via Gemini Decision 1 entailment
                  </span>
                </span>
              </label>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-5">
              <label className={`block ${retrievalMode === 'dense' ? 'opacity-45' : ''}`}>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">Dense Weight (α)</span>
                  <span className="font-mono text-slate-900 tabular-nums">
                    {hybridAlpha.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={0.95}
                  step={0.05}
                  disabled={retrievalMode === 'dense'}
                  value={hybridAlpha}
                  onChange={(e) => setHybridAlpha(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer disabled:cursor-not-allowed"
                />
                <span className="text-[11px] text-slate-500">
                  Dense vs BM25 RRF balance
                </span>
              </label>

              <label className="block">
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">MMR Top-K</span>
                  <span className="font-mono text-slate-900 tabular-nums">{topK}</span>
                </div>
                <input
                  type="range"
                  min={3}
                  max={12}
                  step={1}
                  value={topK}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    setTopK(val);
                    if (rerankTopN > val) setRerankTopN(val);
                  }}
                  className="w-full accent-indigo-600 cursor-pointer"
                />
                <span className="text-[11px] text-slate-500">
                  Diverse candidates to reranker
                </span>
              </label>

              <label className="block">
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">MMR Lambda (λ)</span>
                  <span className="font-mono text-slate-900 tabular-nums">
                    {mmrLambda.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={1.0}
                  step={0.05}
                  value={mmrLambda}
                  onChange={(e) => setMmrLambda(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer"
                />
                <span className="text-[11px] text-slate-500">
                  1.0 pure relevance · 0.5 diverse
                </span>
              </label>

              <label className="block">
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">Rerank Top-N</span>
                  <span className="font-mono text-slate-900 tabular-nums">{rerankTopN}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={topK}
                  step={1}
                  value={rerankTopN}
                  onChange={(e) => setRerankTopN(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer"
                />
                <span className="text-[11px] text-slate-500">
                  Max passages passed to LLM
                </span>
              </label>

              <label className="block">
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">Relevance Cutoff</span>
                  <span className="font-mono text-slate-900 tabular-nums">
                    {minRerankScore.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.75}
                  step={0.02}
                  value={minRerankScore}
                  onChange={(e) => setMinRerankScore(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer"
                />
                <span className="text-[11px] text-slate-500">
                  No-answer threshold
                </span>
              </label>
            </div>
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex flex-col sm:flex-row gap-3">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Ask a specific question grounded in your indexed documents..."
              className="w-full pl-10 pr-4 py-2.5 text-sm text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-600 focus:ring-2 focus:ring-indigo-600/15"
              disabled={isQuerying}
            />
          </div>
          <button
            type="submit"
            disabled={isQuerying || !queryText.trim()}
            className="px-5 py-2.5 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-600"
          >
            {isQuerying ? 'Running Pipeline...' : 'Run Query'}
          </button>
        </form>

        {/* Sample quick prompts */}
        <div className="mt-4 pt-4 border-t border-slate-100">
          <div className="text-xs text-slate-500 mb-2">Try a sample query:</div>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_PROMPTS.map((sample) => (
              <button
                key={sample}
                type="button"
                disabled={isQuerying}
                onClick={() => {
                  setQueryText(sample);
                  void executeQuery(sample);
                }}
                className="text-left text-xs text-slate-700 hover:text-indigo-700 bg-slate-50 hover:bg-indigo-50/70 border border-slate-200 hover:border-indigo-200 px-3 py-1.5 rounded-lg transition-colors cursor-pointer"
              >
                {sample}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Error Display */}
      {error && (
        <div
          role="alert"
          className="p-4 bg-red-50 border border-red-200 rounded-xl flex items-start gap-3 text-sm text-red-800"
        >
          <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" />
          <div>
            <p className="font-medium">Pipeline request failed</p>
            <p className="mt-0.5 text-red-700">{error}</p>
          </div>
        </div>
      )}

      {/* Loading Skeleton */}
      {isQuerying && (
        <div className="border border-slate-200 rounded-xl bg-white p-6 space-y-4">
          <div className="flex flex-wrap items-center gap-2.5 text-xs font-mono text-indigo-700">
            <span>1. Embed (768d)</span>
            <span className="text-slate-300">/</span>
            <span>
              2. {retrievalMode === 'hybrid' ? 'Hybrid RRF + MMR' : 'Dense Cosine + MMR'}
            </span>
            <span className="text-slate-300">/</span>
            <span>3. Decision 1 Rerank</span>
            <span className="text-slate-300">/</span>
            <span>4. Grounded Synthesis</span>
            {verifyClaims && (
              <>
                <span className="text-slate-300">/</span>
                <span>5. Claim Verification</span>
              </>
            )}
          </div>
          <div className="space-y-2.5 animate-pulse">
            <div className="h-4 bg-slate-100 rounded w-3/4" />
            <div className="h-4 bg-slate-100 rounded w-full" />
            <div className="h-4 bg-slate-100 rounded w-5/6" />
          </div>
        </div>
      )}

      {/* Query Result View */}
      {result && !isQuerying && (
        <div className="space-y-6">
          {/* Answer Card */}
          <section className="border border-slate-200 rounded-xl bg-white p-6">
            <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
              <div className="flex flex-wrap items-center gap-2 text-sm font-medium">
                {result.grounded ? (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                    <span className="text-slate-900">Grounded Answer</span>
                    <span className="text-slate-400">·</span>
                    <span className="text-xs text-slate-600 tabular-nums">
                      {result.citedIndices.length}{' '}
                      {result.citedIndices.length === 1 ? 'citation' : 'citations'}
                    </span>
                    {result.faithfulness && (
                      <>
                        <span className="text-slate-400">·</span>
                        <span className="text-xs font-mono text-emerald-700 tabular-nums">
                          {Math.round(result.faithfulness.overallScore * 100)}% claim faithfulness
                        </span>
                      </>
                    )}
                  </>
                ) : (
                  <>
                    <AlertCircle className="w-4 h-4 text-amber-600 shrink-0" />
                    <span className="text-amber-900">Insufficient Evidence (No-Answer)</span>
                  </>
                )}
              </div>

              <div className="text-xs font-mono text-slate-500 tabular-nums">
                {result.settingsUsed.retrievalMode === 'hybrid'
                  ? `Hybrid RRF α=${result.settingsUsed.hybridAlpha.toFixed(2)}`
                  : 'Dense Cosine'}{' '}
                · {result.settingsUsed.llmModel} · {result.timings.totalMs} ms
              </div>
            </div>

            <div className="mt-5 text-[15px] leading-[1.7] text-slate-800 max-w-[72ch] whitespace-pre-line">
              {renderAnswerWithCitations(result.answer, result.citedIndices)}
            </div>

            {!result.grounded && result.noAnswerReason && (
              <p className="mt-4 text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3.5 py-2.5 max-w-[72ch]">
                Reason: {result.noAnswerReason}
              </p>
            )}

            {/* Claim-Level Faithfulness Audit */}
            {result.faithfulness && result.faithfulness.claims.length > 0 && (
              <div className="mt-6 pt-5 border-t border-slate-100">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <ShieldCheck className="w-4 h-4 text-indigo-600 shrink-0" />
                    <span className="font-semibold text-slate-900">
                      Claim-Level Grounding Audit
                    </span>
                    <span className="text-slate-400">·</span>
                    <span className="font-mono text-slate-700 tabular-nums">
                      {result.faithfulness.verifiedCount} verified ·{' '}
                      {result.faithfulness.partialCount} partial ·{' '}
                      {result.faithfulness.unsupportedCount} unsupported
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowFaithfulness((prev) => !prev)}
                    className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-700 cursor-pointer"
                  >
                    {showFaithfulness ? (
                      <>
                        Hide claims <ChevronUp className="w-3.5 h-3.5" />
                      </>
                    ) : (
                      <>
                        Inspect {result.faithfulness.claims.length} claims{' '}
                        <ChevronDown className="w-3.5 h-3.5" />
                      </>
                    )}
                  </button>
                </div>

                {showFaithfulness && (
                  <div className="mt-3 divide-y divide-slate-100 border border-slate-200 rounded-lg bg-slate-50/50 px-4">
                    {result.faithfulness.claims.map((item) => (
                      <div
                        key={`claim-${item.index}`}
                        className="py-2.5 flex flex-col sm:flex-row sm:items-start justify-between gap-2.5 text-xs"
                      >
                        <div className="flex items-baseline gap-2.5 min-w-0">
                          <span className="font-mono text-slate-400 shrink-0 tabular-nums">
                            C{item.index}
                          </span>
                          <p className="text-slate-700 leading-relaxed">
                            {renderAnswerWithCitations(item.claim, result.citedIndices)}
                          </p>
                        </div>
                        <div className="pl-6 sm:pl-0 flex items-center gap-2.5 font-mono tabular-nums shrink-0">
                          <span className="text-slate-600">
                            P={Math.round(item.entailedProbability * 100)}%
                          </span>
                          <span className="text-slate-300">·</span>
                          <span
                            className={
                              item.verdict === 'verified'
                                ? 'font-medium text-emerald-700'
                                : item.verdict === 'partial'
                                  ? 'font-medium text-amber-700'
                                  : 'font-medium text-red-700'
                            }
                          >
                            {item.verdict === 'verified'
                              ? 'Verified'
                              : item.verdict === 'partial'
                                ? 'Partial'
                                : 'Unsupported'}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Request Timing & Token/Cost Estimate Telemetry */}
            <div className="mt-6 pt-5 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-4">
              <div>
                <div className="text-[11px] text-slate-500">Embed</div>
                <div className="text-sm font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {result.timings.embedMs} ms
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">
                  {result.settingsUsed.retrievalMode === 'hybrid' ? 'Hybrid + MMR' : 'Dense + MMR'}
                </div>
                <div className="text-sm font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {result.timings.retrieveAndMmrMs} ms
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Reranker</div>
                <div className="text-sm font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {result.timings.rerankMs} ms
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Synthesis</div>
                <div className="text-sm font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {result.timings.generateMs} ms
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Claim Verify</div>
                <div className="text-sm font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {result.timings.verifyMs} ms
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Total Latency</div>
                <div className="text-sm font-mono font-semibold text-indigo-700 tabular-nums mt-0.5">
                  {result.timings.totalMs} ms
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Est. Tokens</div>
                <div className="text-sm font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {result.usage.totalTokens.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Est. Cost</div>
                <div
                  className="text-sm font-mono font-medium text-slate-900 tabular-nums mt-0.5"
                  title={result.usage.pricingNote}
                >
                  ${result.usage.estimatedCostUsd.toFixed(5)}
                </div>
              </div>
            </div>
          </section>

          {/* Segmented View Switcher: Sources vs Retrieval-to-Rerank Trace vs 2D PCA Atlas */}
          <section className="border border-slate-200 rounded-xl bg-white p-6">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-slate-100">
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Evidence & Pipeline Inspection
                </h3>
                <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
                  {result.retrievedChunks.length} candidates retrieved (
                  {result.settingsUsed.retrievalMode === 'hybrid'
                    ? `Hybrid RRF α=${result.settingsUsed.hybridAlpha.toFixed(2)}`
                    : 'Dense Cosine'}
                  ) · {result.sources.length} passed rerank cutoff (
                  {result.settingsUsed.minRerankScore.toFixed(2)})
                </p>
              </div>

              <div className="inline-flex flex-wrap items-center p-1 bg-slate-100 rounded-lg self-start">
                <button
                  type="button"
                  onClick={() => setActiveTab('sources')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeTab === 'sources'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Citations & Sources ({result.sources.length})
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab('trace')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeTab === 'trace'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Retrieved vs. Reranked ({result.rerankedChunks.length})
                </button>
                {result.embeddingMap && (
                  <button
                    type="button"
                    onClick={() => setActiveTab('atlas')}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      activeTab === 'atlas'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Embedding Map (2D PCA)
                  </button>
                )}
              </div>
            </div>

            {activeTab === 'sources' ? (
              result.sources.length === 0 ? (
                <div className="py-8 text-center text-sm text-slate-500">
                  No chunks passed the rerank relevance threshold. Switch to{' '}
                  <button
                    type="button"
                    onClick={() => setActiveTab('trace')}
                    className="text-indigo-600 hover:text-indigo-700 font-medium underline underline-offset-2 cursor-pointer"
                  >
                    Retrieved vs. Reranked
                  </button>{' '}
                  to inspect the candidate scores that were filtered out.
                </div>
              ) : (
                <div className="mt-5 divide-y divide-slate-200">
                  {result.sources.map((src) => {
                    const isHighlighted = highlightedCitation === src.citationIndex;
                    const isExpanded = Boolean(expandedChunks[src.citationIndex]);
                    const previewText =
                      src.content.length > 360 && !isExpanded
                        ? `${src.content.slice(0, 360)}...`
                        : src.content;

                    return (
                      <div
                        key={src.chunkId}
                        ref={(el) => {
                          sourceRefs.current[src.citationIndex] = el;
                        }}
                        className={`py-4 first:pt-0 last:pb-0 transition-colors rounded-lg ${
                          isHighlighted ? 'bg-indigo-50/60 -mx-3 px-3' : ''
                        }`}
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="flex items-baseline gap-2.5 min-w-0">
                            <span className="font-mono text-xs font-semibold text-indigo-700 shrink-0">
                              [{src.citationIndex}]
                            </span>
                            <div className="min-w-0">
                              <div className="text-sm font-semibold text-slate-900">
                                {src.title}
                              </div>
                              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-slate-500 mt-0.5 tabular-nums">
                                <span className="font-mono text-slate-700">{src.source}</span>
                                <span aria-hidden="true">·</span>
                                <span>{src.section}</span>
                                <span aria-hidden="true">·</span>
                                <span>Chunk #{src.position + 1}</span>
                                <span aria-hidden="true">·</span>
                                <span>
                                  {src.citedInAnswer ? 'Cited in answer' : 'Context only'}
                                </span>
                              </div>
                            </div>
                          </div>

                          <div className="flex items-center gap-2.5 text-xs font-mono text-slate-600 tabular-nums shrink-0">
                            <span>Cos {src.cosineSimilarity.toFixed(3)}</span>
                            <span className="text-slate-300">·</span>
                            <span>BM25 {(src.bm25Score ?? 0).toFixed(2)}</span>
                            <span className="text-slate-300">·</span>
                            <span className="text-indigo-700 font-medium">
                              Rerank {src.rerankScore.toFixed(3)}
                            </span>
                          </div>
                        </div>

                        <p className="mt-2.5 pl-7 text-sm text-slate-700 leading-relaxed whitespace-pre-line">
                          {previewText}
                        </p>

                        {src.content.length > 360 && (
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedChunks((prev) => ({
                                ...prev,
                                [src.citationIndex]: !isExpanded,
                              }))
                            }
                            className="mt-2 ml-7 inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-700 cursor-pointer"
                          >
                            {isExpanded ? (
                              <>
                                Show less <ChevronUp className="w-3.5 h-3.5" />
                              </>
                            ) : (
                              <>
                                Show full chunk ({src.tokenCount} tokens){' '}
                                <ChevronDown className="w-3.5 h-3.5" />
                              </>
                            )}
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              )
            ) : activeTab === 'trace' ? (
              /* Retrieval -> Rerank Comparison Table */
              <div className="mt-5 overflow-x-auto">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                      <th className="py-2.5 pr-4 whitespace-nowrap">Rerank</th>
                      <th className="py-2.5 pr-4 whitespace-nowrap">Shift</th>
                      <th className="py-2.5 pr-4">Passage & Section</th>
                      <th className="py-2.5 px-2.5 text-right whitespace-nowrap">Cosine</th>
                      <th className="py-2.5 px-2.5 text-right whitespace-nowrap">BM25</th>
                      <th className="py-2.5 px-2.5 text-right whitespace-nowrap">MMR</th>
                      <th className="py-2.5 px-2.5 text-right whitespace-nowrap">Rerank</th>
                      <th className="py-2.5 pl-3 text-right whitespace-nowrap">Disposition</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {result.rerankedChunks.map((chunk) => (
                      <tr key={chunk.chunkId} className="hover:bg-slate-50/70 align-top">
                        <td className="py-3 pr-4 font-mono text-xs font-semibold text-slate-900 tabular-nums whitespace-nowrap">
                          #{chunk.rerankRank}
                          <span className="text-slate-400 font-normal">
                            {' '}
                            (MMR #{chunk.mmrRank})
                          </span>
                        </td>
                        <td className="py-3 pr-4 font-mono text-xs tabular-nums whitespace-nowrap">
                          {chunk.rankDelta > 0 ? (
                            <span className="inline-flex items-center gap-0.5 text-emerald-700">
                              <ArrowUp className="w-3.5 h-3.5" />+{chunk.rankDelta}
                            </span>
                          ) : chunk.rankDelta < 0 ? (
                            <span className="inline-flex items-center gap-0.5 text-amber-700">
                              <ArrowDown className="w-3.5 h-3.5" />
                              {chunk.rankDelta}
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-0.5 text-slate-400">
                              <Minus className="w-3.5 h-3.5" />0
                            </span>
                          )}
                        </td>
                        <td className="py-3 pr-4 max-w-md">
                          <div className="font-medium text-slate-900 text-xs">
                            {chunk.title} · <span className="text-slate-600">{chunk.section}</span>
                          </div>
                          <p className="text-xs text-slate-600 mt-1 line-clamp-2 leading-relaxed">
                            {chunk.content}
                          </p>
                        </td>
                        <td className="py-3 px-2.5 text-right font-mono text-xs text-slate-700 tabular-nums">
                          {chunk.cosineSimilarity.toFixed(3)}
                        </td>
                        <td className="py-3 px-2.5 text-right font-mono text-xs text-slate-700 tabular-nums">
                          {(chunk.bm25Score ?? 0).toFixed(2)}
                        </td>
                        <td className="py-3 px-2.5 text-right font-mono text-xs text-slate-700 tabular-nums">
                          {chunk.mmrScore.toFixed(3)}
                        </td>
                        <td className="py-3 px-2.5 text-right font-mono text-xs font-semibold text-indigo-700 tabular-nums">
                          {chunk.rerankScore.toFixed(3)}
                        </td>
                        <td className="py-3 pl-3 text-right text-xs whitespace-nowrap">
                          {chunk.selectedForContext ? (
                            <span className="font-medium text-emerald-700">
                              Kept [{chunk.citationIndex}]
                            </span>
                          ) : (
                            <span className="text-slate-400">Filtered</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              result.embeddingMap && (
                <EmbeddingAtlas
                  data={result.embeddingMap}
                  onJumpToCitation={handleCitationClick}
                />
              )
            )}
          </section>
        </div>
      )}

      {/* Recent Query History */}
      {history.length > 0 && (
        <section className="border border-slate-200 rounded-xl bg-white p-6">
          <div className="flex items-center gap-2 mb-4">
            <Clock className="w-4 h-4 text-slate-400" />
            <h3 className="text-sm font-semibold text-slate-900">Recent Queries</h3>
          </div>
          <div className="divide-y divide-slate-100">
            {history.slice(0, 6).map((item) => (
              <button
                key={item.id}
                type="button"
                disabled={isQuerying}
                onClick={() => {
                  setQueryText(item.query);
                  void executeQuery(item.query);
                }}
                className="w-full py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-left hover:bg-slate-50 -mx-2 px-2 rounded-lg transition-colors cursor-pointer"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <BookOpen className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  <span className="text-sm text-slate-800 truncate">{item.query}</span>
                </div>
                <div className="flex items-center gap-2 text-xs font-mono text-slate-500 tabular-nums shrink-0">
                  <span className={item.grounded ? 'text-emerald-700' : 'text-amber-700'}>
                    {item.grounded ? 'Grounded' : 'No-answer'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>{item.totalLatencyMs} ms</span>
                  <span aria-hidden="true">·</span>
                  <span>${item.estimatedCostUsd.toFixed(5)}</span>
                </div>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
