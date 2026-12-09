import React, { useCallback, useEffect, useState } from 'react';
import {
  BookMarked,
  ClipboardCheck,
  Database,
  LogOut,
  Menu,
  Search,
  X,
} from 'lucide-react';
import { AuthProvider, useAuth } from './context/AuthContext.tsx';
import { apiRequest } from './lib/api.ts';
import {
  deleteUserDocument,
  fetchAllUserVectorChunks,
  listDocumentChunks,
  listRecentQueryLogs,
  listUserDocuments,
  saveQueryLog,
  syncUserProfile,
  upsertPreparedDocument,
} from './lib/firestoreStore.ts';
import { projectVectorsTo2D, selectHybridAndMMR } from './lib/vectorMath.ts';
import { QueryWorkspace } from './components/QueryWorkspace.tsx';
import { CorpusWorkspace } from './components/CorpusWorkspace.tsx';
import { EvalWorkspace } from './components/EvalWorkspace.tsx';
import { ArchitectureSpec } from './components/ArchitectureSpec.tsx';
import { GOLD_EVAL_SET, SAMPLE_CORPUS_DOCUMENTS } from './shared/sampleCorpus.ts';
import type {
  DocumentChunkView,
  DocumentSummary,
  EmbedQueryResponse,
  EvalPairResult,
  EvalRunResponse,
  PreparedIngestPayload,
  QueryHistoryItem,
  RAGQueryResponse,
  RetrievalMode,
  StoredVectorChunk,
} from './shared/types.ts';

type WorkspaceView = 'query' | 'corpus' | 'eval' | 'spec';

const NAV_ITEMS: Array<{
  id: WorkspaceView;
  label: string;
  breadcrumb: string;
  icon: typeof Search;
}> = [
  { id: 'query', label: 'Query & Citations', breadcrumb: 'Query & Citations', icon: Search },
  { id: 'corpus', label: 'Knowledge Corpus', breadcrumb: 'Knowledge Corpus', icon: Database },
  { id: 'eval', label: 'Evaluation Suite', breadcrumb: '5-Q/A Evaluation', icon: ClipboardCheck },
  { id: 'spec', label: 'System Spec', breadcrumb: 'System Specification', icon: BookMarked },
];

function formatReadableError(err: unknown, fallback: string): string {
  if (!(err instanceof Error)) return fallback;
  try {
    const parsed = JSON.parse(err.message);
    if (typeof parsed?.error === 'string') {
      if (parsed.error.includes('Quota exceeded')) {
        return 'Firestore free-tier daily quota was reached. Quotas reset daily at midnight Pacific.';
      }
      if (parsed.error.includes('client is offline') || parsed.error.includes('unavailable')) {
        return 'Could not reach Cloud Firestore from your browser. If you have a VPN, proxy, or ad-blocker extension active, pause it for this site and click Retry.';
      }
      return parsed.error;
    }
  } catch {
    // Plain error message
  }
  return err.message || fallback;
}

class WorkspaceErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error) {
    return {
      hasError: true,
      message: formatReadableError(error, 'An unexpected error occurred.'),
    };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-white flex items-center justify-center p-6">
          <div className="max-w-md w-full border border-slate-200 rounded-xl p-6 space-y-3">
            <h1 className="text-base font-semibold text-slate-900">
              Something went wrong
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              {this.state.message}
            </p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 rounded-lg cursor-pointer"
            >
              Try again
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

function WorkspaceShell() {
  const {
    user,
    loading,
    isGuest,
    anonymousDisabled,
    authError,
    signInWithGoogle,
    startGuestSession,
    signOut,
    getToken,
  } = useAuth();
  const [activeView, setActiveView] = useState<WorkspaceView>('query');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [history, setHistory] = useState<QueryHistoryItem[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [seedingSample, setSeedingSample] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const refreshDocumentsAndHistory = useCallback(async () => {
    if (!user) return;
    setLoadingDocs(true);
    setGlobalError(null);
    try {
      const [docs, hist] = await Promise.all([
        listUserDocuments(user.uid),
        listRecentQueryLogs(user.uid),
      ]);
      setDocuments(docs);
      setHistory(hist);
    } catch (err) {
      setGlobalError(formatReadableError(err, 'Unable to load workspace data from Firestore.'));
    } finally {
      setLoadingDocs(false);
    }
  }, [user]);

  useEffect(() => {
    if (user) {
      void (async () => {
        try {
          await syncUserProfile(user.uid, user.email || '');
          await refreshDocumentsAndHistory();
        } catch (err) {
          setGlobalError(formatReadableError(err, 'Unable to initialize your Firestore workspace.'));
        }
      })();
    } else {
      setDocuments([]);
      setHistory([]);
    }
  }, [user, refreshDocumentsAndHistory]);

  const handleSeedSample = useCallback(async () => {
    if (!user) return;
    setSeedingSample(true);
    setGlobalError(null);
    try {
      const preparedRes = await apiRequest<{ documents: PreparedIngestPayload[] }>(
        '/api/rag/prepare-sample',
        getToken,
        { method: 'POST' }
      );
      for (const prepared of preparedRes.documents) {
        await upsertPreparedDocument(user.uid, prepared);
      }
      await refreshDocumentsAndHistory();
    } catch (err) {
      setGlobalError(formatReadableError(err, 'Failed to load sample corpus.'));
    } finally {
      setSeedingSample(false);
    }
  }, [user, getToken, refreshDocumentsAndHistory]);

  const handleIngestText = useCallback(
    async (payload: {
      title: string;
      source: string;
      text: string;
      chunkSize: number;
      chunkOverlap: number;
    }) => {
      if (!user) throw new Error('You must be signed in to index documents.');
      const startedAt = Date.now();
      const prepared = await apiRequest<PreparedIngestPayload>(
        '/api/rag/prepare-text',
        getToken,
        {
          method: 'POST',
          body: JSON.stringify(payload),
        }
      );
      const saved = await upsertPreparedDocument(user.uid, prepared);
      await refreshDocumentsAndHistory();
      return {
        document: saved.document,
        upsertedExisting: saved.upsertedExisting,
        ingestLatencyMs: Date.now() - startedAt,
      };
    },
    [user, getToken, refreshDocumentsAndHistory]
  );

  const handleUploadFile = useCallback(
    async (payload: {
      file: File;
      title: string;
      chunkSize: number;
      chunkOverlap: number;
    }) => {
      if (!user) throw new Error('You must be signed in to upload files.');
      const startedAt = Date.now();
      const formData = new FormData();
      formData.append('file', payload.file);
      if (payload.title) formData.append('title', payload.title);
      formData.append('chunkSize', String(payload.chunkSize));
      formData.append('chunkOverlap', String(payload.chunkOverlap));

      const prepared = await apiRequest<PreparedIngestPayload>(
        '/api/rag/prepare-file',
        getToken,
        {
          method: 'POST',
          body: formData,
        }
      );
      const saved = await upsertPreparedDocument(user.uid, prepared);
      await refreshDocumentsAndHistory();
      return {
        document: saved.document,
        upsertedExisting: saved.upsertedExisting,
        ingestLatencyMs: Date.now() - startedAt,
      };
    },
    [user, getToken, refreshDocumentsAndHistory]
  );

  const handleDeleteDocument = useCallback(
    async (documentId: string) => {
      if (!user) return;
      await deleteUserDocument(user.uid, documentId);
      await refreshDocumentsAndHistory();
    },
    [user, refreshDocumentsAndHistory]
  );

  const handleFetchChunks = useCallback(
    async (documentId: string): Promise<DocumentChunkView[]> => {
      if (!user) return [];
      return listDocumentChunks(user.uid, documentId);
    },
    [user]
  );

  const runRagWithOptionalChunks = useCallback(
    async (
      params: {
        query: string;
        retrievalMode: RetrievalMode;
        hybridAlpha: number;
        topK: number;
        mmrLambda: number;
        rerankTopN: number;
        minRerankScore: number;
        verifyClaims: boolean;
      },
      preloadedChunks?: StoredVectorChunk[]
    ): Promise<RAGQueryResponse> => {
      if (!user) throw new Error('You must be signed in to run a query.');

      // Stage 1: Embed query on server via Gemini Embedding 2
      const embedRes = await apiRequest<EmbedQueryResponse>(
        '/api/rag/embed-query',
        getToken,
        {
          method: 'POST',
          body: JSON.stringify({ query: params.query }),
        }
      );

      // Stage 2: Fetch vectors from Cloud Firestore + Hybrid Dense/BM25 RRF + MMR Top-K
      const retrieveStart = Date.now();
      const allChunks = preloadedChunks ?? (await fetchAllUserVectorChunks(user.uid));
      const { retrieved: mmrCandidates, cosineByChunkId, bm25ByChunkId } =
        selectHybridAndMMR({
          query: params.query,
          queryVector: embedRes.queryVector,
          allChunks,
          topK: params.topK,
          mmrLambda: params.mmrLambda,
          retrievalMode: params.retrievalMode,
          hybridAlpha: params.hybridAlpha,
        });
      const retrieveAndMmrMs = Date.now() - retrieveStart;

      if (mmrCandidates.length === 0) {
        return {
          query: params.query,
          answer:
            'Your knowledge corpus is currently empty. Paste text, upload a document, or load the sample corpus first before running a query.',
          grounded: false,
          noAnswerReason: 'No indexed chunks exist in your Firestore corpus yet.',
          citedIndices: [],
          sources: [],
          retrievedChunks: [],
          rerankedChunks: [],
          faithfulness: null,
          timings: {
            embedMs: embedRes.embedMs,
            retrieveAndMmrMs,
            rerankMs: 0,
            generateMs: 0,
            verifyMs: 0,
            totalMs: embedRes.embedMs + retrieveAndMmrMs,
          },
          usage: {
            embeddingTokens: embedRes.embeddingTokens,
            rerankInputTokens: 0,
            verifyInputTokens: 0,
            llmInputTokens: 0,
            llmOutputTokens: 0,
            totalTokens: embedRes.embeddingTokens,
            estimatedCostUsd: 0,
            pricingNote:
              'Rough estimate across Gemini Embedding 2, Decision 1 reranker/verifier, and Gemini 4 Hydrogen.',
          },
          settingsUsed: {
            retrievalMode: params.retrievalMode,
            hybridAlpha: params.hybridAlpha,
            topK: params.topK,
            mmrLambda: params.mmrLambda,
            rerankTopN: params.rerankTopN,
            minRerankScore: params.minRerankScore,
            embeddingModel: 'gemini-embedding-2',
            rerankModel: 'gemini-decision-1',
            llmModel: 'gemini-4-hydrogen',
          },
        };
      }

      // Stages 3, 4 & 5: Calibrated Reranker + Grounded Synthesis + Claim Verification
      const response = await apiRequest<RAGQueryResponse>(
        '/api/rag/rerank-and-answer',
        getToken,
        {
          method: 'POST',
          body: JSON.stringify({
            query: params.query,
            candidates: mmrCandidates,
            retrievalMode: params.retrievalMode,
            hybridAlpha: params.hybridAlpha,
            topK: params.topK,
            mmrLambda: params.mmrLambda,
            rerankTopN: params.rerankTopN,
            minRerankScore: params.minRerankScore,
            verifyClaims: params.verifyClaims,
            embedMs: embedRes.embedMs,
            retrieveAndMmrMs,
            embeddingTokens: embedRes.embeddingTokens,
          }),
        }
      );

      // Compute exact 2D PCA Semantic Embedding Map over stored 768d vectors + live query
      const embeddingMap = projectVectorsTo2D({
        query: params.query,
        queryVector: embedRes.queryVector,
        allChunks,
        rerankedChunks: response.rerankedChunks,
        cosineByChunkId,
        bm25ByChunkId,
      });

      const enrichedResponse: RAGQueryResponse = {
        ...response,
        embeddingMap,
      };

      // Persist query log non-fatally to Firestore
      saveQueryLog(user.uid, enrichedResponse)
        .then(() => listRecentQueryLogs(user.uid))
        .then((hist) => setHistory(hist))
        .catch(() => {});

      return enrichedResponse;
    },
    [user, getToken]
  );

  const handleRunQuery = useCallback(
    async (params: {
      query: string;
      retrievalMode: RetrievalMode;
      hybridAlpha: number;
      topK: number;
      mmrLambda: number;
      rerankTopN: number;
      minRerankScore: number;
      verifyClaims: boolean;
    }) => runRagWithOptionalChunks(params),
    [runRagWithOptionalChunks]
  );

  const handleRunEval = useCallback(async (): Promise<EvalRunResponse> => {
    if (!user) throw new Error('You must be signed in to run evaluation.');

    // Ensure all 3 gold-set reference documents exist in Firestore
    const existingDocs = await listUserDocuments(user.uid);
    const existingSources = new Set(existingDocs.map((d) => d.source));
    const missingSample = SAMPLE_CORPUS_DOCUMENTS.some(
      (s) => !existingSources.has(s.source)
    );

    if (missingSample) {
      const preparedRes = await apiRequest<{ documents: PreparedIngestPayload[] }>(
        '/api/rag/prepare-sample',
        getToken,
        { method: 'POST' }
      );
      for (const prepared of preparedRes.documents) {
        if (!existingSources.has(prepared.source)) {
          await upsertPreparedDocument(user.uid, prepared);
        }
      }
      await refreshDocumentsAndHistory();
    }

    // Read all chunks once for all 5 gold-set questions to stay quota-efficient
    const allChunks = await fetchAllUserVectorChunks(user.uid);
    const results: EvalPairResult[] = [];

    for (const pair of GOLD_EVAL_SET) {
      const response = await runRagWithOptionalChunks(
        {
          query: pair.question,
          retrievalMode: 'hybrid',
          hybridAlpha: 0.65,
          topK: 8,
          mmrLambda: 0.7,
          rerankTopN: 4,
          minRerankScore: 0.28,
          verifyClaims: true,
        },
        allChunks
      );

      const citedSourceObjs = response.sources.filter((s) => s.citedInAnswer);
      const citedSources = Array.from(new Set(citedSourceObjs.map((s) => s.source)));
      const topRerankScore = response.rerankedChunks[0]?.rerankScore ?? 0;
      const faithfulnessScore = response.faithfulness
        ? response.faithfulness.overallScore
        : null;

      if (pair.expectNoAnswer) {
        const passed = !response.grounded && response.citedIndices.length === 0;
        results.push({
          id: pair.id,
          question: pair.question,
          expectedAnswerSummary: pair.expectedAnswerSummary,
          expectedSource: null,
          expectNoAnswer: true,
          answer: response.answer,
          grounded: response.grounded,
          citedSources,
          retrievalHit: passed,
          citationPrecision: passed ? 1 : 0,
          keywordMatchRatio: passed ? 1 : 0,
          faithfulnessScore: null,
          passed,
          latencyMs: response.timings.totalMs,
          estimatedCostUsd: response.usage.estimatedCostUsd,
          topRerankScore,
        });
      } else {
        const retrievalHit = response.sources.some(
          (s) => s.source === pair.expectedSource
        );
        const matchingCitations = citedSourceObjs.filter(
          (s) => s.source === pair.expectedSource
        ).length;
        const citationPrecision =
          citedSourceObjs.length > 0
            ? Number((matchingCitations / citedSourceObjs.length).toFixed(2))
            : 0;

        const lowerAnswer = response.answer.toLowerCase();
        const matchedKeywords = pair.expectedKeywords.filter((kw) =>
          lowerAnswer.includes(kw.toLowerCase())
        ).length;
        const keywordMatchRatio =
          pair.expectedKeywords.length > 0
            ? Number((matchedKeywords / pair.expectedKeywords.length).toFixed(2))
            : 1;

        const passed =
          response.grounded &&
          retrievalHit &&
          citationPrecision >= 0.5 &&
          keywordMatchRatio >= 0.5;

        results.push({
          id: pair.id,
          question: pair.question,
          expectedAnswerSummary: pair.expectedAnswerSummary,
          expectedSource: pair.expectedSource,
          expectNoAnswer: false,
          answer: response.answer,
          grounded: response.grounded,
          citedSources,
          retrievalHit,
          citationPrecision,
          keywordMatchRatio,
          faithfulnessScore,
          passed,
          latencyMs: response.timings.totalMs,
          estimatedCostUsd: response.usage.estimatedCostUsd,
          topRerankScore,
        });
      }
    }

    const answerableResults = results.filter((r) => !r.expectNoAnswer);
    const noAnswerResults = results.filter((r) => r.expectNoAnswer);

    const passedPairs = results.filter((r) => r.passed).length;
    const retrievalRecall =
      answerableResults.length > 0
        ? answerableResults.filter((r) => r.retrievalHit).length /
          answerableResults.length
        : 0;
    const avgCitationPrecision =
      answerableResults.length > 0
        ? answerableResults.reduce((acc, r) => acc + r.citationPrecision, 0) /
          answerableResults.length
        : 0;
    const faithfulItems = answerableResults.filter(
      (r) => typeof r.faithfulnessScore === 'number'
    );
    const avgFaithfulness =
      faithfulItems.length > 0
        ? Number(
            (
              faithfulItems.reduce((acc, r) => acc + (r.faithfulnessScore ?? 0), 0) /
              faithfulItems.length
            ).toFixed(3)
          )
        : null;
    const noAnswerAccuracy =
      noAnswerResults.length > 0
        ? noAnswerResults.filter((r) => r.passed).length / noAnswerResults.length
        : 1;
    const avgLatencyMs = Math.round(
      results.reduce((acc, r) => acc + r.latencyMs, 0) / Math.max(1, results.length)
    );
    const totalEstimatedCostUsd = Number(
      results.reduce((acc, r) => acc + r.estimatedCostUsd, 0).toFixed(6)
    );

    const faithfulnessNote =
      avgFaithfulness !== null
        ? `, calibrated claim faithfulness averaged ${Math.round(avgFaithfulness * 100)}%`
        : '';

    const summaryNote = `Passed ${passedPairs}/${results.length} gold-set checks (${Math.round(
      (passedPairs / results.length) * 100
    )}% overall) using Hybrid Dense+BM25 RRF retrieval. Retrieval Recall@4 on answerable queries was ${Math.round(
      retrievalRecall * 100
    )}%, average citation precision reached ${Math.round(
      avgCitationPrecision * 100
    )}%${faithfulnessNote}, and out-of-corpus no-answer restraint was ${Math.round(
      noAnswerAccuracy * 100
    )}%.`;

    return {
      ranAt: new Date().toISOString(),
      corpusReady: true,
      totalPairs: results.length,
      passedPairs,
      passRate: Number((passedPairs / results.length).toFixed(2)),
      retrievalRecall: Number(retrievalRecall.toFixed(2)),
      avgCitationPrecision: Number(avgCitationPrecision.toFixed(2)),
      avgFaithfulness,
      noAnswerAccuracy: Number(noAnswerAccuracy.toFixed(2)),
      avgLatencyMs,
      totalEstimatedCostUsd,
      results,
      summaryNote,
    };
  }, [user, getToken, refreshDocumentsAndHistory, runRagWithOptionalChunks]);

  if (loading) {
    return (
      <div className="min-h-screen bg-white flex items-center justify-center">
        <div className="text-sm text-slate-500">Starting workspace session...</div>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="min-h-screen bg-slate-50/50 flex items-center justify-center p-6">
        <div className="max-w-md w-full bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h1 className="font-display text-lg font-bold tracking-tight text-slate-900">
              Verbatim Lab
            </h1>
            <p className="text-sm text-slate-600 mt-1 leading-relaxed">
              {authError ||
                'Continue with Google or start a guest session to access your isolated RAG workspace.'}
            </p>
          </div>

          {anonymousDisabled && (
            <p className="text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded-lg p-3 leading-relaxed">
              For instant zero-login access, enable <strong className="text-slate-900">Anonymous</strong>{' '}
              under <span className="font-mono text-slate-800">Firebase Console → Authentication → Sign-in method</span>.
            </p>
          )}

          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            <button
              type="button"
              onClick={() => void signInWithGoogle()}
              className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 rounded-lg transition-colors cursor-pointer"
            >
              Continue with Google
            </button>
            <button
              type="button"
              onClick={() => void startGuestSession()}
              className="px-4 py-2 text-sm font-medium text-slate-700 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg transition-colors cursor-pointer"
            >
              Retry Guest Session
            </button>
          </div>
        </div>
      </div>
    );
  }

  const currentNav = NAV_ITEMS.find((n) => n.id === activeView) ?? NAV_ITEMS[0];
  const totalChunks = documents.reduce((acc, d) => acc + d.chunkCount, 0);

  return (
    <div className="min-h-screen bg-white text-slate-900 flex">
      {/* Desktop Left Sidebar */}
      <aside className="hidden lg:flex lg:flex-col w-64 shrink-0 border-r border-slate-200 bg-slate-50/70">
        <div className="h-16 px-6 border-b border-slate-200 flex items-center">
          <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
            Verbatim Lab
          </span>
        </div>

        <nav className="flex-1 p-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveView(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors text-left cursor-pointer whitespace-nowrap ${
                  isActive
                    ? 'bg-indigo-50 text-indigo-700'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/80'
                }`}
              >
                <Icon
                  className={`w-4 h-4 shrink-0 ${
                    isActive ? 'text-indigo-600' : 'text-slate-400'
                  }`}
                />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-5 border-t border-slate-200 text-xs text-slate-500 space-y-1.5">
          <div className="font-medium text-slate-700">Corpus Summary</div>
          <div className="font-mono tabular-nums">
            {documents.length} {documents.length === 1 ? 'doc' : 'docs'} · {totalChunks}{' '}
            {totalChunks === 1 ? 'chunk' : 'chunks'}
          </div>
          <div className="text-[11px] text-slate-400">768d Firestore vector store</div>
        </div>
      </aside>

      {/* Mobile Slide-Over Sidebar */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/30"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative z-50 w-64 bg-white border-r border-slate-200 flex flex-col">
            <div className="h-16 px-5 border-b border-slate-200 flex items-center justify-between">
              <span className="font-display text-base font-bold text-slate-900">
                Verbatim Lab
              </span>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                className="p-1.5 text-slate-500 hover:text-slate-900"
                aria-label="Close navigation"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activeView === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveView(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-lg text-left ${
                      isActive
                        ? 'bg-indigo-50 text-indigo-700'
                        : 'text-slate-600 hover:bg-slate-100'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-16 px-6 lg:px-8 border-b border-slate-200 bg-white flex items-center justify-between gap-6 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="text-slate-400 hidden sm:inline">Workspace</span>
              <span className="text-slate-300 hidden sm:inline">/</span>
              <h1 className="font-display font-semibold text-slate-900 truncate">
                {currentNav.breadcrumb}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {isGuest ? (
              <>
                <span className="hidden sm:inline text-xs font-mono text-slate-500">
                  Guest workspace
                </span>
                <button
                  type="button"
                  onClick={() => void signInWithGoogle()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 hover:text-slate-900 bg-white hover:bg-slate-50 border border-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Save with Google
                </button>
              </>
            ) : (
              <>
                <span className="hidden md:inline text-xs text-slate-500 truncate max-w-[220px]">
                  {user.email}
                </span>
                <button
                  type="button"
                  onClick={() => void signOut()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 hover:text-slate-900 bg-white hover:bg-slate-50 border border-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  Sign out
                </button>
              </>
            )}
          </div>
        </header>

        <main className="flex-1 bg-slate-50/40 px-6 lg:px-8 py-8">
          <div className="max-w-5xl mx-auto">
            {globalError && (
              <div
                role="alert"
                className="mb-6 p-4 bg-red-50 border border-red-200 rounded-xl flex items-center justify-between gap-4 text-sm text-red-800"
              >
                <span>{globalError}</span>
                <button
                  type="button"
                  onClick={() => void refreshDocumentsAndHistory()}
                  className="text-xs font-medium text-red-700 underline underline-offset-2 shrink-0 cursor-pointer"
                >
                  Retry
                </button>
              </div>
            )}

            {activeView === 'query' && (
              <QueryWorkspace
                documents={documents}
                history={history}
                onRunQuery={handleRunQuery}
                onSeedSample={handleSeedSample}
                seedingSample={seedingSample}
                onNavigateToCorpus={() => setActiveView('corpus')}
              />
            )}

            {activeView === 'corpus' && (
              <CorpusWorkspace
                documents={documents}
                loadingDocs={loadingDocs}
                seedingSample={seedingSample}
                onIngestText={handleIngestText}
                onUploadFile={handleUploadFile}
                onSeedSample={handleSeedSample}
                onDeleteDocument={handleDeleteDocument}
                onFetchChunks={handleFetchChunks}
              />
            )}

            {activeView === 'eval' && <EvalWorkspace onRunEval={handleRunEval} />}

            {activeView === 'spec' && <ArchitectureSpec />}
          </div>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <WorkspaceErrorBoundary>
      <AuthProvider>
        <WorkspaceShell />
      </AuthProvider>
    </WorkspaceErrorBoundary>
  );
}
