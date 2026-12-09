import { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Play,
  XCircle,
} from 'lucide-react';
import { GOLD_EVAL_SET } from '../shared/sampleCorpus.ts';
import type { EvalRunResponse } from '../shared/types.ts';

interface EvalWorkspaceProps {
  onRunEval: () => Promise<EvalRunResponse>;
}

export function EvalWorkspace({ onRunEval }: EvalWorkspaceProps) {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [evalResult, setEvalResult] = useState<EvalRunResponse | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const data = await onRunEval();
      setEvalResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Evaluation run failed.');
    } finally {
      setRunning(false);
    }
  };

  const handleExportJson = () => {
    if (!evalResult) return;
    const blob = new Blob([JSON.stringify(evalResult, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `verbatim-lab-eval-${evalResult.ranAt.slice(0, 10)}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8">
      {/* Header & Action */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="max-w-2xl">
            <h2 className="text-lg font-semibold text-slate-900">
              5-Question Gold-Set Evaluation Harness
            </h2>
            <p className="text-sm text-slate-600 mt-1 leading-relaxed">
              Executes 5 gold Q/A pairs live through the full{' '}
              <span className="font-mono text-slate-800 text-[0.92em]">
                Hybrid Dense+BM25 RRF → MMR → Decision 1 Rerank → Gemini 4 Hydrogen → Claim Audit
              </span>{' '}
              pipeline—including 4 factual lookups and 1 deliberate out-of-corpus negative query.
              Missing sample documents are automatically indexed before running.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5 self-start md:self-center shrink-0">
            {evalResult && !running && (
              <button
                type="button"
                onClick={handleExportJson}
                className="inline-flex items-center gap-1.5 px-3.5 py-2.5 text-sm font-medium text-slate-700 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-4 h-4" />
                Export JSON
              </button>
            )}
            <button
              type="button"
              onClick={handleRun}
              disabled={running}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-4 h-4" />
              {running ? 'Running 5 Live Queries...' : 'Run 5-Q/A Evaluation'}
            </button>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-5 p-4 bg-red-50 border border-red-200 rounded-lg flex items-start gap-2.5 text-sm text-red-800"
          >
            <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" />
            <span>{error}</span>
          </div>
        )}

        {running && (
          <div className="mt-5 pt-5 border-t border-slate-100 space-y-3">
            <p className="text-xs font-mono text-indigo-700">
              Running live retrieval, reranking, and citation verification across all 5 gold-set
              queries...
            </p>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 animate-pulse">
              {GOLD_EVAL_SET.map((g) => (
                <div key={g.id} className="h-14 bg-slate-100 rounded-lg" />
              ))}
            </div>
          </div>
        )}

        {/* Aggregate Metrics Strip */}
        {evalResult && !running && (
          <div className="mt-6 pt-6 border-t border-slate-100 space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-5">
              <div>
                <div className="text-xs text-slate-500">Overall Pass Rate</div>
                <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
                  {evalResult.passedPairs}/{evalResult.totalPairs}
                </div>
                <div className="text-xs text-slate-500 tabular-nums">
                  {Math.round(evalResult.passRate * 100)}% passed
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Retrieval Recall@4</div>
                <div className="text-2xl font-mono font-semibold text-indigo-700 tabular-nums mt-1">
                  {Math.round(evalResult.retrievalRecall * 100)}%
                </div>
                <div className="text-xs text-slate-500">Answerable pairs</div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Citation Precision</div>
                <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
                  {Math.round(evalResult.avgCitationPrecision * 100)}%
                </div>
                <div className="text-xs text-slate-500">Source match rate</div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Claim Faithfulness</div>
                <div className="text-2xl font-mono font-semibold text-emerald-700 tabular-nums mt-1">
                  {evalResult.avgFaithfulness !== null
                    ? `${Math.round(evalResult.avgFaithfulness * 100)}%`
                    : '—'}
                </div>
                <div className="text-xs text-slate-500">NLI entailment</div>
              </div>

              <div>
                <div className="text-xs text-slate-500">No-Answer Restraint</div>
                <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
                  {Math.round(evalResult.noAnswerAccuracy * 100)}%
                </div>
                <div className="text-xs text-slate-500">Out-of-corpus check</div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Avg Latency</div>
                <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
                  {evalResult.avgLatencyMs} ms
                </div>
                <div className="text-xs text-slate-500">End-to-end</div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Total Est. Cost</div>
                <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
                  ${evalResult.totalEstimatedCostUsd.toFixed(4)}
                </div>
                <div className="text-xs text-slate-500">All 5 queries</div>
              </div>
            </div>

            <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-700 leading-relaxed">
              <span className="font-semibold text-slate-900">Evaluation Note: </span>
              {evalResult.summaryNote}
            </div>
          </div>
        )}
      </section>

      {/* Gold-Set Table */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <div className="pb-4 border-b border-slate-100">
          <h3 className="text-base font-semibold text-slate-900">
            Gold-Set Q/A Pairs ({GOLD_EVAL_SET.length})
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Click any row after running evaluation to inspect the generated answer, cited sources,
            and reranker score.
          </p>
        </div>

        <div className="mt-4 divide-y divide-slate-200">
          {GOLD_EVAL_SET.map((pair, idx) => {
            const live = evalResult?.results.find((r) => r.id === pair.id);
            const isExpanded = expandedId === pair.id;

            return (
              <div key={pair.id} className="py-4 first:pt-0 last:pb-0">
                <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-baseline gap-2.5">
                      <span className="font-mono text-xs text-slate-400 shrink-0 tabular-nums">
                        Q{idx + 1}
                      </span>
                      <div className="text-sm font-medium text-slate-900">{pair.question}</div>
                    </div>

                    <div className="pl-7 mt-1 text-xs text-slate-500 flex flex-wrap items-center gap-x-2 gap-y-0.5">
                      <span>
                        Expected:{' '}
                        <span className="font-mono text-slate-700">
                          {pair.expectedSource ?? 'No-Answer (Out of corpus)'}
                        </span>
                      </span>
                      {live && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono tabular-nums">
                            Top rerank {live.topRerankScore.toFixed(3)}
                          </span>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono tabular-nums">
                            Citation precision {Math.round(live.citationPrecision * 100)}%
                          </span>
                          {live.faithfulnessScore !== null && (
                            <>
                              <span aria-hidden="true">·</span>
                              <span className="font-mono text-emerald-700 tabular-nums">
                                Faithfulness {Math.round(live.faithfulnessScore * 100)}%
                              </span>
                            </>
                          )}
                          <span aria-hidden="true">·</span>
                          <span className="font-mono tabular-nums">{live.latencyMs} ms</span>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="pl-7 lg:pl-0 flex items-center gap-3 shrink-0">
                    {live ? (
                      <>
                        <span
                          className={`inline-flex items-center gap-1 text-xs font-medium ${
                            live.passed ? 'text-emerald-700' : 'text-red-700'
                          }`}
                        >
                          {live.passed ? (
                            <CheckCircle2 className="w-4 h-4" />
                          ) : (
                            <XCircle className="w-4 h-4" />
                          )}
                          {live.passed ? 'Pass' : 'Fail'}
                        </span>
                        <button
                          type="button"
                          onClick={() => setExpandedId(isExpanded ? null : pair.id)}
                          className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-700 cursor-pointer"
                        >
                          {isExpanded ? (
                            <>
                              Hide <ChevronUp className="w-3.5 h-3.5" />
                            </>
                          ) : (
                            <>
                              Inspect <ChevronDown className="w-3.5 h-3.5" />
                            </>
                          )}
                        </button>
                      </>
                    ) : (
                      <span className="text-xs text-slate-400 font-mono">Not run yet</span>
                    )}
                  </div>
                </div>

                {!live && (
                  <p className="pl-7 mt-2 text-xs text-slate-600 leading-relaxed max-w-3xl">
                    Target reference: {pair.expectedAnswerSummary}
                  </p>
                )}

                {live && isExpanded && (
                  <div className="mt-3 ml-7 p-4 bg-slate-50 border border-slate-200 rounded-lg space-y-3 text-xs">
                    <div>
                      <div className="font-semibold text-slate-800 mb-1">
                        Expected Ground Truth
                      </div>
                      <p className="text-slate-600 leading-relaxed">
                        {pair.expectedAnswerSummary}
                      </p>
                    </div>
                    <div className="pt-3 border-t border-slate-200">
                      <div className="font-semibold text-slate-800 mb-1">
                        Observed Model Answer ({live.grounded ? 'Grounded' : 'No-Answer'})
                      </div>
                      <p className="text-slate-700 leading-relaxed whitespace-pre-line">
                        {live.answer}
                      </p>
                      <div className="mt-2 font-mono text-slate-500">
                        Cited sources:{' '}
                        {live.citedSources.length > 0 ? live.citedSources.join(', ') : 'None'}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
