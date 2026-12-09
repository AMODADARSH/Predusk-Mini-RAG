import { useMemo, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import type { EmbeddingMapData, EmbeddingMapPoint } from '../shared/types.ts';

interface EmbeddingAtlasProps {
  data: EmbeddingMapData;
  onJumpToCitation: (citationIndex: number) => void;
}

const SVG_W = 620;
const SVG_H = 360;
const PAD_X = 46;
const PAD_Y = 34;

function toSvgX(x: number): number {
  return PAD_X + ((x + 1) / 2) * (SVG_W - PAD_X * 2);
}

function toSvgY(y: number): number {
  return SVG_H - PAD_Y - ((y + 1) / 2) * (SVG_H - PAD_Y * 2);
}

export function EmbeddingAtlas({ data, onJumpToCitation }: EmbeddingAtlasProps) {
  const defaultPoint = useMemo(() => {
    const firstSelected = data.points.find(
      (p) => p.kind === 'selected' && p.citationIndex === 1
    );
    return firstSelected ?? data.points[0] ?? null;
  }, [data.points]);

  const [activeId, setActiveId] = useState<string | null>(defaultPoint?.id ?? null);

  const queryPoint = useMemo(
    () => data.points.find((p) => p.kind === 'query') ?? null,
    [data.points]
  );

  const selectedPoint: EmbeddingMapPoint | null = useMemo(() => {
    return data.points.find((p) => p.id === activeId) ?? defaultPoint;
  }, [activeId, data.points, defaultPoint]);

  const counts = useMemo(() => {
    let selected = 0;
    let filtered = 0;
    let corpus = 0;
    for (const p of data.points) {
      if (p.kind === 'selected') selected++;
      else if (p.kind === 'filtered') filtered++;
      else if (p.kind === 'corpus') corpus++;
    }
    return { selected, filtered, corpus };
  }, [data.points]);

  const [pc1Var, pc2Var] = data.varianceExplainedRatio;
  const totalVarPct = Math.round((pc1Var + pc2Var) * 100);

  // Render background points first so query and selected citations sit crisply on top
  const orderedPoints = useMemo(() => {
    const order: Record<EmbeddingMapPoint['kind'], number> = {
      corpus: 0,
      filtered: 1,
      selected: 2,
      query: 3,
    };
    return [...data.points].sort((a, b) => order[a.kind] - order[b.kind]);
  }, [data.points]);

  return (
    <div className="mt-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-800">
            <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <polygon points="5,0 10,5 5,10 0,5" fill="#312E81" />
            </svg>
            Query Vector
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-indigo-600 inline-block" />
            Kept Citations ({counts.selected})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full border-2 border-amber-600 bg-white inline-block" />
            Rerank-Filtered ({counts.filtered})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-slate-400 inline-block" />
            Corpus Chunks ({counts.corpus})
          </span>
        </div>

        <div className="font-mono text-[11px] text-slate-500 tabular-nums">
          768d → 2D PCA · PC1 {(pc1Var * 100).toFixed(1)}% · PC2 {(pc2Var * 100).toFixed(1)}% (
          {totalVarPct}% var)
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Interactive 2D SVG Projection */}
        <div className="lg:col-span-7 border border-slate-200 rounded-lg bg-slate-50/40 overflow-hidden">
          <svg
            viewBox={`0 0 ${SVG_W} ${SVG_H}`}
            className="w-full h-auto block select-none"
            role="img"
            aria-label="2D PCA Semantic Embedding Map of corpus chunks and active query"
          >
            {/* Subtle cartesian grid lines */}
            {[-0.5, 0, 0.5].map((tick) => (
              <g key={`grid-${tick}`}>
                <line
                  x1={toSvgX(tick)}
                  y1={PAD_Y - 8}
                  x2={toSvgX(tick)}
                  y2={SVG_H - PAD_Y + 8}
                  stroke={tick === 0 ? '#CBD5E1' : '#E2E8F0'}
                  strokeWidth={tick === 0 ? 1 : 0.75}
                  strokeDasharray={tick === 0 ? '4 4' : undefined}
                />
                <line
                  x1={PAD_X - 8}
                  y1={toSvgY(tick)}
                  x2={SVG_W - PAD_X + 8}
                  y2={toSvgY(tick)}
                  stroke={tick === 0 ? '#CBD5E1' : '#E2E8F0'}
                  strokeWidth={tick === 0 ? 1 : 0.75}
                  strokeDasharray={tick === 0 ? '4 4' : undefined}
                />
              </g>
            ))}

            {/* Axis Labels */}
            <text
              x={SVG_W - PAD_X}
              y={SVG_H - 10}
              textAnchor="end"
              fill="#64748B"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              PC1 ({(pc1Var * 100).toFixed(1)}%)
            </text>
            <text
              x={PAD_X}
              y={18}
              textAnchor="start"
              fill="#64748B"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              PC2 ({(pc2Var * 100).toFixed(1)}%)
            </text>

            {/* Retrieval Links from Query to Rerank Candidates */}
            {queryPoint &&
              data.points
                .filter((p) => p.kind === 'filtered' || p.kind === 'selected')
                .map((pt) => {
                  const isActive = selectedPoint?.id === pt.id;
                  return (
                    <line
                      key={`edge-${pt.id}`}
                      x1={toSvgX(queryPoint.x)}
                      y1={toSvgY(queryPoint.y)}
                      x2={toSvgX(pt.x)}
                      y2={toSvgY(pt.y)}
                      stroke={pt.kind === 'selected' ? '#4F46E5' : '#D97706'}
                      strokeWidth={isActive ? 1.8 : pt.kind === 'selected' ? 1.2 : 0.9}
                      strokeOpacity={isActive ? 0.85 : pt.kind === 'selected' ? 0.45 : 0.35}
                      strokeDasharray={pt.kind === 'filtered' ? '4 3' : undefined}
                    />
                  );
                })}

            {/* Data Points */}
            {orderedPoints.map((pt) => {
              const cx = toSvgX(pt.x);
              const cy = toSvgY(pt.y);
              const isActive = selectedPoint?.id === pt.id;

              if (pt.kind === 'query') {
                const size = isActive ? 8.5 : 7.5;
                return (
                  <g
                    key={pt.id}
                    className="cursor-pointer"
                    onMouseEnter={() => setActiveId(pt.id)}
                    onClick={() => setActiveId(pt.id)}
                  >
                    <circle
                      cx={cx}
                      cy={cy}
                      r={14}
                      fill="#4F46E5"
                      fillOpacity={isActive ? 0.16 : 0.08}
                    />
                    <polygon
                      points={`${cx},${cy - size} ${cx + size},${cy} ${cx},${cy + size} ${cx - size},${cy}`}
                      fill="#312E81"
                      stroke="#FFFFFF"
                      strokeWidth={1.5}
                    />
                    <text
                      x={cx + 11}
                      y={cy + 3.5}
                      fill="#312E81"
                      fontSize="10.5"
                      fontWeight="600"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      Query
                    </text>
                  </g>
                );
              }

              if (pt.kind === 'selected') {
                return (
                  <g
                    key={pt.id}
                    className="cursor-pointer"
                    onMouseEnter={() => setActiveId(pt.id)}
                    onClick={() => setActiveId(pt.id)}
                  >
                    {isActive && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={12}
                        fill="none"
                        stroke="#4F46E5"
                        strokeWidth={1.5}
                        strokeOpacity={0.5}
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isActive ? 7.5 : 6.5}
                      fill="#4F46E5"
                      stroke="#FFFFFF"
                      strokeWidth={1.5}
                    />
                    {pt.citationIndex !== null && (
                      <text
                        x={cx + 9.5}
                        y={cy + 3.5}
                        fill="#3730A3"
                        fontSize="10"
                        fontWeight="600"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        [{pt.citationIndex}]
                      </text>
                    )}
                  </g>
                );
              }

              if (pt.kind === 'filtered') {
                return (
                  <g
                    key={pt.id}
                    className="cursor-pointer"
                    onMouseEnter={() => setActiveId(pt.id)}
                    onClick={() => setActiveId(pt.id)}
                  >
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isActive ? 7 : 5.5}
                      fill="#FFFFFF"
                      stroke="#D97706"
                      strokeWidth={isActive ? 2.5 : 1.8}
                    />
                  </g>
                );
              }

              return (
                <circle
                  key={pt.id}
                  cx={cx}
                  cy={cy}
                  r={isActive ? 6 : 4.2}
                  fill={isActive ? '#334155' : '#94A3B8'}
                  fillOpacity={isActive ? 0.95 : 0.7}
                  stroke="#FFFFFF"
                  strokeWidth={1}
                  className="cursor-pointer transition-all"
                  onMouseEnter={() => setActiveId(pt.id)}
                  onClick={() => setActiveId(pt.id)}
                />
              );
            })}
          </svg>
        </div>

        {/* Selected Node Inspector */}
        <div className="lg:col-span-5 border border-slate-200 rounded-lg bg-white p-4 space-y-3">
          {selectedPoint ? (
            <>
              <div className="flex items-start justify-between gap-2 pb-3 border-b border-slate-100">
                <div className="min-w-0">
                  <div className="text-[11px] font-mono uppercase tracking-wide text-slate-500">
                    {selectedPoint.kind === 'query'
                      ? 'Active Query Embedding'
                      : selectedPoint.kind === 'selected'
                        ? `Selected Context · Citation [${selectedPoint.citationIndex}]`
                        : selectedPoint.kind === 'filtered'
                          ? 'Retrieved Candidate · Filtered by Reranker'
                          : 'Background Corpus Chunk'}
                  </div>
                  <div className="text-sm font-semibold text-slate-900 mt-0.5 truncate">
                    {selectedPoint.title}
                  </div>
                  <div className="text-xs text-slate-500 mt-0.5 truncate">
                    <span className="font-mono text-slate-700">{selectedPoint.source}</span>
                    {selectedPoint.kind !== 'query' && (
                      <>
                        {' '}
                        · {selectedPoint.section} · Chunk #{selectedPoint.position + 1}
                      </>
                    )}
                  </div>
                </div>
              </div>

              {selectedPoint.kind !== 'query' && (
                <div className="grid grid-cols-3 gap-3 text-xs">
                  <div>
                    <div className="text-[11px] text-slate-500">Dense Cosine</div>
                    <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
                      {selectedPoint.cosineSimilarity.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">BM25 Lexical</div>
                    <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
                      {selectedPoint.bm25Score.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Rerank Score</div>
                    <div className="font-mono font-semibold text-indigo-700 tabular-nums mt-0.5">
                      {selectedPoint.rerankScore !== null
                        ? selectedPoint.rerankScore.toFixed(3)
                        : '—'}
                    </div>
                  </div>
                </div>
              )}

              <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-line">
                {selectedPoint.snippet}
                {selectedPoint.kind !== 'query' && selectedPoint.snippet.length >= 220 ? '...' : ''}
              </p>

              <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500 font-mono tabular-nums">
                <span>
                  PCA ({selectedPoint.x.toFixed(2)}, {selectedPoint.y.toFixed(2)})
                </span>
                {selectedPoint.citationIndex !== null && (
                  <button
                    type="button"
                    onClick={() => onJumpToCitation(selectedPoint.citationIndex!)}
                    className="inline-flex items-center gap-1 font-sans text-xs font-medium text-indigo-600 hover:text-indigo-700 cursor-pointer"
                  >
                    Inspect Citation [{selectedPoint.citationIndex}]
                    <ArrowUpRight className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </>
          ) : (
            <p className="text-xs text-slate-500">
              Hover or click any chunk vector on the 2D PCA map to inspect its similarity scores
              and passage excerpt.
            </p>
          )}
        </div>
      </div>

      <p className="text-xs text-slate-500 leading-relaxed">
        Computed live via exact Power-Iteration PCA over your stored 768-dimensional L2-normalized
        chunk vectors and the active query embedding. Solid indigo vectors show passages kept after
        calibrated reranking; dashed amber lines show retrieved candidates demoted below the
        reranker cutoff.
      </p>
    </div>
  );
}
