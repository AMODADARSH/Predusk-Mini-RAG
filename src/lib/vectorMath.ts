import type {
  EmbeddingMapData,
  EmbeddingMapPoint,
  RerankedChunk,
  RetrievalMode,
  RetrievedChunk,
  StoredVectorChunk,
} from '../shared/types.ts';

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'have',
  'how', 'in', 'is', 'it', 'of', 'on', 'or', 'that', 'the', 'this', 'to', 'was',
  'what', 'when', 'where', 'which', 'who', 'why', 'with', 'will', 'can', 'does',
  'do', 'did', 'into', 'about', 'than', 'then', 'their', 'they', 'its', 'used',
]);

function dotProduct(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * Technical-aware tokenizer preserving identifiers like sha-256, ef_construction, 768, and 0.7.
 */
export function tokenizeLexical(text: string): string[] {
  const matches = text.toLowerCase().match(/[a-z0-9]+(?:[._-][a-z0-9]+)*/g);
  if (!matches) return [];
  const tokens: string[] = [];
  for (const m of matches) {
    if (m.length <= 1 && !/^\d$/.test(m)) continue;
    if (STOPWORDS.has(m)) continue;
    tokens.push(m);
    // Also index sub-parts of hyphen/underscore tokens so "ef_construction" matches "construction"
    if (m.includes('_') || m.includes('-')) {
      for (const part of m.split(/[_-]/)) {
        if (part.length > 1 && !STOPWORDS.has(part)) {
          tokens.push(part);
        }
      }
    }
  }
  return tokens;
}

/**
 * Okapi BM25 lexical scoring (k1 = 1.5, b = 0.75) across the user's indexed chunks.
 */
export function computeBM25Scores(
  query: string,
  chunks: StoredVectorChunk[]
): Map<string, number> {
  const scores = new Map<string, number>();
  if (chunks.length === 0) return scores;

  const queryTerms = Array.from(new Set(tokenizeLexical(query)));
  if (queryTerms.length === 0) {
    for (const c of chunks) scores.set(c.id, 0);
    return scores;
  }

  const k1 = 1.5;
  const b = 0.75;
  const N = chunks.length;

  const docTermFreqs: Array<{ id: string; len: number; tf: Map<string, number> }> = [];
  const docFreq = new Map<string, number>();
  let totalLen = 0;

  for (const chunk of chunks) {
    const terms = tokenizeLexical(`${chunk.title} ${chunk.section} ${chunk.content}`);
    const tf = new Map<string, number>();
    for (const t of terms) {
      tf.set(t, (tf.get(t) ?? 0) + 1);
    }
    for (const qt of queryTerms) {
      if (tf.has(qt)) {
        docFreq.set(qt, (docFreq.get(qt) ?? 0) + 1);
      }
    }
    totalLen += terms.length;
    docTermFreqs.push({ id: chunk.id, len: terms.length, tf });
  }

  const avgdl = Math.max(1, totalLen / N);
  let maxScore = 0;

  for (const doc of docTermFreqs) {
    let score = 0;
    for (const qt of queryTerms) {
      const freq = doc.tf.get(qt) ?? 0;
      if (freq === 0) continue;
      const df = docFreq.get(qt) ?? 0;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      const denom = freq + k1 * (1 - b + b * (doc.len / avgdl));
      score += idf * ((freq * (k1 + 1)) / denom);
    }
    scores.set(doc.id, score);
    if (score > maxScore) maxScore = score;
  }

  // Normalize BM25 to [0, 1] for clean display alongside cosine similarity
  if (maxScore > 0) {
    for (const [id, raw] of scores.entries()) {
      scores.set(id, raw / maxScore);
    }
  }

  return scores;
}

/**
 * Hybrid Dense Cosine + BM25 Reciprocal Rank Fusion (RRF) followed by MMR diversification.
 */
export function selectHybridAndMMR(params: {
  query: string;
  queryVector: number[];
  allChunks: StoredVectorChunk[];
  topK: number;
  mmrLambda: number;
  retrievalMode: RetrievalMode;
  hybridAlpha: number;
}): {
  retrieved: RetrievedChunk[];
  cosineByChunkId: Map<string, number>;
  bm25ByChunkId: Map<string, number>;
} {
  const {
    query,
    queryVector,
    allChunks,
    topK,
    mmrLambda,
    retrievalMode,
    hybridAlpha,
  } = params;

  const cosineByChunkId = new Map<string, number>();
  const bm25ByChunkId = computeBM25Scores(query, allChunks);

  if (allChunks.length === 0) {
    return { retrieved: [], cosineByChunkId, bm25ByChunkId };
  }

  const denseRanked = allChunks
    .map((chunk) => {
      const cos = Math.max(0, Math.min(1, dotProduct(queryVector, chunk.embedding)));
      cosineByChunkId.set(chunk.id, cos);
      return { chunk, cosineSimilarity: cos };
    })
    .sort((a, b) => b.cosineSimilarity - a.cosineSimilarity);

  const denseRankMap = new Map<string, number>();
  denseRanked.forEach((item, idx) => denseRankMap.set(item.chunk.id, idx + 1));

  const bm25Ranked = [...allChunks]
    .map((chunk) => ({ chunk, bm25: bm25ByChunkId.get(chunk.id) ?? 0 }))
    .filter((item) => item.bm25 > 0)
    .sort((a, b) => b.bm25 - a.bm25);

  const bm25RankMap = new Map<string, number>();
  bm25Ranked.forEach((item, idx) => bm25RankMap.set(item.chunk.id, idx + 1));

  const RRF_K = 60;
  const alpha = Math.min(1, Math.max(0.2, hybridAlpha));
  const fetchLimit = Math.max(topK * 2, 16);

  const fused = allChunks.map((chunk) => {
    const denseRank = denseRankMap.get(chunk.id) ?? allChunks.length;
    const bm25Rank = bm25RankMap.get(chunk.id) ?? null;
    const cosineSimilarity = cosineByChunkId.get(chunk.id) ?? 0;
    const bm25Score = bm25ByChunkId.get(chunk.id) ?? 0;

    const denseRrf = 1 / (RRF_K + denseRank);
    const lexicalRrf = bm25Rank !== null ? 1 / (RRF_K + bm25Rank) : 0;

    const rrfScore =
      retrievalMode === 'hybrid'
        ? alpha * denseRrf + (1 - alpha) * lexicalRrf
        : denseRrf;

    // Combined base relevance in [0, 1] used inside MMR
    const relevanceSignal =
      retrievalMode === 'hybrid'
        ? alpha * cosineSimilarity + (1 - alpha) * bm25Score
        : cosineSimilarity;

    return {
      chunk,
      cosineSimilarity,
      bm25Score,
      rrfScore,
      relevanceSignal,
      initialVectorRank: denseRank,
      bm25Rank,
    };
  });

  fused.sort((a, b) =>
    retrievalMode === 'hybrid'
      ? b.rrfScore - a.rrfScore || b.cosineSimilarity - a.cosineSimilarity
      : b.cosineSimilarity - a.cosineSimilarity
  );

  const pool = fused.slice(0, fetchLimit);
  const k = Math.min(topK, pool.length);
  const selected: Array<{ item: (typeof pool)[number]; mmrScore: number }> = [];
  const remaining = [...pool];

  while (selected.length < k && remaining.length > 0) {
    let bestIdx = 0;
    let bestScore = -Infinity;

    for (let i = 0; i < remaining.length; i++) {
      const cand = remaining[i];
      let maxSimToSelected = 0;

      for (const sel of selected) {
        const sim = dotProduct(cand.chunk.embedding, sel.item.chunk.embedding);
        if (sim > maxSimToSelected) {
          maxSimToSelected = sim;
        }
      }

      const mmrScore =
        selected.length === 0
          ? cand.relevanceSignal
          : mmrLambda * cand.relevanceSignal - (1 - mmrLambda) * maxSimToSelected;

      if (mmrScore > bestScore) {
        bestScore = mmrScore;
        bestIdx = i;
      }
    }

    const [picked] = remaining.splice(bestIdx, 1);
    selected.push({ item: picked, mmrScore: bestScore });
  }

  const retrieved: RetrievedChunk[] = selected.map(({ item, mmrScore }, idx) => ({
    chunkId: item.chunk.id,
    documentId: item.chunk.documentId,
    title: item.chunk.title,
    source: item.chunk.source,
    section: item.chunk.section,
    position: item.chunk.position,
    tokenCount: item.chunk.tokenCount,
    content: item.chunk.content,
    cosineSimilarity: Number(item.cosineSimilarity.toFixed(4)),
    bm25Score: Number(item.bm25Score.toFixed(4)),
    rrfScore: Number(item.rrfScore.toFixed(5)),
    mmrScore: Number(mmrScore.toFixed(4)),
    initialVectorRank: item.initialVectorRank,
    bm25Rank: item.bm25Rank,
    mmrRank: idx + 1,
  }));

  return { retrieved, cosineByChunkId, bm25ByChunkId };
}

/**
 * Real 2D Principal Component Analysis via Power Iteration on the Gram matrix (n x n)
 * over the actual 768-dimensional L2-normalized chunk vectors + live query vector.
 * Runs in <10ms for corpora up to 500 chunks because n << 768.
 */
export function projectVectorsTo2D(params: {
  query: string;
  queryVector: number[];
  allChunks: StoredVectorChunk[];
  rerankedChunks: RerankedChunk[];
  cosineByChunkId: Map<string, number>;
  bm25ByChunkId: Map<string, number>;
}): EmbeddingMapData {
  const {
    query,
    queryVector,
    allChunks,
    rerankedChunks,
    cosineByChunkId,
    bm25ByChunkId,
  } = params;

  const vectors: number[][] = [queryVector, ...allChunks.map((c) => c.embedding)];
  const n = vectors.length;
  const dim = queryVector.length;

  if (n < 2 || dim === 0) {
    return {
      varianceExplainedRatio: [1, 0],
      points: [
        {
          id: 'query',
          x: 0,
          y: 0,
          kind: 'query',
          title: 'Active Query',
          source: 'query',
          section: 'Live Query Vector',
          position: 0,
          cosineSimilarity: 1,
          bm25Score: 1,
          rerankScore: null,
          citationIndex: null,
          snippet: query,
        },
      ],
    };
  }

  // Center vectors across all n points
  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    for (let d = 0; d < dim; d++) {
      mean[d] += v[d] ?? 0;
    }
  }
  for (let d = 0; d < dim; d++) mean[d] /= n;

  const centered: Float64Array[] = vectors.map((v) => {
    const out = new Float64Array(dim);
    for (let d = 0; d < dim; d++) {
      out[d] = (v[d] ?? 0) - mean[d];
    }
    return out;
  });

  // Compute n x n Gram matrix G = X X^T (same non-zero eigenvalues as covariance X^T X)
  const gram: Float64Array[] = Array.from({ length: n }, () => new Float64Array(n));
  let totalTrace = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      const vi = centered[i];
      const vj = centered[j];
      for (let d = 0; d < dim; d++) s += vi[d] * vj[d];
      gram[i][j] = s;
      gram[j][i] = s;
      if (i === j) totalTrace += s;
    }
  }

  const powerIter = (
    matrix: Float64Array[],
    deflateVec?: Float64Array,
    deflateVal?: number
  ): { vec: Float64Array; val: number } => {
    let v = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      // Deterministic non-uniform seed
      v[i] = Math.sin((i + 1) * 1.6180339 + (deflateVec ? 2.71828 : 0.31415));
    }

    const normalize = (arr: Float64Array) => {
      let norm = 0;
      for (let i = 0; i < n; i++) norm += arr[i] * arr[i];
      norm = Math.sqrt(norm);
      if (norm > 1e-12) {
        for (let i = 0; i < n; i++) arr[i] /= norm;
      }
      return norm;
    };

    normalize(v);
    let eigenvalue = 0;

    for (let iter = 0; iter < 40; iter++) {
      const next = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let sum = 0;
        const row = matrix[i];
        for (let j = 0; j < n; j++) sum += row[j] * v[j];
        next[i] = sum;
      }

      if (deflateVec && deflateVal && deflateVal > 1e-12) {
        let proj = 0;
        for (let i = 0; i < n; i++) proj += deflateVec[i] * v[i];
        for (let i = 0; i < n; i++) next[i] -= deflateVal * proj * deflateVec[i];
      }

      eigenvalue = 0;
      for (let i = 0; i < n; i++) eigenvalue += v[i] * next[i];

      const norm = normalize(next);
      if (norm < 1e-12) break;
      v = next;
    }

    return { vec: v, val: Math.max(0, eigenvalue) };
  };

  const pc1 = powerIter(gram);
  const pc2 = powerIter(gram, pc1.vec, pc1.val);

  // Coordinates of point i along PC_k are sqrt(lambda_k) * u_k[i]
  const rawX = new Float64Array(n);
  const rawY = new Float64Array(n);
  const s1 = Math.sqrt(pc1.val);
  const s2 = Math.sqrt(pc2.val);
  let maxAbs = 1e-9;

  for (let i = 0; i < n; i++) {
    rawX[i] = pc1.vec[i] * s1;
    rawY[i] = pc2.vec[i] * s2;
    maxAbs = Math.max(maxAbs, Math.abs(rawX[i]), Math.abs(rawY[i]));
  }

  const rerankById = new Map<string, RerankedChunk>();
  for (const r of rerankedChunks) {
    rerankById.set(r.chunkId, r);
  }

  const points: EmbeddingMapPoint[] = [
    {
      id: 'query',
      x: Number((rawX[0] / maxAbs).toFixed(4)),
      y: Number((rawY[0] / maxAbs).toFixed(4)),
      kind: 'query',
      title: 'Active Query',
      source: 'Live Query',
      section: '768d Query Embedding',
      position: 0,
      cosineSimilarity: 1,
      bm25Score: 1,
      rerankScore: null,
      citationIndex: null,
      snippet: query,
    },
  ];

  for (let i = 0; i < allChunks.length; i++) {
    const chunk = allChunks[i];
    const reranked = rerankById.get(chunk.id);
    const kind: EmbeddingMapPoint['kind'] = reranked
      ? reranked.selectedForContext
        ? 'selected'
        : 'filtered'
      : 'corpus';

    points.push({
      id: chunk.id,
      x: Number((rawX[i + 1] / maxAbs).toFixed(4)),
      y: Number((rawY[i + 1] / maxAbs).toFixed(4)),
      kind,
      title: chunk.title,
      source: chunk.source,
      section: chunk.section,
      position: chunk.position,
      cosineSimilarity: Number((cosineByChunkId.get(chunk.id) ?? 0).toFixed(4)),
      bm25Score: Number((bm25ByChunkId.get(chunk.id) ?? 0).toFixed(4)),
      rerankScore: reranked ? reranked.rerankScore : null,
      citationIndex: reranked ? reranked.citationIndex : null,
      snippet: chunk.content.slice(0, 220),
    });
  }

  const safeTrace = Math.max(1e-9, totalTrace);
  return {
    varianceExplainedRatio: [
      Number(Math.min(1, pc1.val / safeTrace).toFixed(3)),
      Number(Math.min(1, pc2.val / safeTrace).toFixed(3)),
    ],
    points,
  };
}
