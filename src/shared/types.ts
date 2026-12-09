export const EMBEDDING_DIMENSIONS = 768;

export type SourceType = 'paste' | 'txt' | 'md' | 'pdf' | 'sample';
export type RetrievalMode = 'hybrid' | 'dense';

export interface DocumentSummary {
  id: string; // SHA-256 content hash
  title: string;
  source: string;
  sourceType: SourceType;
  contentHash: string;
  chunkSize: number;
  chunkOverlap: number;
  chunkCount: number;
  totalTokens: number;
  createdAt: string;
  updatedAt: string;
}

export interface DocumentChunkView {
  id: string;
  documentId: string;
  content: string;
  section: string;
  position: number;
  charStart: number;
  charEnd: number;
  tokenCount: number;
}

export interface StoredVectorChunk extends DocumentChunkView {
  title: string;
  source: string;
  embedding: number[];
}

export interface PreparedChunkPayload {
  content: string;
  section: string;
  position: number;
  charStart: number;
  charEnd: number;
  tokenCount: number;
  embedding: number[];
}

export interface PreparedIngestPayload {
  title: string;
  source: string;
  sourceType: SourceType;
  contentHash: string;
  chunkSize: number;
  chunkOverlap: number;
  totalTokens: number;
  chunks: PreparedChunkPayload[];
  embedLatencyMs: number;
}

export interface RetrievedChunk {
  chunkId: string;
  documentId: string;
  title: string;
  source: string;
  section: string;
  position: number;
  tokenCount: number;
  content: string;
  cosineSimilarity: number;
  bm25Score: number;
  rrfScore: number;
  mmrScore: number;
  initialVectorRank: number;
  bm25Rank: number | null;
  mmrRank: number;
}

export interface RerankedChunk extends RetrievedChunk {
  rerankScore: number;
  rerankConfidence: number;
  rerankRank: number;
  rankDelta: number; // positive means promoted by reranker
  selectedForContext: boolean;
  citationIndex: number | null; // 1-based index when passed to LLM
}

export interface CitationSource {
  citationIndex: number;
  chunkId: string;
  documentId: string;
  title: string;
  source: string;
  section: string;
  position: number;
  tokenCount: number;
  content: string;
  cosineSimilarity: number;
  bm25Score: number;
  rerankScore: number;
  citedInAnswer: boolean;
}

export interface ClaimVerification {
  index: number;
  claim: string;
  entailedProbability: number;
  confidence: number;
  verdict: 'verified' | 'partial' | 'unsupported';
  citedIndices: number[];
}

export interface FaithfulnessAudit {
  overallScore: number; // 0..1 mean calibrated entailment probability
  verifiedCount: number;
  partialCount: number;
  unsupportedCount: number;
  verifyMs: number;
  claims: ClaimVerification[];
}

export interface EmbeddingMapPoint {
  id: string;
  x: number; // -1..1 PCA PC1
  y: number; // -1..1 PCA PC2
  kind: 'query' | 'selected' | 'filtered' | 'corpus';
  title: string;
  source: string;
  section: string;
  position: number;
  cosineSimilarity: number;
  bm25Score: number;
  rerankScore: number | null;
  citationIndex: number | null;
  snippet: string;
}

export interface EmbeddingMapData {
  varianceExplainedRatio: [number, number];
  points: EmbeddingMapPoint[];
}

export interface PipelineTimings {
  embedMs: number;
  retrieveAndMmrMs: number;
  rerankMs: number;
  generateMs: number;
  verifyMs: number;
  totalMs: number;
}

export interface TokenCostEstimate {
  embeddingTokens: number;
  rerankInputTokens: number;
  verifyInputTokens: number;
  llmInputTokens: number;
  llmOutputTokens: number;
  totalTokens: number;
  estimatedCostUsd: number;
  pricingNote: string;
}

export interface RAGQueryParams {
  query: string;
  retrievalMode?: RetrievalMode;
  hybridAlpha?: number; // 0..1 dense weight in RRF (default 0.65)
  topK?: number;
  mmrLambda?: number;
  rerankTopN?: number;
  minRerankScore?: number;
  verifyClaims?: boolean;
}

export interface EmbedQueryResponse {
  queryVector: number[];
  embedMs: number;
  embeddingTokens: number;
}

export interface RAGQueryResponse {
  query: string;
  answer: string;
  grounded: boolean;
  noAnswerReason?: string;
  citedIndices: number[];
  sources: CitationSource[];
  retrievedChunks: RetrievedChunk[];
  rerankedChunks: RerankedChunk[];
  faithfulness: FaithfulnessAudit | null;
  embeddingMap?: EmbeddingMapData;
  timings: PipelineTimings;
  usage: TokenCostEstimate;
  settingsUsed: {
    retrievalMode: RetrievalMode;
    hybridAlpha: number;
    topK: number;
    mmrLambda: number;
    rerankTopN: number;
    minRerankScore: number;
    embeddingModel: string;
    rerankModel: string;
    llmModel: string;
  };
}

export interface QueryHistoryItem {
  id: string;
  query: string;
  answer: string;
  grounded: boolean;
  retrievedCount: number;
  rerankedCount: number;
  totalLatencyMs: number;
  estimatedInputTokens: number;
  estimatedOutputTokens: number;
  estimatedCostUsd: number;
  createdAt: string;
}

export interface EvalPairDefinition {
  id: string;
  question: string;
  expectedAnswerSummary: string;
  expectedSource: string | null;
  expectedKeywords: string[];
  expectNoAnswer: boolean;
}

export interface EvalPairResult {
  id: string;
  question: string;
  expectedAnswerSummary: string;
  expectedSource: string | null;
  expectNoAnswer: boolean;
  answer: string;
  grounded: boolean;
  citedSources: string[];
  retrievalHit: boolean;
  citationPrecision: number;
  keywordMatchRatio: number;
  faithfulnessScore: number | null;
  passed: boolean;
  latencyMs: number;
  estimatedCostUsd: number;
  topRerankScore: number;
}

export interface EvalRunResponse {
  ranAt: string;
  corpusReady: boolean;
  totalPairs: number;
  passedPairs: number;
  passRate: number;
  retrievalRecall: number;
  avgCitationPrecision: number;
  avgFaithfulness: number | null;
  noAnswerAccuracy: number;
  avgLatencyMs: number;
  totalEstimatedCostUsd: number;
  results: EvalPairResult[];
  summaryNote: string;
}
