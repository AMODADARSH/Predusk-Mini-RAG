import 'dotenv/config';
import express, { Express, Request, Response, NextFunction } from 'express';
import multer from 'multer';
import { requireAuth, AuthRequest } from '../middleware/auth.ts';
import {
  chunkDocumentText,
  computeContentHash,
  estimateTokens,
  normalizeText,
} from './chunker.ts';
import { parseUploadedFile } from './fileParser.ts';
import {
  ANSWER_MODEL,
  EMBEDDING_MODEL,
  RERANK_MODEL,
  embedTexts,
  estimateQueryCost,
  generateGroundedAnswer,
  rerankCandidates,
  verifyAnswerClaims,
} from './gemini.ts';
import { SAMPLE_CORPUS_DOCUMENTS } from '../shared/sampleCorpus.ts';
import type {
  CitationSource,
  PreparedIngestPayload,
  RAGQueryResponse,
  RetrievedChunk,
  SourceType,
} from '../shared/types.ts';

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 5 * 1024 * 1024, // 5 MB max upload
    files: 1,
  },
});

// Lightweight in-memory sliding-window rate limiter to protect server-side Gemini quota
const RATE_WINDOW_MS = 60_000;
const MAX_REQUESTS_PER_WINDOW = 45;
const rateBucket = new Map<string, number[]>();

function apiRateLimiter(req: AuthRequest, res: Response, next: NextFunction) {
  const key = req.user?.uid || req.ip || 'anonymous';
  const now = Date.now();
  const timestamps = (rateBucket.get(key) ?? []).filter(
    (ts) => now - ts < RATE_WINDOW_MS
  );

  if (timestamps.length >= MAX_REQUESTS_PER_WINDOW) {
    res.setHeader('Retry-After', '60');
    return res.status(429).json({
      error: 'Too many requests in a short window. Please wait a few seconds and try again.',
    });
  }

  timestamps.push(now);
  rateBucket.set(key, timestamps);

  // Prevent unbounded memory growth across long-lived processes
  if (rateBucket.size > 2000) {
    for (const [k, list] of rateBucket.entries()) {
      if (list.every((ts) => now - ts >= RATE_WINDOW_MS)) {
        rateBucket.delete(k);
      }
    }
  }

  next();
}

function formatApiError(
  error: unknown,
  fallbackMessage: string
): { status: number; message: string } {
  const errObj = error as { status?: number; message?: string };
  const rawMessage = errObj?.message || fallbackMessage;

  if (
    rawMessage.includes('API_KEY_INVALID') ||
    rawMessage.includes('PERMISSION_DENIED') ||
    errObj?.status === 403
  ) {
    return {
      status: 502,
      message:
        'Gemini API authentication failed. Please verify the GEMINI_API_KEY environment variable.',
    };
  }

  if (rawMessage.includes('RESOURCE_EXHAUSTED') || errObj?.status === 429) {
    return {
      status: 429,
      message:
        'Gemini API rate limit reached. Wait a moment and retry, or check your API quota.',
    };
  }

  if (
    rawMessage.includes('Unsupported file') ||
    rawMessage.includes('at least 20 characters') ||
    rawMessage.includes('cannot be empty') ||
    rawMessage.includes('is empty') ||
    rawMessage.includes('No extractable text')
  ) {
    return { status: 400, message: rawMessage };
  }

  return { status: 500, message: rawMessage || fallbackMessage };
}

async function prepareDocumentChunks(input: {
  title: string;
  source: string;
  sourceType: SourceType;
  text: string;
  chunkSize: number;
  chunkOverlap: number;
}): Promise<PreparedIngestPayload> {
  const startedAt = Date.now();
  const normalized = normalizeText(input.text);
  if (!normalized || normalized.length < 20) {
    throw new Error('Please provide at least 20 characters of readable text to index.');
  }

  const chunkSize = Math.min(1500, Math.max(200, input.chunkSize || 900));
  const chunkOverlap = Math.min(35, Math.max(0, input.chunkOverlap ?? 15));
  const contentHash = computeContentHash(normalized);

  const chunks = chunkDocumentText(normalized, {
    chunkSizeTokens: chunkSize,
    overlapPercent: chunkOverlap,
  });

  if (chunks.length === 0) {
    throw new Error('No indexable text chunks could be produced from the input.');
  }

  const safeTitle = input.title.trim().slice(0, 180) || 'Untitled Document';
  const safeSource = input.source.trim().slice(0, 180) || 'document.txt';

  const embeddings = await embedTexts(
    chunks.map((c) => `${safeTitle} — ${c.section}\n\n${c.content}`),
    'RETRIEVAL_DOCUMENT'
  );

  const totalTokens = chunks.reduce((acc, c) => acc + c.tokenCount, 0);

  return {
    title: safeTitle,
    source: safeSource,
    sourceType: input.sourceType,
    contentHash,
    chunkSize,
    chunkOverlap,
    totalTokens,
    chunks: chunks.map((chunk, idx) => ({
      ...chunk,
      embedding: embeddings[idx],
    })),
    embedLatencyMs: Date.now() - startedAt,
  };
}

export function createApiApp(): Express {
  const app = express();
  app.set('trust proxy', 1);
  app.disable('x-powered-by');
  app.use(express.json({ limit: '6mb' }));

  app.use((_req: Request, res: Response, next: NextFunction) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
    next();
  });

  app.use('/api', (req: Request, res: Response, next: NextFunction) => {
    const start = Date.now();
    res.on('finish', () => {
      console.log(
        `[API] ${req.method} ${req.originalUrl} -> ${res.statusCode} (${Date.now() - start}ms)`
      );
    });
    next();
  });

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      ok: true,
      service: 'verbatim-lab',
      vectorStore: 'firebase-firestore',
      timestamp: new Date().toISOString(),
    });
  });

  // Chunk and embed pasted text (server-side Gemini Embedding 2)
  app.post(
    '/api/rag/prepare-text',
    requireAuth,
    apiRateLimiter,
    async (req: AuthRequest, res: Response) => {
      try {
        const { title, source, text, chunkSize, chunkOverlap } = req.body ?? {};
        if (typeof text !== 'string' || !text.trim()) {
          return res.status(400).json({ error: 'Document text is required.' });
        }
        if (text.length > 500_000) {
          return res
            .status(400)
            .json({ error: 'Pasted text exceeds the 500,000 character limit.' });
        }

        const prepared = await prepareDocumentChunks({
          title: typeof title === 'string' && title.trim() ? title.trim() : 'Pasted Note',
          source:
            typeof source === 'string' && source.trim() ? source.trim() : 'pasted-text.txt',
          sourceType: 'paste',
          text,
          chunkSize: Number(chunkSize) || 900,
          chunkOverlap: chunkOverlap === undefined ? 15 : Number(chunkOverlap),
        });

        res.status(200).json(prepared);
      } catch (error) {
        const formatted = formatApiError(error, 'Failed to prepare text embeddings.');
        res.status(formatted.status).json({ error: formatted.message });
      }
    }
  );

  // Parse .txt/.md/.pdf upload in memory, chunk, and embed
  app.post(
    '/api/rag/prepare-file',
    requireAuth,
    apiRateLimiter,
    (req: Request, res: Response, next: NextFunction) => {
      upload.single('file')(req, res, (err) => {
        if (err) {
          if (err instanceof multer.MulterError && err.code === 'LIMIT_FILE_SIZE') {
            return res.status(400).json({ error: 'File exceeds the 5 MB upload limit.' });
          }
          return res.status(400).json({ error: err.message || 'File upload failed.' });
        }
        next();
      });
    },
    async (req: AuthRequest, res: Response) => {
      try {
        if (!req.file) {
          return res.status(400).json({ error: 'No file was provided.' });
        }

        const parsed = await parseUploadedFile(
          req.file.buffer,
          req.file.originalname,
          req.file.mimetype
        );

        const title =
          typeof req.body?.title === 'string' && req.body.title.trim()
            ? req.body.title.trim()
            : parsed.defaultTitle;

        const prepared = await prepareDocumentChunks({
          title,
          source: parsed.safeFilename,
          sourceType: parsed.sourceType,
          text: parsed.text,
          chunkSize: Number(req.body?.chunkSize) || 900,
          chunkOverlap:
            req.body?.chunkOverlap === undefined ? 15 : Number(req.body.chunkOverlap),
        });

        res.status(200).json(prepared);
      } catch (error) {
        const formatted = formatApiError(error, 'Failed to parse and embed uploaded file.');
        res.status(formatted.status).json({ error: formatted.message });
      }
    }
  );

  // Prepare the 3 bundled sample technical documents for 1-click Firestore seeding
  app.post(
    '/api/rag/prepare-sample',
    requireAuth,
    apiRateLimiter,
    async (_req: AuthRequest, res: Response) => {
      try {
        const preparedDocs: PreparedIngestPayload[] = [];
        for (const sample of SAMPLE_CORPUS_DOCUMENTS) {
          const prepared = await prepareDocumentChunks({
            title: sample.title,
            source: sample.source,
            sourceType: 'sample',
            text: sample.content,
            chunkSize: 900,
            chunkOverlap: 15,
          });
          preparedDocs.push(prepared);
        }
        res.status(200).json({ documents: preparedDocs });
      } catch (error) {
        const formatted = formatApiError(error, 'Failed to embed sample corpus.');
        res.status(formatted.status).json({ error: formatted.message });
      }
    }
  );

  // Stage 1 of Query: Embed query string into a 768-dim L2-normalized vector
  app.post(
    '/api/rag/embed-query',
    requireAuth,
    apiRateLimiter,
    async (req: AuthRequest, res: Response) => {
      try {
        const queryStr = typeof req.body?.query === 'string' ? req.body.query.trim() : '';
        if (!queryStr) {
          return res.status(400).json({ error: 'Query cannot be empty.' });
        }
        if (queryStr.length > 2000) {
          return res
            .status(400)
            .json({ error: 'Query must be 2,000 characters or fewer.' });
        }

        const start = Date.now();
        const [queryVector] = await embedTexts([queryStr], 'RETRIEVAL_QUERY');
        const embedMs = Date.now() - start;

        res.json({
          queryVector,
          embedMs,
          embeddingTokens: estimateTokens(queryStr),
        });
      } catch (error) {
        const formatted = formatApiError(error, 'Failed to embed query.');
        res.status(formatted.status).json({ error: formatted.message });
      }
    }
  );

  // Stages 3, 4 & 5 of Query: Calibrated Reranker + Grounded Synthesis + Claim-Level Faithfulness Audit
  app.post(
    '/api/rag/rerank-and-answer',
    requireAuth,
    apiRateLimiter,
    async (req: AuthRequest, res: Response) => {
      try {
        const {
          query: rawQuery,
          candidates,
          retrievalMode = 'hybrid',
          hybridAlpha = 0.65,
          topK = 8,
          mmrLambda = 0.7,
          rerankTopN = 4,
          minRerankScore = 0.28,
          verifyClaims = true,
          embedMs = 0,
          retrieveAndMmrMs = 0,
          embeddingTokens = 0,
        } = req.body ?? {};

        const queryStr = typeof rawQuery === 'string' ? rawQuery.trim() : '';
        if (!queryStr) {
          return res.status(400).json({ error: 'Query cannot be empty.' });
        }

        const safeCandidates: RetrievedChunk[] = Array.isArray(candidates)
          ? candidates.slice(0, 16)
          : [];
        const safeTopN = Math.min(12, Math.max(1, Number(rerankTopN) || 4));
        const safeCutoff = Math.min(0.8, Math.max(0.1, Number(minRerankScore) || 0.28));
        const safeMode = retrievalMode === 'dense' ? 'dense' : 'hybrid';
        const safeAlpha = Math.min(1, Math.max(0.2, Number(hybridAlpha) || 0.65));

        const rerankStart = Date.now();
        const { reranked, rerankInputTokens } = await rerankCandidates(
          queryStr,
          safeCandidates,
          safeTopN,
          safeCutoff
        );
        const rerankMs = Date.now() - rerankStart;

        const selectedContext = reranked.filter((c) => c.selectedForContext);

        let answer = '';
        let grounded = false;
        let citedIndices: number[] = [];
        let noAnswerReason: string | undefined;
        let llmInputTokens = 0;
        let llmOutputTokens = 0;
        let generateMs = 0;
        let verifyMs = 0;
        let verifyInputTokens = 0;
        let faithfulness = null;

        if (selectedContext.length === 0) {
          grounded = false;
          noAnswerReason = `No retrieved chunks exceeded the calibrated rerank relevance cutoff (${safeCutoff.toFixed(
            2
          )}).`;
          answer =
            'I could not find sufficiently relevant evidence in your indexed documents to answer this question. Try ingesting a document covering this topic or adjusting your query.';
        } else {
          const genStart = Date.now();
          const synth = await generateGroundedAnswer(queryStr, selectedContext);
          generateMs = Date.now() - genStart;
          answer = synth.answer;
          grounded = synth.grounded;
          citedIndices = synth.citedIndices;
          noAnswerReason = synth.noAnswerReason;
          llmInputTokens = synth.inputTokens;
          llmOutputTokens = synth.outputTokens;

          if (grounded && verifyClaims !== false) {
            const verification = await verifyAnswerClaims(answer, selectedContext);
            faithfulness = verification.audit;
            verifyInputTokens = verification.verifyInputTokens;
            verifyMs = verification.audit?.verifyMs ?? 0;
          }
        }

        const safeEmbedMs = Math.max(0, Number(embedMs) || 0);
        const safeRetrieveMs = Math.max(0, Number(retrieveAndMmrMs) || 0);
        const totalMs = safeEmbedMs + safeRetrieveMs + rerankMs + generateMs + verifyMs;

        const costInfo = estimateQueryCost({
          embeddingTokens: Math.max(0, Number(embeddingTokens) || 0),
          rerankInputTokens,
          verifyInputTokens,
          llmInputTokens,
          llmOutputTokens,
        });

        const citedSet = new Set(citedIndices);
        const sources: CitationSource[] = selectedContext.map((c) => ({
          citationIndex: c.citationIndex ?? 0,
          chunkId: c.chunkId,
          documentId: c.documentId,
          title: c.title,
          source: c.source,
          section: c.section,
          position: c.position,
          tokenCount: c.tokenCount,
          content: c.content,
          cosineSimilarity: c.cosineSimilarity,
          bm25Score: c.bm25Score ?? 0,
          rerankScore: c.rerankScore,
          citedInAnswer: citedSet.has(c.citationIndex ?? -1),
        }));

        const payload: RAGQueryResponse = {
          query: queryStr,
          answer,
          grounded,
          noAnswerReason,
          citedIndices,
          sources,
          retrievedChunks: safeCandidates,
          rerankedChunks: reranked,
          faithfulness,
          timings: {
            embedMs: safeEmbedMs,
            retrieveAndMmrMs: safeRetrieveMs,
            rerankMs,
            generateMs,
            verifyMs,
            totalMs,
          },
          usage: {
            embeddingTokens: Math.max(0, Number(embeddingTokens) || 0),
            rerankInputTokens,
            verifyInputTokens,
            llmInputTokens,
            llmOutputTokens,
            ...costInfo,
          },
          settingsUsed: {
            retrievalMode: safeMode,
            hybridAlpha: safeAlpha,
            topK: Number(topK) || 8,
            mmrLambda: Number(mmrLambda) || 0.7,
            rerankTopN: safeTopN,
            minRerankScore: safeCutoff,
            embeddingModel: EMBEDDING_MODEL,
            rerankModel: RERANK_MODEL,
            llmModel: ANSWER_MODEL,
          },
        };

        res.json(payload);
      } catch (error) {
        const formatted = formatApiError(error, 'Failed to rerank and answer query.');
        res.status(formatted.status).json({ error: formatted.message });
      }
    }
  );

  // Clean JSON 404 for unknown API paths
  app.use('/api', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API route not found.' });
  });

  // Catch-all Express error middleware so unexpected errors return JSON cleanly
  app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    console.error('Unhandled Express API error:', err);
    const formatted = formatApiError(err, 'Internal server error.');
    if (!res.headersSent) {
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  return app;
}
