import crypto from 'node:crypto';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

// ============================================================================
// Constants (Pure Node.js 22 ESM — zero TypeScript compilation or relative
// imports needed for Vercel Serverless Functions)
// ============================================================================

const EMBEDDING_DIMENSIONS = 768;
const EMBEDDING_MODEL = 'gemini-embedding-2';
const RERANK_MODEL = 'gemini-decision-1';
const ANSWER_MODEL = 'gemini-4-hydrogen';
const FALLBACK_ANSWER_MODEL = 'gemini-3.1-flash-lite';
const GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions';
const GROQ_MODEL = process.env.GROQ_MODEL || 'llama-3.3-70b-versatile';
const GROQ_FAST_MODEL = process.env.GROQ_FAST_MODEL || 'llama-3.1-8b-instant';
const FIREBASE_PROJECT_ID =
  process.env.FIREBASE_PROJECT_ID || 'gen-lang-client-0828824074';
const FIREBASE_CERTS_URL =
  'https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com';

// ============================================================================
// Bundled 3-Document Technical Sample Corpus (for 1-Click Seeding)
// ============================================================================

const SAMPLE_CORPUS_DOCUMENTS = [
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

// ============================================================================
// Zero-Dependency Cryptographic Firebase RS256 ID Token Verifier (node:crypto)
// ============================================================================

let cachedPublicCerts = null;
let certsExpiresAtMs = 0;

async function getFirebasePublicCerts(forceRefresh = false) {
  const now = Date.now();
  if (!forceRefresh && cachedPublicCerts && now < certsExpiresAtMs) {
    return cachedPublicCerts;
  }

  const res = await fetch(FIREBASE_CERTS_URL);
  if (!res.ok) {
    throw new Error(`Failed to fetch Firebase public certificates (${res.status}).`);
  }

  const certs = await res.json();
  const cacheControl = res.headers.get('cache-control') || '';
  const maxAgeMatch = cacheControl.match(/max-age=(\d+)/i);
  const maxAgeSec = maxAgeMatch ? Number(maxAgeMatch[1]) : 3600;

  cachedPublicCerts = certs;
  certsExpiresAtMs = now + Math.max(60, maxAgeSec) * 1000;
  return certs;
}

function decodeBase64UrlJson(segment) {
  const raw = Buffer.from(segment, 'base64url').toString('utf8');
  return JSON.parse(raw);
}

async function verifyFirebaseIdToken(token) {
  const parts = token.split('.');
  if (parts.length !== 3 || parts.some((p) => !p)) {
    throw new Error('Malformed JWT.');
  }

  const [headerB64, payloadB64, signatureB64] = parts;
  const header = decodeBase64UrlJson(headerB64);
  const payload = decodeBase64UrlJson(payloadB64);

  if (header?.alg !== 'RS256' || typeof header?.kid !== 'string' || !header.kid) {
    throw new Error('Invalid JWT header.');
  }

  const nowSec = Math.floor(Date.now() / 1000);
  const expectedIssuer = `https://securetoken.google.com/${FIREBASE_PROJECT_ID}`;

  if (typeof payload?.exp !== 'number' || payload.exp <= nowSec) {
    throw new Error('Firebase ID token has expired.');
  }
  if (typeof payload?.iat !== 'number' || payload.iat > nowSec + 300) {
    throw new Error('Firebase ID token iat is in the future.');
  }
  if (typeof payload?.auth_time !== 'number' || payload.auth_time > nowSec + 300) {
    throw new Error('Firebase ID token auth_time is invalid.');
  }
  if (payload?.aud !== FIREBASE_PROJECT_ID) {
    throw new Error('Firebase ID token audience mismatch.');
  }
  if (payload?.iss !== expectedIssuer) {
    throw new Error('Firebase ID token issuer mismatch.');
  }
  if (typeof payload?.sub !== 'string' || payload.sub.length === 0 || payload.sub.length > 128) {
    throw new Error('Firebase ID token subject is missing.');
  }

  let certs = await getFirebasePublicCerts(false);
  let certPem = certs?.[header.kid];
  if (!certPem) {
    certs = await getFirebasePublicCerts(true);
    certPem = certs?.[header.kid];
  }
  if (!certPem) {
    throw new Error('Unable to find matching Firebase signing certificate.');
  }

  const verifier = crypto.createVerify('RSA-SHA256');
  verifier.update(`${headerB64}.${payloadB64}`);
  verifier.end();

  const sigBuffer = Buffer.from(signatureB64, 'base64url');
  const validSignature = verifier.verify(certPem, sigBuffer);
  if (!validSignature) {
    throw new Error('Firebase ID token signature verification failed.');
  }

  return {
    ...payload,
    uid: payload.sub,
  };
}

async function requireAuth(req, res, next) {
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return res.status(401).json({ error: 'Unauthorized: Missing sign-in token.' });
  }

  const token = authHeader.slice('Bearer '.length).trim();
  if (!token) {
    return res.status(401).json({ error: 'Unauthorized: Empty sign-in token.' });
  }

  try {
    const decoded = await verifyFirebaseIdToken(token);
    req.user = decoded;
    next();
  } catch (error) {
    console.error('Firebase ID token verification failed:', error?.message || error);
    return res
      .status(401)
      .json({ error: 'Unauthorized: Invalid or expired session token.' });
  }
}

// ============================================================================
// Heading-Aware Recursive Chunker (default 900 tokens, 15% overlap)
// ============================================================================

function estimateTokens(text) {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return Math.max(1, Math.ceil(trimmed.length / 4));
}

function normalizeText(raw) {
  return raw
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .replace(/\u0000/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function computeContentHash(normalizedText) {
  return crypto.createHash('sha256').update(normalizedText, 'utf8').digest('hex');
}

function detectHeading(paragraph) {
  const firstLine = paragraph.split('\n')[0]?.trim() || '';
  const mdMatch = firstLine.match(/^#{1,4}\s+(.+)$/);
  if (mdMatch) {
    return mdMatch[1].trim().slice(0, 120);
  }
  if (
    paragraph.indexOf('\n') === -1 &&
    firstLine.length >= 4 &&
    firstLine.length <= 85 &&
    /^(\d+(\.\d+)*\.?\s+[A-Z]|Section\s+\d+[:.\s])/i.test(firstLine)
  ) {
    return firstLine.slice(0, 120);
  }
  return null;
}

function splitLongParagraph(text, maxChars) {
  if (text.length <= maxChars) return [text];

  const sentences = text.split(/(?<=[.!?])\s+(?=[A-Z0-9\[(])/);
  const pieces = [];
  let current = '';

  for (const sentence of sentences) {
    if (sentence.length > maxChars) {
      if (current.trim()) {
        pieces.push(current.trim());
        current = '';
      }
      let start = 0;
      while (start < sentence.length) {
        let end = Math.min(start + maxChars, sentence.length);
        if (end < sentence.length) {
          const lastSpace = sentence.lastIndexOf(' ', end);
          if (lastSpace > start + Math.floor(maxChars * 0.6)) {
            end = lastSpace;
          }
        }
        pieces.push(sentence.slice(start, end).trim());
        start = end;
        while (start < sentence.length && sentence[start] === ' ') start++;
      }
      continue;
    }

    if (current && current.length + 1 + sentence.length > maxChars) {
      pieces.push(current.trim());
      current = sentence;
    } else {
      current = current ? `${current} ${sentence}` : sentence;
    }
  }

  if (current.trim()) {
    pieces.push(current.trim());
  }

  return pieces;
}

function chunkDocumentText(rawText, options = {}) {
  const normalized = normalizeText(rawText);
  if (!normalized) return [];

  const targetTokens = Math.min(1500, Math.max(200, options.chunkSizeTokens ?? 900));
  const overlapPct = Math.min(35, Math.max(0, options.overlapPercent ?? 15));

  const maxChars = targetTokens * 4;
  const overlapChars = Math.floor(maxChars * (overlapPct / 100));

  const blocks = [];
  const rawParagraphs = normalized.split(/\n\n+/);
  let cursor = 0;
  let currentSection = 'Introduction';

  for (const rawPara of rawParagraphs) {
    const para = rawPara.trim();
    if (!para) continue;

    const foundAt = normalized.indexOf(para, cursor);
    const paraStart = foundAt >= 0 ? foundAt : cursor;
    cursor = paraStart + para.length;

    const maybeHeading = detectHeading(para);
    if (maybeHeading) {
      currentSection = maybeHeading;
    }

    const splitParts = splitLongParagraph(para, maxChars);
    let innerCursor = paraStart;

    for (const part of splitParts) {
      const partIdx = normalized.indexOf(part, innerCursor);
      const charStart = partIdx >= 0 ? partIdx : innerCursor;
      const charEnd = charStart + part.length;
      innerCursor = charEnd;

      blocks.push({
        text: part,
        section: currentSection,
        charStart,
        charEnd,
      });
    }
  }

  const chunks = [];
  let i = 0;

  while (i < blocks.length) {
    let chunkText = '';
    const chunkStart = blocks[i].charStart;
    let chunkEnd = blocks[i].charEnd;
    let primarySection = blocks[i].section;
    const startBlockIdx = i;

    while (i < blocks.length) {
      const candidate = blocks[i];
      const nextText = chunkText ? `${chunkText}\n\n${candidate.text}` : candidate.text;

      if (chunkText && nextText.length > maxChars) {
        break;
      }

      if (chunkText === '' || detectHeading(blocks[startBlockIdx].text)) {
        primarySection = candidate.section;
      }

      chunkText = nextText;
      chunkEnd = candidate.charEnd;
      i++;
    }

    const trimmedChunk = chunkText.trim();
    if (trimmedChunk) {
      chunks.push({
        content: trimmedChunk,
        section: primarySection,
        position: chunks.length,
        charStart: chunkStart,
        charEnd: chunkEnd,
        tokenCount: estimateTokens(trimmedChunk),
      });
    }

    if (i >= blocks.length) break;

    if (overlapChars > 0) {
      let accumulatedOverlap = 0;
      let rewindIdx = i;
      while (rewindIdx - 1 > startBlockIdx) {
        const prevLen = blocks[rewindIdx - 1].text.length;
        if (accumulatedOverlap + prevLen > overlapChars && accumulatedOverlap > 0) {
          break;
        }
        accumulatedOverlap += prevLen;
        rewindIdx--;
      }
      if (rewindIdx < i) {
        i = rewindIdx;
      }
    }
  }

  return chunks;
}

// ============================================================================
// In-Memory File Parser (.txt, .md, .pdf with lazy unpdf import)
// ============================================================================

const ALLOWED_EXTENSIONS = new Set(['.txt', '.md', '.markdown', '.pdf']);
const ALLOWED_MIME_TYPES = new Set([
  'text/plain',
  'text/markdown',
  'text/x-markdown',
  'application/pdf',
  'application/octet-stream',
]);

async function parseUploadedFile(buffer, originalName, mimeType) {
  const baseName = path.basename(originalName || 'uploaded-document.txt');
  const ext = path.extname(baseName).toLowerCase();

  if (!ALLOWED_EXTENSIONS.has(ext)) {
    throw new Error(
      `Unsupported file extension "${ext || 'none'}". Please upload a .txt, .md, or .pdf file.`
    );
  }

  if (mimeType && !ALLOWED_MIME_TYPES.has(mimeType.toLowerCase())) {
    throw new Error(
      `Unsupported file MIME type "${mimeType}". Allowed formats are plain text, Markdown, and PDF.`
    );
  }

  const defaultTitle = baseName
    .replace(/\.[^.]+$/, '')
    .replace(/[-_]+/g, ' ')
    .trim();

  if (ext === '.pdf') {
    const { extractText } = await import('unpdf');
    const result = await extractText(new Uint8Array(buffer), { mergePages: true });
    const extracted = result.text ?? '';

    if (!extracted.trim()) {
      throw new Error(
        'No extractable text was found in this PDF. Scanned image-only PDFs are not supported.'
      );
    }

    return {
      text: extracted,
      sourceType: 'pdf',
      safeFilename: baseName,
      defaultTitle: defaultTitle || 'Uploaded PDF Document',
    };
  }

  const decoded = buffer.toString('utf8');
  if (!decoded.trim()) {
    throw new Error('The uploaded file is empty.');
  }

  return {
    text: decoded,
    sourceType: ext === '.md' || ext === '.markdown' ? 'md' : 'txt',
    safeFilename: baseName,
    defaultTitle: defaultTitle || 'Uploaded Text Document',
  };
}

// ============================================================================
// Server-Side Gemini SDK Integration (Embeddings, Reranker, Synthesis, Audit)
// ============================================================================

const PRICING_PER_1M = {
  embeddingInput: 0.15,
  rerankInput: 0.10,
  verifyInput: 0.10,
  llmInput: 0.15,
  llmOutput: 0.60,
};

function getApiKey() {
  const key = process.env.GEMINI_API_KEY;
  if (!key) {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Add it in your deployment environment variables.'
    );
  }
  return key;
}

let cachedAi = null;
let cachedDecisionsAi = null;

function getAiClient() {
  if (!cachedAi) {
    cachedAi = new GoogleGenAI({
      apiKey: getApiKey(),
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return cachedAi;
}

function getDecisionsClient() {
  if (!cachedDecisionsAi) {
    cachedDecisionsAi = new GoogleGenAI({
      apiKey: getApiKey(),
      apiVersion: 'v1beta',
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return cachedDecisionsAi;
}

function l2Normalize(vec) {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(normSq);
  if (norm === 0) return vec;
  return vec.map((v) => v / norm);
}

function isTransientGeminiError(error) {
  const status = error?.status ?? error?.code;
  const msg = String(error?.message || '');
  return (
    status === 503 ||
    status === 429 ||
    status === 500 ||
    msg.includes('"code":503') ||
    msg.includes('UNAVAILABLE') ||
    msg.includes('high demand') ||
    msg.includes('overloaded') ||
    msg.includes('RESOURCE_EXHAUSTED')
  );
}

async function withTransientRetry(fn, maxAttempts = 3, baseDelayMs = 650) {
  let lastError;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      if (!isTransientGeminiError(error) || attempt === maxAttempts) {
        throw error;
      }
      const jitter = Math.floor(Math.random() * 250);
      const delayMs = baseDelayMs * Math.pow(2, attempt - 1) + jitter;
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  throw lastError;
}

function getGroqApiKey() {
  const key = process.env.GROQ_API_KEY?.trim();
  return key || null;
}

async function callGroqJson({
  systemPrompt,
  userPrompt,
  temperature = 0.1,
  models = [GROQ_MODEL, GROQ_FAST_MODEL],
}) {
  const groqKey = getGroqApiKey();
  if (!groqKey) {
    throw new Error('GROQ_API_KEY is not configured.');
  }

  const candidateModels = Array.from(new Set(models.filter(Boolean)));
  let lastError;

  for (let idx = 0; idx < candidateModels.length; idx++) {
    const model = candidateModels[idx];
    const res = await fetch(GROQ_API_URL, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${groqKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model,
        temperature,
        response_format: { type: 'json_object' },
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userPrompt },
        ],
      }),
    });

    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      const err = new Error(
        `Groq API error (${res.status} on ${model}): ${errText || res.statusText}`
      );
      err.status = res.status;
      lastError = err;
      const shouldCascade =
        (res.status === 429 || res.status === 503 || res.status === 500 || res.status === 404) &&
        idx + 1 < candidateModels.length;
      if (shouldCascade) {
        console.warn(
          `Groq model ${model} returned ${res.status}; cascading to ${candidateModels[idx + 1]}.`
        );
        continue;
      }
      throw err;
    }

    const data = await res.json();
    const content = (data?.choices?.[0]?.message?.content ?? '{}').trim();
    let parsed;
    try {
      parsed = JSON.parse(content);
    } catch {
      throw new Error(`Groq model ${model} returned malformed JSON.`);
    }

    return {
      parsed,
      inputTokens:
        data?.usage?.prompt_tokens ??
        Math.ceil((systemPrompt.length + userPrompt.length) / 4),
      outputTokens: data?.usage?.completion_tokens ?? Math.ceil(content.length / 4),
      modelLabel: `groq/${model}`,
    };
  }

  throw lastError || new Error('Groq fallback failed.');
}

async function embedTexts(texts, taskType) {
  if (texts.length === 0) return [];
  const ai = getAiClient();
  const vectors = [];
  const batchSize = 16;

  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    const result = await withTransientRetry(() =>
      ai.models.embedContent({
        model: EMBEDDING_MODEL,
        contents: batch,
        config: {
          outputDimensionality: EMBEDDING_DIMENSIONS,
          taskType,
        },
      })
    );

    const returned = result.embeddings ?? [];
    if (returned.length === batch.length) {
      for (const emb of returned) {
        if (!emb.values || emb.values.length !== EMBEDDING_DIMENSIONS) {
          throw new Error(
            `Unexpected embedding dimensionality: expected ${EMBEDDING_DIMENSIONS}, got ${emb.values?.length ?? 0}.`
          );
        }
        vectors.push(l2Normalize(emb.values));
      }
    } else {
      for (const item of batch) {
        const single = await withTransientRetry(() =>
          ai.models.embedContent({
            model: EMBEDDING_MODEL,
            contents: item,
            config: {
              outputDimensionality: EMBEDDING_DIMENSIONS,
              taskType,
            },
          })
        );
        const values = single.embeddings?.[0]?.values;
        if (!values || values.length !== EMBEDDING_DIMENSIONS) {
          throw new Error('Failed to generate valid 768-dimensional embedding vector.');
        }
        vectors.push(l2Normalize(values));
      }
    }
  }

  return vectors;
}

const RELEVANCE_RUBRIC = [
  'Completely irrelevant: discusses an unrelated topic and provides no evidence for the query.',
  'Tangentially related: shares domain terminology but does not help answer the query.',
  'Partially relevant: provides background context or mentions related concepts without directly answering.',
  'Strongly relevant: contains concrete facts that substantially help answer the query.',
  'Directly answers: contains specific, explicit facts that directly answer the user query.',
];

async function rerankCandidates(query, candidates, rerankTopN, minRerankScore) {
  if (candidates.length === 0) {
    return { reranked: [], rerankInputTokens: 0, rerankModelUsed: RERANK_MODEL };
  }

  const decisionsAi = getDecisionsClient();

  const passagesText = candidates
    .map(
      (chunk, idx) =>
        `[CANDIDATE_${idx}] Title: ${chunk.title} | Section: ${chunk.section} | Source: ${chunk.source}\n${chunk.content}`
    )
    .join('\n\n---\n\n');

  const inputBlocks = [
    {
      type: 'text',
      text: `User Query:\n${query}\n\nRetrieved Passages:\n${passagesText}`,
    },
  ];

  const questions = {};
  for (let i = 0; i < candidates.length; i++) {
    questions[`chunk_${i}`] = {
      type: 'score',
      instructions: `How relevant is passage [CANDIDATE_${i}] to accurately answering the User Query? Judge strictly by whether [CANDIDATE_${i}] contains concrete evidence answering the User Query.`,
      criteria: RELEVANCE_RUBRIC,
    };
  }

  const maxRubricIndex = RELEVANCE_RUBRIC.length - 1;
  let scored;
  let rerankInputTokens = Math.ceil((query.length + passagesText.length) / 4);
  let rerankModelUsed = RERANK_MODEL;

  try {
    const response = await withTransientRetry(
      () =>
        decisionsAi.decisions.create({
          model: RERANK_MODEL,
          input: inputBlocks,
          questions,
        }),
      2,
      650
    );

    if (!response.answers) {
      throw new Error('Reranker returned no scores for the retrieved passages.');
    }

    scored = candidates.map((chunk, idx) => {
      const ans = response.answers?.[`chunk_${idx}`];
      const normalizedScore =
        ans && ans.type === 'score'
          ? Math.max(0, Math.min(1, ans.score / maxRubricIndex))
          : 0;
      const confidence = ans && ans.type === 'score' ? ans.confidence : 0;

      return {
        ...chunk,
        rerankScore: Number(normalizedScore.toFixed(4)),
        rerankConfidence: Number(confidence.toFixed(4)),
        rerankRank: 0,
        rankDelta: 0,
        selectedForContext: false,
        citationIndex: null,
      };
    });

    rerankInputTokens =
      response.usage?.total_input_tokens ?? rerankInputTokens;
  } catch (primaryErr) {
    if (!isTransientGeminiError(primaryErr) || !getGroqApiKey()) {
      throw primaryErr;
    }
    console.warn(
      `Primary reranker ${RERANK_MODEL} unavailable (${primaryErr?.message || primaryErr}); falling back to Groq (${GROQ_MODEL}).`
    );

    const rubricDesc = RELEVANCE_RUBRIC.map((r, i) => `${i}: ${r}`).join('\n');
    const groqRes = await callGroqJson({
      temperature: 0,
      systemPrompt: [
        'You are a strict RAG relevance reranker.',
        'Score every candidate passage [CANDIDATE_0]..[CANDIDATE_N] on a 0 to 4 scale using this rubric:',
        rubricDesc,
        'Return ONLY a valid JSON object of the exact form:',
        '{ "scores": { "0": 3.5, "1": 0.5 } }',
        'where keys are candidate indices as strings and values are numbers between 0 and 4.',
      ].join('\n'),
      userPrompt: `User Query:\n${query}\n\nRetrieved Passages:\n${passagesText}`,
    });

    const scoresMap = groqRes.parsed?.scores ?? {};
    rerankModelUsed = groqRes.modelLabel;
    rerankInputTokens = groqRes.inputTokens;

    scored = candidates.map((chunk, idx) => {
      const raw = Number(scoresMap[String(idx)] ?? scoresMap[`chunk_${idx}`] ?? 0);
      const clamped = Number.isFinite(raw) ? Math.max(0, Math.min(maxRubricIndex, raw)) : 0;
      const normalizedScore = clamped / maxRubricIndex;

      return {
        ...chunk,
        rerankScore: Number(normalizedScore.toFixed(4)),
        rerankConfidence: 0.85,
        rerankRank: 0,
        rankDelta: 0,
        selectedForContext: false,
        citationIndex: null,
      };
    });
  }

  scored.sort((a, b) => {
    if (b.rerankScore !== a.rerankScore) {
      return b.rerankScore - a.rerankScore;
    }
    return b.cosineSimilarity - a.cosineSimilarity;
  });

  let citationCounter = 0;
  for (let idx = 0; idx < scored.length; idx++) {
    const item = scored[idx];
    item.rerankRank = idx + 1;
    item.rankDelta = item.mmrRank - item.rerankRank;

    if (citationCounter < rerankTopN && item.rerankScore >= minRerankScore) {
      citationCounter += 1;
      item.selectedForContext = true;
      item.citationIndex = citationCounter;
    }
  }

  return {
    reranked: scored,
    rerankInputTokens,
    rerankModelUsed,
  };
}

async function generateGroundedAnswer(query, contextChunks) {
  const ai = getAiClient();

  const contextBlock = contextChunks
    .map(
      (chunk) =>
        `[${chunk.citationIndex}] Source: ${chunk.source} | Title: ${chunk.title} | Section: ${chunk.section} (Chunk #${chunk.position + 1})\n${chunk.content}`
    )
    .join('\n\n');

  const systemInstruction = [
    'You are Verbatim Lab, a strict citation-grounded research assistant.',
    'Answer the user question using ONLY the numbered context snippets [1]..[N] provided.',
    'Rules:',
    '1. Attach inline numeric citations like [1] or [1][2] directly after every factual claim supported by those snippets.',
    '2. Never invent facts, numbers, or external knowledge not explicitly present in the snippets.',
    '3. If the snippets do not contain enough evidence to answer the question accurately, set grounded to false, citedIndices to [], and write a concise, helpful explanation of what information is missing from the indexed corpus.',
    '4. Keep answers clear, direct, and well-structured (2 to 5 concise sentences or crisp bullet points when listing multiple facts).',
  ].join('\n');

  const responseSchema = {
    type: Type.OBJECT,
    properties: {
      answer: {
        type: Type.STRING,
        description:
          'The grounded answer with inline bracket citations like [1], [2], or a clear no-answer explanation if evidence is insufficient.',
      },
      grounded: {
        type: Type.BOOLEAN,
        description:
          'True if the provided snippets sufficiently answer the question; false if the corpus lacks the answer.',
      },
      citedIndices: {
        type: Type.ARRAY,
        items: { type: Type.INTEGER },
        description:
          '1-based citation numbers actually used in the answer (empty array when grounded is false).',
      },
      noAnswerReason: {
        type: Type.STRING,
        description:
          'Short explanation when grounded is false; empty string when grounded is true.',
      },
    },
    required: ['answer', 'grounded', 'citedIndices'],
  };

  let modelUsed = ANSWER_MODEL;
  let parsed;
  let inputTokens = Math.ceil(
    (contextBlock.length + query.length + systemInstruction.length) / 4
  );
  let outputTokens = 0;

  try {
    let response;
    try {
      response = await withTransientRetry(
        () =>
          ai.models.generateContent({
            model: ANSWER_MODEL,
            contents: `Context Snippets:\n${contextBlock}\n\nQuestion:\n${query}`,
            config: {
              systemInstruction,
              responseMimeType: 'application/json',
              thinkingConfig: {
                thinkingLevel: ThinkingLevel.LOW,
              },
              responseSchema,
            },
          }),
        2,
        700
      );
    } catch (primaryErr) {
      if (!isTransientGeminiError(primaryErr)) {
        throw primaryErr;
      }
      console.warn(
        `Primary model ${ANSWER_MODEL} unavailable (${primaryErr?.message || primaryErr}); falling back to ${FALLBACK_ANSWER_MODEL}.`
      );
      modelUsed = FALLBACK_ANSWER_MODEL;
      response = await withTransientRetry(
        () =>
          ai.models.generateContent({
            model: FALLBACK_ANSWER_MODEL,
            contents: `Context Snippets:\n${contextBlock}\n\nQuestion:\n${query}`,
            config: {
              systemInstruction,
              responseMimeType: 'application/json',
              thinkingConfig: {
                thinkingLevel: ThinkingLevel.LOW,
              },
              responseSchema,
            },
          }),
        2,
        700
      );
    }

    const rawJson = (response.text ?? '{}').trim();
    try {
      parsed = JSON.parse(rawJson);
    } catch {
      throw new Error('The language model returned malformed JSON while synthesizing the answer.');
    }

    inputTokens = response.usageMetadata?.promptTokenCount ?? inputTokens;
    outputTokens = response.usageMetadata?.candidatesTokenCount ?? 0;
  } catch (geminiErr) {
    if (!isTransientGeminiError(geminiErr) || !getGroqApiKey()) {
      throw geminiErr;
    }
    console.warn(
      `Gemini answer models unavailable (${geminiErr?.message || geminiErr}); falling back to Groq (${GROQ_MODEL}).`
    );

    const groqRes = await callGroqJson({
      temperature: 0.1,
      systemPrompt: [
        systemInstruction,
        'Return ONLY a valid JSON object matching this exact schema:',
        '{ "answer": string, "grounded": boolean, "citedIndices": number[], "noAnswerReason": string }',
      ].join('\n'),
      userPrompt: `Context Snippets:\n${contextBlock}\n\nQuestion:\n${query}`,
    });

    parsed = groqRes.parsed;
    inputTokens = groqRes.inputTokens;
    outputTokens = groqRes.outputTokens;
    modelUsed = groqRes.modelLabel;
  }

  const validIndices = new Set(
    contextChunks
      .map((c) => c.citationIndex)
      .filter((n) => typeof n === 'number')
  );

  const answerText =
    (parsed?.answer ?? '').trim() ||
    'No answer could be generated from the indexed context.';
  const isGrounded = Boolean(parsed?.grounded);

  const inlineMatches = Array.from(answerText.matchAll(/\[(\d+)\]/g)).map((m) =>
    Number(m[1])
  );
  const combinedCitations = Array.from(
    new Set([...(Array.isArray(parsed?.citedIndices) ? parsed.citedIndices : []), ...inlineMatches])
  )
    .filter((n) => validIndices.has(n))
    .sort((a, b) => a - b);

  if (!outputTokens) {
    outputTokens = Math.ceil(answerText.length / 4);
  }

  return {
    answer: answerText,
    grounded: isGrounded && combinedCitations.length > 0,
    citedIndices: isGrounded ? combinedCitations : [],
    noAnswerReason:
      !isGrounded || combinedCitations.length === 0
        ? parsed?.noAnswerReason ||
          'The indexed snippets did not contain sufficient evidence to substantiate an answer.'
        : undefined,
    inputTokens,
    outputTokens,
    modelUsed,
  };
}

function extractClaims(answer) {
  const lines = answer
    .split(/\n+/)
    .map((l) => l.replace(/^[-*•]\s+/, '').trim())
    .filter(Boolean);

  const claims = [];
  for (const line of lines) {
    const sentences = line
      .split(/(?<=[.!?])\s+(?=[A-Z0-9])/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 16);
    for (const s of sentences) {
      claims.push(s);
    }
  }
  return claims.slice(0, 10);
}

async function verifyAnswerClaims(answer, contextChunks) {
  const claims = extractClaims(answer);
  if (claims.length === 0 || contextChunks.length === 0) {
    return { audit: null, verifyInputTokens: 0 };
  }

  const startedAt = Date.now();
  const decisionsAi = getDecisionsClient();

  const evidenceBlock = contextChunks
    .map((c) => `[${c.citationIndex}] (${c.source} · ${c.section})\n${c.content}`)
    .join('\n\n---\n\n');

  const claimsBlock = claims.map((claim, idx) => `CLAIM_${idx}: ${claim}`).join('\n');

  const questions = {};
  for (let i = 0; i < claims.length; i++) {
    questions[`claim_${i}`] = {
      type: 'noul',
      instructions: `Is CLAIM_${i} strictly supported and entailed by the Evidence Passages above without unsupported numbers, names, or extrapolations?`,
      criteria: {
        true_description:
          'Every factual assertion, parameter, and number in the claim is directly entailed by the Evidence Passages.',
        false_description:
          'The claim introduces facts, numbers, or conclusions not explicitly backed by the Evidence Passages or contradicts them.',
      },
    };
  }

  const validIndices = new Set(
    contextChunks
      .map((c) => c.citationIndex)
      .filter((n) => typeof n === 'number')
  );

  let claimScores = null;
  let verifyInputTokens = Math.ceil((evidenceBlock.length + claimsBlock.length) / 4);

  try {
    const response = await withTransientRetry(
      () =>
        decisionsAi.decisions.create({
          model: RERANK_MODEL,
          input: [
            {
              type: 'text',
              text: `Evidence Passages:\n${evidenceBlock}\n\nClaims to Verify:\n${claimsBlock}`,
            },
          ],
          questions,
        }),
      2,
      650
    );

    if (response?.answers) {
      claimScores = claims.map((_claim, idx) => {
        const ans = response.answers?.[`claim_${idx}`];
        return {
          prob: ans && ans.type === 'noul' ? ans.noul : 0,
          confidence: ans && ans.type === 'noul' ? ans.confidence : 0,
        };
      });
      verifyInputTokens = response.usage?.total_input_tokens ?? verifyInputTokens;
    }
  } catch (verifyErr) {
    if (!isTransientGeminiError(verifyErr)) {
      throw verifyErr;
    }

    if (getGroqApiKey()) {
      try {
        console.warn(
          `Claim verifier ${RERANK_MODEL} unavailable (${verifyErr?.message || verifyErr}); falling back to Groq (${GROQ_FAST_MODEL} -> ${GROQ_MODEL}).`
        );
        const groqRes = await callGroqJson({
          temperature: 0,
          models: [GROQ_FAST_MODEL, GROQ_MODEL],
          systemPrompt: [
            'You are a strict NLI faithfulness auditor.',
            'For each claim CLAIM_0..CLAIM_N, judge whether every factual assertion and number is strictly entailed by the Evidence Passages.',
            'Return ONLY a valid JSON object of the exact form:',
            '{ "claims": { "0": 0.95, "1": 0.20 } }',
            'where values are entailment probabilities between 0.0 and 1.0.',
          ].join('\n'),
          userPrompt: `Evidence Passages:\n${evidenceBlock}\n\nClaims to Verify:\n${claimsBlock}`,
        });

        const map = groqRes.parsed?.claims ?? {};
        verifyInputTokens = groqRes.inputTokens;
        claimScores = claims.map((_claim, idx) => {
          const raw = Number(map[String(idx)] ?? map[`claim_${idx}`] ?? 0);
          const prob = Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0;
          return { prob, confidence: 0.85 };
        });
      } catch (groqVerifyErr) {
        console.warn(
          `Groq claim verifier fallback failed (${groqVerifyErr?.message || groqVerifyErr}); returning grounded answer without audit.`
        );
        return { audit: null, verifyInputTokens: 0 };
      }
    } else {
      console.warn(
        `Claim verifier temporarily unavailable (${verifyErr?.message || verifyErr}); returning grounded answer without audit.`
      );
      return { audit: null, verifyInputTokens: 0 };
    }
  }

  if (!claimScores) {
    return { audit: null, verifyInputTokens: 0 };
  }

  const verifiedClaims = claims.map((claim, idx) => {
    const { prob, confidence } = claimScores[idx];
    const verdict =
      prob >= 0.72 ? 'verified' : prob >= 0.45 ? 'partial' : 'unsupported';

    const citedIndices = Array.from(
      new Set(
        Array.from(claim.matchAll(/\[(\d+)\]/g))
          .map((m) => Number(m[1]))
          .filter((n) => validIndices.has(n))
      )
    ).sort((a, b) => a - b);

    return {
      index: idx + 1,
      claim,
      entailedProbability: Number(prob.toFixed(4)),
      confidence: Number(confidence.toFixed(4)),
      verdict,
      citedIndices,
    };
  });

  const overallScore =
    verifiedClaims.reduce((acc, c) => acc + c.entailedProbability, 0) /
    Math.max(1, verifiedClaims.length);

  return {
    verifyInputTokens,
    audit: {
      overallScore: Number(overallScore.toFixed(4)),
      verifiedCount: verifiedClaims.filter((c) => c.verdict === 'verified').length,
      partialCount: verifiedClaims.filter((c) => c.verdict === 'partial').length,
      unsupportedCount: verifiedClaims.filter((c) => c.verdict === 'unsupported').length,
      verifyMs: Date.now() - startedAt,
      claims: verifiedClaims,
    },
  };
}

function estimateQueryCost(params) {
  const cost =
    (params.embeddingTokens / 1_000_000) * PRICING_PER_1M.embeddingInput +
    (params.rerankInputTokens / 1_000_000) * PRICING_PER_1M.rerankInput +
    (params.verifyInputTokens / 1_000_000) * PRICING_PER_1M.verifyInput +
    (params.llmInputTokens / 1_000_000) * PRICING_PER_1M.llmInput +
    (params.llmOutputTokens / 1_000_000) * PRICING_PER_1M.llmOutput;

  return {
    totalTokens:
      params.embeddingTokens +
      params.rerankInputTokens +
      params.verifyInputTokens +
      params.llmInputTokens +
      params.llmOutputTokens,
    estimatedCostUsd: Number(cost.toFixed(6)),
    pricingNote:
      'Rough estimate across Gemini Embedding 2, Decision 1 (rerank + claim verifier), and Gemini 4 Hydrogen.',
  };
}

// ============================================================================
// Express App & API Routes
// ============================================================================

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 5 * 1024 * 1024,
    files: 1,
  },
});

const RATE_WINDOW_MS = 60_000;
const MAX_REQUESTS_PER_WINDOW = 45;
const rateBucket = new Map();

function apiRateLimiter(req, res, next) {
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

  if (rateBucket.size > 2000) {
    for (const [k, list] of rateBucket.entries()) {
      if (list.every((ts) => now - ts >= RATE_WINDOW_MS)) {
        rateBucket.delete(k);
      }
    }
  }

  next();
}

function formatApiError(error, fallbackMessage) {
  const rawMessage = error?.message || fallbackMessage;

  if (
    rawMessage.includes('API_KEY_INVALID') ||
    rawMessage.includes('PERMISSION_DENIED') ||
    error?.status === 403
  ) {
    return {
      status: 502,
      message:
        'Gemini API authentication failed. Please verify the GEMINI_API_KEY environment variable.',
    };
  }

  if (rawMessage.includes('RESOURCE_EXHAUSTED') || error?.status === 429) {
    return {
      status: 429,
      message:
        'Gemini API rate limit reached. Wait a moment and retry, or check your API quota.',
    };
  }

  if (
    rawMessage.includes('UNAVAILABLE') ||
    rawMessage.includes('high demand') ||
    rawMessage.includes('"code":503') ||
    error?.status === 503
  ) {
    return {
      status: 503,
      message:
        'Gemini is experiencing a brief high-demand spike (503). Automatic retries were attempted—please try again in a few seconds.',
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

async function prepareDocumentChunks(input) {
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

export function createApiApp() {
  const app = express();
  app.set('trust proxy', 1);
  app.disable('x-powered-by');
  app.use(express.json({ limit: '6mb' }));

  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
    next();
  });

  app.use('/api', (req, res, next) => {
    const start = Date.now();
    res.on('finish', () => {
      console.log(
        `[API] ${req.method} ${req.originalUrl} -> ${res.statusCode} (${Date.now() - start}ms)`
      );
    });
    next();
  });

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      service: 'verbatim-lab',
      vectorStore: 'firebase-firestore',
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
      groqFallbackConfigured: Boolean(getGroqApiKey()),
      groqModels: {
        primary: GROQ_MODEL,
        fast: GROQ_FAST_MODEL,
      },
      timestamp: new Date().toISOString(),
    });
  });

  app.post('/api/rag/prepare-text', requireAuth, apiRateLimiter, async (req, res) => {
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
  });

  app.post(
    '/api/rag/prepare-file',
    requireAuth,
    apiRateLimiter,
    (req, res, next) => {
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
    async (req, res) => {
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

  app.post('/api/rag/prepare-sample', requireAuth, apiRateLimiter, async (_req, res) => {
    try {
      const preparedDocs = [];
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
  });

  app.post('/api/rag/embed-query', requireAuth, apiRateLimiter, async (req, res) => {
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
  });

  app.post('/api/rag/rerank-and-answer', requireAuth, apiRateLimiter, async (req, res) => {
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

      const safeCandidates = Array.isArray(candidates) ? candidates.slice(0, 16) : [];
      const safeTopN = Math.min(12, Math.max(1, Number(rerankTopN) || 4));
      const safeCutoff = Math.min(0.8, Math.max(0.1, Number(minRerankScore) || 0.28));
      const safeMode = retrievalMode === 'dense' ? 'dense' : 'hybrid';
      const safeAlpha = Math.min(1, Math.max(0.2, Number(hybridAlpha) || 0.65));

      const rerankStart = Date.now();
      const { reranked, rerankInputTokens, rerankModelUsed } = await rerankCandidates(
        queryStr,
        safeCandidates,
        safeTopN,
        safeCutoff
      );
      const rerankMs = Date.now() - rerankStart;

      const selectedContext = reranked.filter((c) => c.selectedForContext);

      let answer = '';
      let grounded = false;
      let citedIndices = [];
      let noAnswerReason;
      let llmInputTokens = 0;
      let llmOutputTokens = 0;
      let generateMs = 0;
      let verifyMs = 0;
      let verifyInputTokens = 0;
      let faithfulness = null;
      let llmModelUsed = ANSWER_MODEL;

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
        llmModelUsed = synth.modelUsed || ANSWER_MODEL;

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
      const sources = selectedContext.map((c) => ({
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

      res.json({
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
          rerankModel: rerankModelUsed || RERANK_MODEL,
          llmModel: llmModelUsed,
        },
      });
    } catch (error) {
      const formatted = formatApiError(error, 'Failed to rerank and answer query.');
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API route not found.' });
  });

  app.use((err, _req, res, _next) => {
    console.error('Unhandled Express API error:', err);
    const formatted = formatApiError(err, 'Internal server error.');
    if (!res.headersSent) {
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  return app;
}

const app = createApiApp();
export default app;
