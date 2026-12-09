import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import {
  EMBEDDING_DIMENSIONS,
  type ClaimVerification,
  type FaithfulnessAudit,
  type RerankedChunk,
  type RetrievedChunk,
} from '../shared/types.ts';

export const EMBEDDING_MODEL = 'gemini-embedding-2';
export const RERANK_MODEL = 'gemini-decision-1';
export const ANSWER_MODEL = 'gemini-4-hydrogen';

// Approximate per-1M token pricing estimates (USD) for rough cost transparency
const PRICING_PER_1M = {
  embeddingInput: 0.15,
  rerankInput: 0.10,
  verifyInput: 0.10,
  llmInput: 0.15,
  llmOutput: 0.60,
};

function getApiKey(): string {
  const key = process.env.GEMINI_API_KEY;
  if (!key) {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Add it in Settings > Secrets.'
    );
  }
  return key;
}

let cachedAi: GoogleGenAI | null = null;
let cachedDecisionsAi: GoogleGenAI | null = null;

function getAiClient(): GoogleGenAI {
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

function getDecisionsClient(): GoogleGenAI {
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

function l2Normalize(vec: number[]): number[] {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(normSq);
  if (norm === 0) return vec;
  return vec.map((v) => v / norm);
}

export async function embedTexts(
  texts: string[],
  taskType: 'RETRIEVAL_DOCUMENT' | 'RETRIEVAL_QUERY'
): Promise<number[][]> {
  if (texts.length === 0) return [];
  const ai = getAiClient();
  const vectors: number[][] = [];
  const batchSize = 16;

  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    const result = await ai.models.embedContent({
      model: EMBEDDING_MODEL,
      contents: batch,
      config: {
        outputDimensionality: EMBEDDING_DIMENSIONS,
        taskType,
      },
    });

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
        const single = await ai.models.embedContent({
          model: EMBEDDING_MODEL,
          contents: item,
          config: {
            outputDimensionality: EMBEDDING_DIMENSIONS,
            taskType,
          },
        });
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

export interface RerankOutput {
  reranked: RerankedChunk[];
  rerankInputTokens: number;
}

export async function rerankCandidates(
  query: string,
  candidates: RetrievedChunk[],
  rerankTopN: number,
  minRerankScore: number
): Promise<RerankOutput> {
  if (candidates.length === 0) {
    return { reranked: [], rerankInputTokens: 0 };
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
      type: 'text' as const,
      text: `User Query:\n${query}\n\nRetrieved Passages:\n${passagesText}`,
    },
  ];

  const questions: Record<
    string,
    {
      type: 'score';
      instructions: string;
      criteria: string[];
    }
  > = {};

  for (let i = 0; i < candidates.length; i++) {
    questions[`chunk_${i}`] = {
      type: 'score',
      instructions: `How relevant is passage [CANDIDATE_${i}] to accurately answering the User Query? Judge strictly by whether [CANDIDATE_${i}] contains concrete evidence answering the User Query.`,
      criteria: RELEVANCE_RUBRIC,
    };
  }

  const response = await decisionsAi.decisions.create({
    model: RERANK_MODEL,
    input: inputBlocks,
    questions,
  });

  if (!response.answers) {
    throw new Error('Reranker returned no scores for the retrieved passages.');
  }

  const maxRubricIndex = RELEVANCE_RUBRIC.length - 1;
  const scored = candidates.map((chunk, idx) => {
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
      citationIndex: null as number | null,
    };
  });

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

  const rerankInputTokens =
    response.usage?.total_input_tokens ??
    Math.ceil((query.length + passagesText.length) / 4);

  return {
    reranked: scored,
    rerankInputTokens,
  };
}

export interface GroundedAnswerResult {
  answer: string;
  grounded: boolean;
  citedIndices: number[];
  noAnswerReason?: string;
  inputTokens: number;
  outputTokens: number;
}

export async function generateGroundedAnswer(
  query: string,
  contextChunks: RerankedChunk[]
): Promise<GroundedAnswerResult> {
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

  const response = await ai.models.generateContent({
    model: ANSWER_MODEL,
    contents: `Context Snippets:\n${contextBlock}\n\nQuestion:\n${query}`,
    config: {
      systemInstruction,
      responseMimeType: 'application/json',
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.LOW,
      },
      responseSchema: {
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
      },
    },
  });

  const rawJson = (response.text ?? '{}').trim();
  let parsed: {
    answer?: string;
    grounded?: boolean;
    citedIndices?: number[];
    noAnswerReason?: string;
  };

  try {
    parsed = JSON.parse(rawJson);
  } catch {
    throw new Error('The language model returned malformed JSON while synthesizing the answer.');
  }

  const validIndices = new Set(
    contextChunks
      .map((c) => c.citationIndex)
      .filter((n): n is number => typeof n === 'number')
  );

  const answerText =
    (parsed.answer ?? '').trim() ||
    'No answer could be generated from the indexed context.';
  const isGrounded = Boolean(parsed.grounded);

  const inlineMatches = Array.from(answerText.matchAll(/\[(\d+)\]/g)).map((m) =>
    Number(m[1])
  );
  const combinedCitations = Array.from(
    new Set([...(parsed.citedIndices ?? []), ...inlineMatches])
  )
    .filter((n) => validIndices.has(n))
    .sort((a, b) => a - b);

  const inputTokens =
    response.usageMetadata?.promptTokenCount ??
    Math.ceil((contextBlock.length + query.length + systemInstruction.length) / 4);
  const outputTokens =
    response.usageMetadata?.candidatesTokenCount ?? Math.ceil(answerText.length / 4);

  return {
    answer: answerText,
    grounded: isGrounded && combinedCitations.length > 0,
    citedIndices: isGrounded ? combinedCitations : [],
    noAnswerReason:
      !isGrounded || combinedCitations.length === 0
        ? parsed.noAnswerReason ||
          'The indexed snippets did not contain sufficient evidence to substantiate an answer.'
        : undefined,
    inputTokens,
    outputTokens,
  };
}

/**
 * Extracts individual factual claims/sentences from a grounded answer for NLI entailment checks.
 */
function extractClaims(answer: string): string[] {
  const lines = answer
    .split(/\n+/)
    .map((l) => l.replace(/^[-*•]\s+/, '').trim())
    .filter(Boolean);

  const claims: string[] = [];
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

/**
 * Calibrated Claim-Level Faithfulness Verifier using Gemini Decision 1 (`noul`) in ONE
 * batched zero-output-token call. Audits every sentence against the provided source snippets.
 */
export async function verifyAnswerClaims(
  answer: string,
  contextChunks: RerankedChunk[]
): Promise<{ audit: FaithfulnessAudit | null; verifyInputTokens: number }> {
  const claims = extractClaims(answer);
  if (claims.length === 0 || contextChunks.length === 0) {
    return { audit: null, verifyInputTokens: 0 };
  }

  const startedAt = Date.now();
  const decisionsAi = getDecisionsClient();

  const evidenceBlock = contextChunks
    .map(
      (c) =>
        `[${c.citationIndex}] (${c.source} · ${c.section})\n${c.content}`
    )
    .join('\n\n---\n\n');

  const claimsBlock = claims
    .map((claim, idx) => `CLAIM_${idx}: ${claim}`)
    .join('\n');

  const questions: Record<
    string,
    {
      type: 'noul';
      instructions: string;
      criteria: { true_description: string; false_description: string };
    }
  > = {};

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

  const response = await decisionsAi.decisions.create({
    model: RERANK_MODEL,
    input: [
      {
        type: 'text',
        text: `Evidence Passages:\n${evidenceBlock}\n\nClaims to Verify:\n${claimsBlock}`,
      },
    ],
    questions,
  });

  if (!response.answers) {
    return { audit: null, verifyInputTokens: 0 };
  }

  const validIndices = new Set(
    contextChunks
      .map((c) => c.citationIndex)
      .filter((n): n is number => typeof n === 'number')
  );

  const verifiedClaims: ClaimVerification[] = claims.map((claim, idx) => {
    const ans = response.answers?.[`claim_${idx}`];
    const prob = ans && ans.type === 'noul' ? ans.noul : 0;
    const confidence = ans && ans.type === 'noul' ? ans.confidence : 0;
    const verdict: ClaimVerification['verdict'] =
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

  const verifyInputTokens =
    response.usage?.total_input_tokens ??
    Math.ceil((evidenceBlock.length + claimsBlock.length) / 4);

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

export function estimateQueryCost(params: {
  embeddingTokens: number;
  rerankInputTokens: number;
  verifyInputTokens: number;
  llmInputTokens: number;
  llmOutputTokens: number;
}): { totalTokens: number; estimatedCostUsd: number; pricingNote: string } {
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
