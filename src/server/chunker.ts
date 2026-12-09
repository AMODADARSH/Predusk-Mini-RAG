import crypto from 'node:crypto';

export interface TextChunk {
  content: string;
  section: string;
  position: number;
  charStart: number;
  charEnd: number;
  tokenCount: number;
}

export interface ChunkingOptions {
  chunkSizeTokens?: number; // Default 900 (assessment guideline: 800-1200)
  overlapPercent?: number; // Default 15 (assessment guideline: 10-15%)
}

export function estimateTokens(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  // ~4 characters per token for English technical prose
  return Math.max(1, Math.ceil(trimmed.length / 4));
}

export function normalizeText(raw: string): string {
  return raw
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .replace(/\u0000/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function computeContentHash(normalizedText: string): string {
  return crypto.createHash('sha256').update(normalizedText, 'utf8').digest('hex');
}

function detectHeading(paragraph: string): string | null {
  const firstLine = paragraph.split('\n')[0]?.trim() || '';
  const mdMatch = firstLine.match(/^#{1,4}\s+(.+)$/);
  if (mdMatch) {
    return mdMatch[1].trim().slice(0, 120);
  }
  // Numbered section heading like "1. Overview" or "Section 2: Retrieval" on a short single line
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

function splitLongParagraph(text: string, maxChars: number): string[] {
  if (text.length <= maxChars) return [text];

  const sentences = text.split(/(?<=[.!?])\s+(?=[A-Z0-9\[(])/);
  const pieces: string[] = [];
  let current = '';

  for (const sentence of sentences) {
    if (sentence.length > maxChars) {
      if (current.trim()) {
        pieces.push(current.trim());
        current = '';
      }
      // Hard word-boundary split for extra-long unbroken text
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

export function chunkDocumentText(
  rawText: string,
  options: ChunkingOptions = {}
): TextChunk[] {
  const normalized = normalizeText(rawText);
  if (!normalized) return [];

  const targetTokens = Math.min(1500, Math.max(200, options.chunkSizeTokens ?? 900));
  const overlapPct = Math.min(35, Math.max(0, options.overlapPercent ?? 15));

  const maxChars = targetTokens * 4;
  const overlapChars = Math.floor(maxChars * (overlapPct / 100));

  // Break into paragraphs while tracking char offsets and active section headings
  const blocks: Array<{ text: string; section: string; charStart: number; charEnd: number }> = [];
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

  const chunks: TextChunk[] = [];
  let i = 0;

  while (i < blocks.length) {
    let chunkText = '';
    const chunkStart = blocks[i].charStart;
    let chunkEnd = blocks[i].charEnd;
    let primarySection = blocks[i].section;
    const startBlockIdx = i;

    // Prefer non-heading content's section if the first block is a heading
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

    // Rewind pointer to achieve ~overlapChars overlap while ensuring forward progress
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
