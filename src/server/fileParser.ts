import path from 'node:path';
import type { SourceType } from '../shared/types.ts';

const ALLOWED_EXTENSIONS = new Set(['.txt', '.md', '.markdown', '.pdf']);
const ALLOWED_MIME_TYPES = new Set([
  'text/plain',
  'text/markdown',
  'text/x-markdown',
  'application/pdf',
  'application/octet-stream', // some browsers send octet-stream for .md files
]);

export interface ParsedUpload {
  text: string;
  sourceType: SourceType;
  safeFilename: string;
  defaultTitle: string;
}

export async function parseUploadedFile(
  buffer: Buffer,
  originalName: string,
  mimeType: string
): Promise<ParsedUpload> {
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
