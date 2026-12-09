import React, { useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  FileText,
  Search,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { DocumentChunkView, DocumentSummary } from '../shared/types.ts';

interface CorpusWorkspaceProps {
  documents: DocumentSummary[];
  loadingDocs: boolean;
  seedingSample: boolean;
  onIngestText: (payload: {
    title: string;
    source: string;
    text: string;
    chunkSize: number;
    chunkOverlap: number;
  }) => Promise<{ document: DocumentSummary; upsertedExisting: boolean; ingestLatencyMs: number }>;
  onUploadFile: (payload: {
    file: File;
    title: string;
    chunkSize: number;
    chunkOverlap: number;
  }) => Promise<{ document: DocumentSummary; upsertedExisting: boolean; ingestLatencyMs: number }>;
  onSeedSample: () => Promise<void>;
  onDeleteDocument: (documentId: string) => Promise<void>;
  onFetchChunks: (documentId: string) => Promise<DocumentChunkView[]>;
}

export function CorpusWorkspace({
  documents,
  loadingDocs,
  seedingSample,
  onIngestText,
  onUploadFile,
  onSeedSample,
  onDeleteDocument,
  onFetchChunks,
}: CorpusWorkspaceProps) {
  const [mode, setMode] = useState<'paste' | 'upload'>('paste');
  const [title, setTitle] = useState('');
  const [source, setSource] = useState('');
  const [text, setText] = useState('');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [chunkSize, setChunkSize] = useState(900);
  const [chunkOverlap, setChunkOverlap] = useState(15);

  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState<{
    type: 'success' | 'error';
    message: string;
  } | null>(null);

  const [searchTerm, setSearchTerm] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [inspectingDoc, setInspectingDoc] = useState<DocumentSummary | null>(null);
  const [chunks, setChunks] = useState<DocumentChunkView[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const filteredDocuments = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter(
      (doc) =>
        doc.title.toLowerCase().includes(q) ||
        doc.source.toLowerCase().includes(q) ||
        doc.sourceType.toLowerCase().includes(q)
    );
  }, [documents, searchTerm]);

  const estimatedPasteTokens = useMemo(
    () => (text.trim() ? Math.ceil(text.trim().length / 4) : 0),
    [text]
  );

  const estimatedPasteChunks = useMemo(() => {
    if (estimatedPasteTokens === 0) return 0;
    const step = Math.max(100, Math.floor(chunkSize * (1 - chunkOverlap / 100)));
    return Math.max(1, Math.ceil(estimatedPasteTokens / step));
  }, [estimatedPasteTokens, chunkSize, chunkOverlap]);

  const handlePasteSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    setFeedback(null);
    setSubmitting(true);

    try {
      const res = await onIngestText({
        title: title.trim() || 'Pasted Note',
        source: source.trim() || 'pasted-text.txt',
        text,
        chunkSize,
        chunkOverlap,
      });

      setFeedback({
        type: 'success',
        message: `${
          res.upsertedExisting ? 'Updated existing document' : 'Indexed'
        } "${res.document.title}" — ${res.document.chunkCount} chunks (${res.document.totalTokens.toLocaleString()} est. tokens) in ${res.ingestLatencyMs} ms.`,
      });
      setTitle('');
      setSource('');
      setText('');
    } catch (err) {
      setFeedback({
        type: 'error',
        message: err instanceof Error ? err.message : 'Failed to ingest text.',
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleFileSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    setFeedback(null);
    setSubmitting(true);

    try {
      const res = await onUploadFile({
        file: selectedFile,
        title: title.trim(),
        chunkSize,
        chunkOverlap,
      });

      setFeedback({
        type: 'success',
        message: `${
          res.upsertedExisting ? 'Updated existing document' : 'Indexed'
        } "${res.document.title}" (${res.document.source}) — ${res.document.chunkCount} chunks in ${res.ingestLatencyMs} ms.`,
      });
      setSelectedFile(null);
      setTitle('');
      if (fileInputRef.current) fileInputRef.current.value = '';
    } catch (err) {
      setFeedback({
        type: 'error',
        message: err instanceof Error ? err.message : 'Failed to upload file.',
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleInspect = async (doc: DocumentSummary) => {
    setInspectingDoc(doc);
    setLoadingChunks(true);
    setChunks([]);
    try {
      const loaded = await onFetchChunks(doc.id);
      setChunks(loaded);
    } catch (err) {
      setFeedback({
        type: 'error',
        message: err instanceof Error ? err.message : 'Failed to load chunks.',
      });
    } finally {
      setLoadingChunks(false);
    }
  };

  const handleConfirmDelete = async (docId: string) => {
    setDeletingId(docId);
    setFeedback(null);
    try {
      await onDeleteDocument(docId);
      if (inspectingDoc?.id === docId) {
        setInspectingDoc(null);
        setChunks([]);
      }
      setConfirmDeleteId(null);
    } catch (err) {
      setFeedback({
        type: 'error',
        message: err instanceof Error ? err.message : 'Failed to delete document.',
      });
    } finally {
      setDeletingId(null);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      setSelectedFile(file);
      if (!title.trim()) {
        setTitle(file.name.replace(/\.[^.]+$/, '').replace(/[-_]+/g, ' '));
      }
    }
  };

  return (
    <div className="space-y-8">
      {/* Ingestion Composer */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Ingest Knowledge into Cloud Firestore
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Chunks are embedded at 768 dimensions and deduplicated by SHA-256 content hash.
            </p>
          </div>

          <div className="flex items-center gap-3 self-start sm:self-auto">
            <div className="inline-flex items-center p-1 bg-slate-100 rounded-lg">
              <button
                type="button"
                onClick={() => setMode('paste')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  mode === 'paste'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Paste Text
              </button>
              <button
                type="button"
                onClick={() => setMode('upload')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  mode === 'upload'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Upload File
              </button>
            </div>

            <button
              type="button"
              onClick={onSeedSample}
              disabled={seedingSample || submitting}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-indigo-700 bg-indigo-50 hover:bg-indigo-100 border border-indigo-200 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {seedingSample ? 'Seeding...' : 'Load Sample Corpus'}
            </button>
          </div>
        </div>

        {/* Chunking Configuration Strip */}
        <div className="mt-5 p-4 bg-slate-50 border border-slate-200 rounded-lg grid grid-cols-1 md:grid-cols-2 gap-6">
          <label className="block">
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Target Chunk Size</span>
              <span className="font-mono text-slate-900 tabular-nums">
                {chunkSize} tokens
              </span>
            </div>
            <input
              type="range"
              min={300}
              max={1200}
              step={50}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              className="w-full accent-indigo-600 cursor-pointer"
            />
            <span className="text-[11px] text-slate-500">
              Recommended range: 800–1,200 tokens (heading and paragraph aware)
            </span>
          </label>

          <label className="block">
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Chunk Overlap</span>
              <span className="font-mono text-slate-900 tabular-nums">
                {chunkOverlap}% (~{Math.round((chunkSize * chunkOverlap) / 100)} tokens)
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={30}
              step={5}
              value={chunkOverlap}
              onChange={(e) => setChunkOverlap(Number(e.target.value))}
              className="w-full accent-indigo-600 cursor-pointer"
            />
            <span className="text-[11px] text-slate-500">
              Recommended range: 10–15% to preserve boundary context
            </span>
          </label>
        </div>

        {mode === 'paste' ? (
          <form onSubmit={handlePasteSubmit} className="mt-5 space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1.5">
                  Document Title
                </label>
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="e.g., Retrieval Architecture Notes"
                  className="w-full px-3.5 py-2 text-sm text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-600 focus:ring-2 focus:ring-indigo-600/15"
                  disabled={submitting}
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1.5">
                  Source Identifier
                </label>
                <input
                  type="text"
                  value={source}
                  onChange={(e) => setSource(e.target.value)}
                  placeholder="e.g., architecture-notes.md"
                  className="w-full px-3.5 py-2 text-sm font-mono text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-600 focus:ring-2 focus:ring-indigo-600/15"
                  disabled={submitting}
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label className="text-xs font-medium text-slate-700">
                  Document Text (Markdown headings are captured as citation sections)
                </label>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  {estimatedPasteTokens.toLocaleString()} est. tokens · ~{estimatedPasteChunks}{' '}
                  {estimatedPasteChunks === 1 ? 'chunk' : 'chunks'}
                </span>
              </div>
              <textarea
                rows={7}
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Paste articles, specifications, design docs, or meeting notes here..."
                className="w-full px-3.5 py-2.5 text-sm text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-600 focus:ring-2 focus:ring-indigo-600/15 leading-relaxed"
                disabled={submitting}
              />
            </div>

            <div className="flex items-center justify-end gap-3">
              <button
                type="submit"
                disabled={submitting || text.trim().length < 20}
                className="px-5 py-2 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {submitting ? 'Chunking & Embedding...' : 'Index Text'}
              </button>
            </div>
          </form>
        ) : (
          <form onSubmit={handleFileSubmit} className="mt-5 space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">
                Optional Display Title
              </label>
              <input
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Leave blank to derive title from filename"
                className="w-full px-3.5 py-2 text-sm text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-600 focus:ring-2 focus:ring-indigo-600/15"
                disabled={submitting}
              />
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={`border border-dashed rounded-xl p-8 text-center transition-colors cursor-pointer ${
                isDragging
                  ? 'border-indigo-500 bg-indigo-50/50'
                  : 'border-slate-300 bg-slate-50/60 hover:border-slate-400'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,.md,.markdown,.pdf,text/plain,text/markdown,application/pdf"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0] ?? null;
                  setSelectedFile(file);
                  if (file && !title.trim()) {
                    setTitle(file.name.replace(/\.[^.]+$/, '').replace(/[-_]+/g, ' '));
                  }
                }}
              />
              <Upload className="w-6 h-6 text-slate-400 mx-auto mb-2.5" />
              {selectedFile ? (
                <div>
                  <p className="text-sm font-medium text-slate-900">{selectedFile.name}</p>
                  <p className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
                    {(selectedFile.size / 1024).toFixed(1)} KB · Click or drop another file to replace
                  </p>
                </div>
              ) : (
                <div>
                  <p className="text-sm font-medium text-slate-800">
                    Drop a file here or click to browse
                  </p>
                  <p className="text-xs text-slate-500 mt-1">
                    Supports .txt, .md, and text-based .pdf files up to 5 MB
                  </p>
                </div>
              )}
            </div>

            <div className="flex items-center justify-end gap-3">
              {selectedFile && (
                <button
                  type="button"
                  onClick={() => {
                    setSelectedFile(null);
                    if (fileInputRef.current) fileInputRef.current.value = '';
                  }}
                  className="px-4 py-2 text-sm font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                >
                  Clear
                </button>
              )}
              <button
                type="submit"
                disabled={submitting || !selectedFile}
                className="px-5 py-2 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {submitting ? 'Parsing & Embedding...' : 'Upload & Index'}
              </button>
            </div>
          </form>
        )}

        {feedback && (
          <div
            role={feedback.type === 'error' ? 'alert' : 'status'}
            className={`mt-5 px-4 py-3 text-sm rounded-lg border flex items-start gap-2.5 ${
              feedback.type === 'success'
                ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                : 'bg-red-50 border-red-200 text-red-800'
            }`}
          >
            {feedback.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0 text-emerald-600" />
            ) : (
              <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" />
            )}
            <span>{feedback.message}</span>
          </div>
        )}
      </section>

      {/* Indexed Documents Table */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Indexed Documents ({documents.length})
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Stored in Cloud Firestore with 768-dimensional L2-normalized embedding vectors.
            </p>
          </div>
          <div className="relative w-full sm:w-64">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter documents..."
              className="w-full pl-8 pr-3 py-1.5 text-xs text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-600"
            />
          </div>
        </div>

        {loadingDocs ? (
          <div className="py-6 space-y-3 animate-pulse">
            <div className="h-9 bg-slate-100 rounded" />
            <div className="h-9 bg-slate-100 rounded" />
            <div className="h-9 bg-slate-100 rounded" />
          </div>
        ) : filteredDocuments.length === 0 ? (
          <div className="py-12 text-center">
            <FileText className="w-6 h-6 text-slate-300 mx-auto mb-2.5" />
            <p className="text-sm font-medium text-slate-700">
              {documents.length === 0
                ? 'Your vector corpus is empty'
                : 'No documents match your filter'}
            </p>
            <p className="text-xs text-slate-500 mt-1">
              {documents.length === 0
                ? 'Paste text above, upload a file, or load the 3-document sample corpus.'
                : 'Try clearing the filter input.'}
            </p>
          </div>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                  <th className="py-2.5 pr-4">Document & Source</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">Chunks</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">Tokens</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">Strategy</th>
                  <th className="py-2.5 pl-3 text-right whitespace-nowrap">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredDocuments.map((doc) => (
                  <tr key={doc.id} className="hover:bg-slate-50/70">
                    <td className="py-3 pr-4">
                      <div className="font-medium text-slate-900">{doc.title}</div>
                      <div className="text-xs text-slate-500 mt-0.5 tabular-nums">
                        <span className="font-mono text-slate-700">{doc.source}</span>
                        <span aria-hidden="true"> · </span>
                        <span>{doc.sourceType.toUpperCase()}</span>
                        <span aria-hidden="true"> · </span>
                        <span>SHA {doc.contentHash.slice(0, 8)}</span>
                      </div>
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-xs text-slate-800 tabular-nums">
                      {doc.chunkCount}
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-xs text-slate-800 tabular-nums">
                      {doc.totalTokens.toLocaleString()}
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-xs text-slate-600 tabular-nums whitespace-nowrap">
                      {doc.chunkSize}t / {doc.chunkOverlap}%
                    </td>
                    <td className="py-3 pl-3 text-right whitespace-nowrap">
                      {confirmDeleteId === doc.id ? (
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            disabled={deletingId === doc.id}
                            onClick={() => void handleConfirmDelete(doc.id)}
                            className="px-2.5 py-1 text-xs font-medium text-white bg-red-600 hover:bg-red-700 rounded cursor-pointer"
                          >
                            {deletingId === doc.id ? 'Deleting...' : 'Confirm'}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteId(null)}
                            className="px-2 py-1 text-xs text-slate-600 hover:text-slate-900 cursor-pointer"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => void handleInspect(doc)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 hover:text-indigo-700 hover:bg-indigo-50 rounded transition-colors cursor-pointer"
                          >
                            <Eye className="w-3.5 h-3.5" />
                            Chunks
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteId(doc.id)}
                            className="inline-flex items-center gap-1 px-2 py-1 text-xs text-slate-500 hover:text-red-700 hover:bg-red-50 rounded transition-colors cursor-pointer"
                            aria-label={`Delete ${doc.title}`}
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Chunk Inspector Panel */}
      {inspectingDoc && (
        <section className="border border-slate-200 rounded-xl bg-white p-6">
          <div className="flex items-start justify-between gap-4 pb-4 border-b border-slate-100">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Stored Chunks — {inspectingDoc.title}
              </h3>
              <p className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                {inspectingDoc.source} · {inspectingDoc.chunkCount} chunks · window{' '}
                {inspectingDoc.chunkSize} tokens ({inspectingDoc.chunkOverlap}% overlap)
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setInspectingDoc(null);
                setChunks([]);
              }}
              className="p-1.5 text-slate-500 hover:text-slate-900 hover:bg-slate-100 rounded-lg cursor-pointer"
              aria-label="Close chunk inspector"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {loadingChunks ? (
            <div className="py-6 space-y-3 animate-pulse">
              <div className="h-16 bg-slate-100 rounded" />
              <div className="h-16 bg-slate-100 rounded" />
            </div>
          ) : (
            <div className="mt-4 divide-y divide-slate-200">
              {chunks.map((chunk) => (
                <div key={chunk.id} className="py-4 first:pt-0 last:pb-0">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 mb-2 tabular-nums">
                    <div className="font-medium text-slate-900">
                      Chunk #{chunk.position + 1} · {chunk.section}
                    </div>
                    <div className="font-mono">
                      chars {chunk.charStart}–{chunk.charEnd} · {chunk.tokenCount} tokens
                    </div>
                  </div>
                  <p className="text-sm text-slate-700 leading-relaxed whitespace-pre-line">
                    {chunk.content}
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
