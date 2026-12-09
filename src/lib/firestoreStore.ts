import {
  Timestamp,
  collection,
  doc,
  getDoc,
  getDocs,
  limit,
  query,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
  writeBatch,
} from 'firebase/firestore';
import { db, handleFirestoreError, OperationType } from './firebase.ts';
import type {
  DocumentChunkView,
  DocumentSummary,
  PreparedIngestPayload,
  QueryHistoryItem,
  RAGQueryResponse,
  SourceType,
  StoredVectorChunk,
} from '../shared/types.ts';

function timestampToIso(value: unknown): string {
  if (value instanceof Timestamp) {
    return value.toDate().toISOString();
  }
  if (typeof value === 'string') {
    return value;
  }
  return new Date().toISOString();
}

export async function syncUserProfile(uid: string, email: string): Promise<void> {
  const path = `users/${uid}`;
  const ref = doc(db, 'users', uid);
  try {
    const snap = await getDoc(ref);
    const safeEmail = (email || `${uid}@users.local`).slice(0, 254);
    if (!snap.exists()) {
      await setDoc(ref, {
        uid,
        email: safeEmail,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    } else if (snap.data()?.email !== safeEmail) {
      await updateDoc(ref, {
        email: safeEmail,
        updatedAt: serverTimestamp(),
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, path);
  }
}

export async function listUserDocuments(uid: string): Promise<DocumentSummary[]> {
  const path = `users/${uid}/documents`;
  try {
    const q = query(
      collection(db, 'users', uid, 'documents'),
      where('ownerId', '==', uid),
      limit(200)
    );
    const snap = await getDocs(q);
    const docs: DocumentSummary[] = snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        title: String(data.title ?? 'Untitled'),
        source: String(data.source ?? 'document.txt'),
        sourceType: (data.sourceType as SourceType) ?? 'paste',
        contentHash: String(data.contentHash ?? d.id),
        chunkSize: Number(data.chunkSize ?? 900),
        chunkOverlap: Number(data.chunkOverlap ?? 15),
        chunkCount: Number(data.chunkCount ?? 0),
        totalTokens: Number(data.totalTokens ?? 0),
        createdAt: timestampToIso(data.createdAt),
        updatedAt: timestampToIso(data.updatedAt),
      };
    });
    docs.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
    return docs;
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function listDocumentChunks(
  uid: string,
  documentId: string
): Promise<DocumentChunkView[]> {
  const path = `users/${uid}/chunks`;
  try {
    const q = query(
      collection(db, 'users', uid, 'chunks'),
      where('ownerId', '==', uid),
      limit(500)
    );
    const snap = await getDocs(q);
    const items: DocumentChunkView[] = [];
    for (const d of snap.docs) {
      const data = d.data();
      if (data.documentId !== documentId) continue;
      items.push({
        id: d.id,
        documentId: String(data.documentId),
        content: String(data.content ?? ''),
        section: String(data.section ?? 'Introduction'),
        position: Number(data.position ?? 0),
        charStart: Number(data.charStart ?? 0),
        charEnd: Number(data.charEnd ?? 0),
        tokenCount: Number(data.tokenCount ?? 0),
      });
    }
    items.sort((a, b) => a.position - b.position);
    return items;
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function fetchAllUserVectorChunks(
  uid: string
): Promise<StoredVectorChunk[]> {
  const path = `users/${uid}/chunks`;
  try {
    const q = query(
      collection(db, 'users', uid, 'chunks'),
      where('ownerId', '==', uid),
      limit(500)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        documentId: String(data.documentId ?? ''),
        title: String(data.title ?? 'Untitled'),
        source: String(data.source ?? 'document.txt'),
        section: String(data.section ?? 'Introduction'),
        position: Number(data.position ?? 0),
        charStart: Number(data.charStart ?? 0),
        charEnd: Number(data.charEnd ?? 0),
        tokenCount: Number(data.tokenCount ?? 0),
        content: String(data.content ?? ''),
        embedding: Array.isArray(data.embedding) ? (data.embedding as number[]) : [],
      };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

async function deleteChunksForDocument(uid: string, documentId: string): Promise<void> {
  const path = `users/${uid}/chunks`;
  try {
    const q = query(
      collection(db, 'users', uid, 'chunks'),
      where('ownerId', '==', uid),
      limit(500)
    );
    const snap = await getDocs(q);
    const matchingDocs = snap.docs.filter((d) => d.data().documentId === documentId);
    if (matchingDocs.length === 0) return;

    const batchSize = 400;
    for (let i = 0; i < matchingDocs.length; i += batchSize) {
      const batch = writeBatch(db);
      for (const chunkDoc of matchingDocs.slice(i, i + batchSize)) {
        batch.delete(chunkDoc.ref);
      }
      await batch.commit();
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}

export async function upsertPreparedDocument(
  uid: string,
  prepared: PreparedIngestPayload
): Promise<{ document: DocumentSummary; upsertedExisting: boolean }> {
  const docId = prepared.contentHash;
  const docPath = `users/${uid}/documents/${docId}`;
  const docRef = doc(db, 'users', uid, 'documents', docId);

  let upsertedExisting = false;
  try {
    const existingSnap = await getDoc(docRef);
    upsertedExisting = existingSnap.exists();
  } catch (error) {
    handleFirestoreError(error, OperationType.GET, docPath);
  }

  // Delete prior chunks before re-creating so chunk documents stay strictly immutable
  if (upsertedExisting) {
    await deleteChunksForDocument(uid, docId);
  }

  const safeTitle = prepared.title.trim().slice(0, 200) || 'Untitled Document';
  const safeSource = prepared.source.trim().slice(0, 200) || 'document.txt';

  try {
    const batch = writeBatch(db);

    if (upsertedExisting) {
      batch.update(docRef, {
        title: safeTitle,
        source: safeSource,
        sourceType: prepared.sourceType,
        chunkSize: prepared.chunkSize,
        chunkOverlap: prepared.chunkOverlap,
        chunkCount: prepared.chunks.length,
        totalTokens: prepared.totalTokens,
        updatedAt: serverTimestamp(),
      });
    } else {
      batch.set(docRef, {
        ownerId: uid,
        title: safeTitle,
        source: safeSource,
        sourceType: prepared.sourceType,
        contentHash: docId,
        chunkSize: prepared.chunkSize,
        chunkOverlap: prepared.chunkOverlap,
        chunkCount: prepared.chunks.length,
        totalTokens: prepared.totalTokens,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    }

    const firstBatchLimit = 350;
    const firstSlice = prepared.chunks.slice(0, firstBatchLimit);

    for (const chunk of firstSlice) {
      const chunkId = `${docId}_${chunk.position}`;
      const chunkRef = doc(db, 'users', uid, 'chunks', chunkId);
      batch.set(chunkRef, {
        ownerId: uid,
        documentId: docId,
        title: safeTitle,
        source: safeSource,
        section: chunk.section.slice(0, 150) || 'Introduction',
        position: chunk.position,
        charStart: chunk.charStart,
        charEnd: chunk.charEnd,
        tokenCount: chunk.tokenCount,
        content: chunk.content.slice(0, 16000),
        embedding: chunk.embedding,
        createdAt: serverTimestamp(),
      });
    }

    await batch.commit();

    // Commit remaining chunks in secondary batches if a very large document exceeded 350 chunks
    for (let i = firstBatchLimit; i < prepared.chunks.length; i += 350) {
      const nextBatch = writeBatch(db);
      for (const chunk of prepared.chunks.slice(i, i + 350)) {
        const chunkId = `${docId}_${chunk.position}`;
        const chunkRef = doc(db, 'users', uid, 'chunks', chunkId);
        nextBatch.set(chunkRef, {
          ownerId: uid,
          documentId: docId,
          title: safeTitle,
          source: safeSource,
          section: chunk.section.slice(0, 150) || 'Introduction',
          position: chunk.position,
          charStart: chunk.charStart,
          charEnd: chunk.charEnd,
          tokenCount: chunk.tokenCount,
          content: chunk.content.slice(0, 16000),
          embedding: chunk.embedding,
          createdAt: serverTimestamp(),
        });
      }
      await nextBatch.commit();
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, docPath);
  }

  const nowIso = new Date().toISOString();
  return {
    upsertedExisting,
    document: {
      id: docId,
      title: safeTitle,
      source: safeSource,
      sourceType: prepared.sourceType,
      contentHash: docId,
      chunkSize: prepared.chunkSize,
      chunkOverlap: prepared.chunkOverlap,
      chunkCount: prepared.chunks.length,
      totalTokens: prepared.totalTokens,
      createdAt: nowIso,
      updatedAt: nowIso,
    },
  };
}

export async function deleteUserDocument(
  uid: string,
  documentId: string
): Promise<void> {
  await deleteChunksForDocument(uid, documentId);
  const docPath = `users/${uid}/documents/${documentId}`;
  try {
    const batch = writeBatch(db);
    batch.delete(doc(db, 'users', uid, 'documents', documentId));
    await batch.commit();
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, docPath);
  }
}

export async function saveQueryLog(
  uid: string,
  response: RAGQueryResponse
): Promise<void> {
  const logId = `log_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const path = `users/${uid}/queryLogs/${logId}`;
  try {
    await setDoc(doc(db, 'users', uid, 'queryLogs', logId), {
      ownerId: uid,
      query: response.query.slice(0, 2000),
      answer: response.answer.slice(0, 12000),
      grounded: response.grounded,
      retrievedCount: response.retrievedChunks.length,
      rerankedCount: response.sources.length,
      totalLatencyMs: response.timings.totalMs,
      estimatedInputTokens:
        response.usage.embeddingTokens +
        response.usage.rerankInputTokens +
        response.usage.verifyInputTokens +
        response.usage.llmInputTokens,
      estimatedOutputTokens: response.usage.llmOutputTokens,
      estimatedCostUsd: response.usage.estimatedCostUsd,
      createdAt: serverTimestamp(),
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, path);
  }
}

export async function listRecentQueryLogs(uid: string): Promise<QueryHistoryItem[]> {
  const path = `users/${uid}/queryLogs`;
  try {
    const q = query(
      collection(db, 'users', uid, 'queryLogs'),
      where('ownerId', '==', uid),
      limit(50)
    );
    const snap = await getDocs(q);
    const items: QueryHistoryItem[] = snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        query: String(data.query ?? ''),
        answer: String(data.answer ?? ''),
        grounded: Boolean(data.grounded),
        retrievedCount: Number(data.retrievedCount ?? 0),
        rerankedCount: Number(data.rerankedCount ?? 0),
        totalLatencyMs: Number(data.totalLatencyMs ?? 0),
        estimatedInputTokens: Number(data.estimatedInputTokens ?? 0),
        estimatedOutputTokens: Number(data.estimatedOutputTokens ?? 0),
        estimatedCostUsd: Number(data.estimatedCostUsd ?? 0),
        createdAt: timestampToIso(data.createdAt),
      };
    });
    items.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
    return items.slice(0, 12);
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}
