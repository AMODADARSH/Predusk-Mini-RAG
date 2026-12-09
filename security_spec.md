# Verbatim Lab — Firestore Security Specification

## 1. Data Invariants
1. **Strict Per-User Isolation (PII & Corpus):** Every document under `/users/{userId}` and its subcollections (`documents`, `chunks`, `queryLogs`) is readable and writable exclusively by its authenticated owner (`request.auth.uid == userId`), explicitly allowing Firebase Anonymous guest sessions (`sign_in_provider == 'anonymous'`) and email-verified accounts (`email_verified == true`), while blocking unverified email/password accounts.
2. **Identity Integrity:** `ownerId` (or `uid` on profile) in every incoming payload MUST equal `request.auth.uid` and remain immutable on update.
3. **Referential & Batch Atomicity:** Every `VectorChunk` created under `/users/{userId}/chunks/{chunkId}` MUST reference an existing or same-batch parent `IndexedDocument` via `existsAfter(/databases/$(database)/documents/users/$(userId)/documents/$(incoming().documentId))`.
4. **Vector Dimensionality Guard:** Every `VectorChunk.embedding` MUST be a list of strictly `768` numbers (`size() == 768 && embedding[0] is number`).
5. **Temporal Integrity:** `createdAt` on create and `updatedAt` on update MUST equal `request.time`; `createdAt` is immutable after creation.
6. **Zero Shadow Fields & Bounded Sizes:** Every entity enforces `hasAll` + `hasOnly` on create, `affectedKeys().hasOnly(...)` on update, `isValidId` on single-doc path variables, and explicit `.size()` caps on every string and array.

## 2. The "Dirty Dozen" Adversarial Payloads (All Must Return PERMISSION_DENIED)
1. **Cross-User PII Read:** Authenticated user B attempts `get(/users/userA)` -> DENIED.
2. **Unverified Email Write:** Non-anonymous user with `email_verified: false` attempts to create a document -> DENIED.
3. **Identity Spoofing on Create:** User A writes `/users/userA/documents/{hash}` with `ownerId: "userB"` -> DENIED.
4. **Shadow / Ghost Field Injection:** User A creates a document with extra field `isAdmin: true` -> DENIED.
5. **Oversized Document ID Poisoning:** User A writes `/users/userA/documents/${'a'.repeat(300)}` -> DENIED.
6. **Orphaned Vector Chunk Write:** User A creates a chunk referencing a non-existent `documentId` -> DENIED.
7. **Corrupted Vector Dimensionality:** User A creates a chunk with `embedding: [0.1, 0.2]` (length != 768) -> DENIED.
8. **Type Poisoning on Embedding:** User A creates a chunk with `embedding: ["bad", ...]` (768 strings) -> DENIED.
9. **Immutable Field Tampering:** User A updates `contentHash` or `createdAt` on an existing `IndexedDocument` -> DENIED.
10. **Client-Forged Timestamp:** User A creates a `QueryLog` with a backdated `createdAt` != `request.time` -> DENIED.
11. **Query Log Mutation:** User A attempts `update` on an immutable `QueryLog` document -> DENIED.
12. **Blanket Cross-User List Scraping:** User B attempts `list` on `/users/userA/chunks` -> DENIED.
