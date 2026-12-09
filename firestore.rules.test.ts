/**
 * Security Rules Verification Specification (Dirty Dozen Test Cases)
 * Documents the 12 adversarial payloads rejected by firestore.rules.
 */

export interface DirtyDozenTestCase {
  id: number;
  name: string;
  operation: 'get' | 'list' | 'create' | 'update' | 'delete';
  path: string;
  actorUid: string;
  emailVerified: boolean;
  payload?: Record<string, unknown>;
  expectedResult: 'PERMISSION_DENIED';
}

const VALID_HASH = 'a'.repeat(64);
const VALID_VECTOR = Array.from({ length: 768 }, () => 0.01);

export const DIRTY_DOZEN_CASES: DirtyDozenTestCase[] = [
  {
    id: 1,
    name: 'Cross-User PII Read',
    operation: 'get',
    path: '/users/userA',
    actorUid: 'userB',
    emailVerified: true,
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 2,
    name: 'Unverified Email Write',
    operation: 'create',
    path: `/users/userA/documents/${VALID_HASH}`,
    actorUid: 'userA',
    emailVerified: false,
    payload: { ownerId: 'userA', contentHash: VALID_HASH },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 3,
    name: 'Identity Spoofing on Create',
    operation: 'create',
    path: `/users/userA/documents/${VALID_HASH}`,
    actorUid: 'userA',
    emailVerified: true,
    payload: { ownerId: 'userB', contentHash: VALID_HASH },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 4,
    name: 'Shadow Ghost Field Injection',
    operation: 'create',
    path: `/users/userA/documents/${VALID_HASH}`,
    actorUid: 'userA',
    emailVerified: true,
    payload: { ownerId: 'userA', contentHash: VALID_HASH, isAdmin: true },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 5,
    name: 'Oversized Document ID Poisoning',
    operation: 'create',
    path: `/users/userA/documents/${'x'.repeat(250)}`,
    actorUid: 'userA',
    emailVerified: true,
    payload: { ownerId: 'userA' },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 6,
    name: 'Orphaned Vector Chunk Write',
    operation: 'create',
    path: `/users/userA/chunks/${VALID_HASH}_0`,
    actorUid: 'userA',
    emailVerified: true,
    payload: {
      ownerId: 'userA',
      documentId: 'b'.repeat(64),
      embedding: VALID_VECTOR,
    },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 7,
    name: 'Corrupted Vector Dimensionality',
    operation: 'create',
    path: `/users/userA/chunks/${VALID_HASH}_0`,
    actorUid: 'userA',
    emailVerified: true,
    payload: {
      ownerId: 'userA',
      documentId: VALID_HASH,
      embedding: [0.1, 0.2],
    },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 8,
    name: 'Type Poisoning on Embedding',
    operation: 'create',
    path: `/users/userA/chunks/${VALID_HASH}_0`,
    actorUid: 'userA',
    emailVerified: true,
    payload: {
      ownerId: 'userA',
      documentId: VALID_HASH,
      embedding: Array.from({ length: 768 }, () => 'not-a-number'),
    },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 9,
    name: 'Immutable Field Tampering',
    operation: 'update',
    path: `/users/userA/documents/${VALID_HASH}`,
    actorUid: 'userA',
    emailVerified: true,
    payload: { contentHash: 'c'.repeat(64) },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 10,
    name: 'Client-Forged Timestamp',
    operation: 'create',
    path: '/users/userA/queryLogs/log_1',
    actorUid: 'userA',
    emailVerified: true,
    payload: { ownerId: 'userA', createdAt: '2020-01-01T00:00:00Z' },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 11,
    name: 'Immutable Query Log Mutation',
    operation: 'update',
    path: '/users/userA/queryLogs/log_1',
    actorUid: 'userA',
    emailVerified: true,
    payload: { grounded: true },
    expectedResult: 'PERMISSION_DENIED',
  },
  {
    id: 12,
    name: 'Blanket Cross-User List Scraping',
    operation: 'list',
    path: '/users/userA/chunks',
    actorUid: 'userB',
    emailVerified: true,
    expectedResult: 'PERMISSION_DENIED',
  },
];
