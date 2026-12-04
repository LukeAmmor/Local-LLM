/**
 * The shapes of the data the backend sends (backend/app/api.py), written as
 * TypeScript types so the editor and the compiler check how we use them.
 */

export type Role = "employee" | "manager" | "admin";

/** A user as /api/me, /api/auth/login and /api/admin/users describe them. */
export interface Profile {
  username: string;
  full_name: string;
  role: Role;
  groups: string[]; // the user's own departments
  effective_groups: string[]; // what the access filter uses: groups + public (admin: every group)
}

export interface LoginResult {
  access_token: string;
  token_type: string;
  user: Profile;
}

/** A cited passage, in the "done" event of /api/ask. PDF: pages; DOCX: no pages, a section. */
export interface Source {
  number: number; // the [n] of the answer
  doc_id: string;
  title: string;
  section: string;
  page_start: number | null;
  page_end: number | null;
  language: string;
  text: string;
  rerank_score: number | null;
}

/** The last event of a successful answer stream. */
export interface DoneData {
  answer: string; // the checked answer (invalid citations removed)
  answered: boolean; // false for "I don't know"
  language: string;
  sources: Source[]; // cited passages only
  invalid_citations: number[];
  warnings: string[];
  timings: Record<string, number>;
  audit_id: number;
}

export interface DocumentInfo {
  doc_id: string;
  title: string;
  department: string;
  language: string;
  format: string; // "pdf" or "docx"
  page_count: number | null;
  source_url: string;
}

export interface AdminDocument extends DocumentInfo {
  allowed_groups: string[];
  chunks: number;
  indexed_at: string | null;
}

export interface Retrieved {
  chunk_id: string;
  doc_id: string;
  ranks: { dense?: number; sparse?: number };
  score: number;
  rerank_score: number | null;
}

export interface Passage {
  number: number;
  chunk_id: string;
  doc_id: string;
  cited: boolean;
}

export interface AuditEntry {
  id: number;
  created_at: string; // UTC
  username: string;
  role: Role;
  user_groups: string[];
  groups: string[];
  question: string;
  language: string;
  mode: string;
  reranked: boolean;
  retrieved: Retrieved[];
  passages: Passage[];
  answer: string | null;
  answered: boolean;
  status: "ok" | "error";
  error: string | null;
  seconds: number;
}

export interface AuditPage {
  total: number;
  entries: AuditEntry[];
}
