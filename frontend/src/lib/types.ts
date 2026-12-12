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
  chunk_id?: string; // missing in chats saved before step 7.5: their pages have no marks
  doc_id: string;
  title: string;
  section: string;
  page_start: number | null;
  page_end: number | null;
  language: string;
  text: string;
  rerank_score: number | null;
}

/** The chat memory, in estimated tokens (characters / 3, backend/app/memory.py). */
export interface Memory {
  used: number;
  limit: number;
}

/** The chat state after an answer: its memory, and whether the answer locked it. */
export interface ChatState {
  id: number;
  locked: boolean;
  memory: Memory;
}

/** The last event of a successful answer stream. */
export interface DoneData {
  answer: string; // the checked answer (invalid citations removed)
  answered: boolean; // false for "I don't know"
  language: string;
  rewritten_question: string | null; // follow-ups: the standalone question that was searched
  sources: Source[]; // cited passages only
  invalid_citations: number[];
  warnings: string[];
  timings: Record<string, number>;
  audit_id: number;
  chat: ChatState | null; // null if the chat was deleted while the question ran
}

/** A chat in the sidebar list (GET /api/chats). */
export interface ChatSummary {
  id: number;
  title: string;
  created_at: string; // UTC
  updated_at: string; // UTC, last question: the list is sorted by it
  locked: boolean;
}

/** One question and its answer, as stored in a chat. */
export interface Turn {
  id: number;
  created_at: string;
  question: string;
  rewritten_question: string | null;
  answer: string | null; // null when the question failed
  answered: boolean;
  language: string;
  sources: Source[];
  invalid_citations: number[];
  status: "ok" | "error";
  seconds: number;
  audit_id: number | null;
}

/** A whole chat (GET /api/chats/{id}). */
export interface ChatDetail extends ChatSummary {
  summary: string | null; // the summary of the chat it continues ("New chat with summary")
  continued_from: number | null;
  memory: Memory;
  turns: Turn[];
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
  chat_id: number | null;
  rewritten_question: string | null;
  prompt_tokens: number | null; // answer call (null: the LLM was not called)
  answer_tokens: number | null;
  rewrite_prompt_tokens: number | null; // follow-ups: the rewrite prompt, which holds the chat memory
  search_text: string | null; // follow-ups: what the search embedded (previous question + rewritten one)
}

export interface AuditPage {
  total: number;
  entries: AuditEntry[];
}
