/**
 * Calls to the Folio backend (FastAPI, under /api; Vite or nginx forwards them).
 *
 * Every call except login sends the user's token in the Authorization
 * header. An error answer becomes an ApiError that carries the HTTP status;
 * no answer at all (fetch() itself failed: the web server is stopped,
 * or the network is down) becomes a NetworkError.
 * A 401 (token expired, or user deleted) is also reported to the listener
 * that App.tsx registers, which signs out the account of that token: one
 * place handles it, whichever page made the call.
 * The answer stream of /api/ask is read in sse.ts.
 */
import type { AdminDocument, AuditPage, ChatDetail, ChatSummary, DocumentInfo, LoginResult, Profile } from "./types";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** fetch() itself failed: no HTTP answer at all. With a stopped backend the web server still answers (HTTP 500 from Vite, 502 from nginx). */
export class NetworkError extends Error {
  constructor() {
    super("The web server cannot be reached. Check that it is running (npm run dev, or docker compose), then try again.");
  }
}

/**
 * fetch(), with its own failure turned into a NetworkError. Only that case:
 * fetch() rejects with a TypeError when no answer comes; a cancelled call (an
 * AbortError) is passed on unchanged.
 */
export async function send(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (error) {
    if (error instanceof TypeError) throw new NetworkError();
    throw error;
  }
}

/** The backend's error message ({"detail": "..."}), or the HTTP status. */
export async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    // not JSON
  }
  if (response.status >= 500) return `The server failed or is not running (HTTP ${response.status}).`;
  return `HTTP ${response.status}`;
}

/** A readable message for any error of a call. */
export function describeError(error: unknown): string {
  if (error instanceof ApiError || error instanceof NetworkError) return error.message;
  return String(error); // anything else keeps its name ("TypeError: ..."): a bug here, not a server problem
}

let unauthorizedListener: ((token: string) => void) | null = null;

export function setUnauthorizedListener(listener: (token: string) => void): void {
  unauthorizedListener = listener;
}

/** Throw an ApiError for an error answer (after telling the listener about a refused token). */
export async function checkResponse(response: Response, token: string | null): Promise<void> {
  if (response.ok) return;
  if (response.status === 401 && token) unauthorizedListener?.(token); // not for a wrong password at login
  throw new ApiError(response.status, await errorMessage(response));
}

async function call(path: string, token: string | null, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body) headers.set("Content-Type", "application/json");
  const response = await send(`/api${path}`, { ...init, headers });
  await checkResponse(response, token);
  return response;
}

async function getJson<T>(path: string, token: string): Promise<T> {
  return (await call(path, token)).json();
}

export async function login(username: string, password: string): Promise<LoginResult> {
  const response = await call("/auth/login", null, { method: "POST", body: JSON.stringify({ username, password }) });
  return response.json();
}

export const getMe = (token: string) => getJson<Profile>("/me", token);
export const getChats = (token: string) => getJson<ChatSummary[]>("/chats", token);
export const getChat = (token: string, id: number) => getJson<ChatDetail>(`/chats/${id}`, token);

export async function renameChat(token: string, id: number, title: string): Promise<ChatSummary> {
  return (await call(`/chats/${id}`, token, { method: "PATCH", body: JSON.stringify({ title }) })).json();
}

export async function deleteChat(token: string, id: number): Promise<void> {
  await call(`/chats/${id}`, token, { method: "DELETE" });
}

/** "New chat with summary": the backend summarizes the chat (an LLM call, a few seconds) and returns the new chat. */
export async function continueChat(token: string, id: number): Promise<ChatDetail> {
  return (await call(`/chats/${id}/continue`, token, { method: "POST" })).json();
}
export const getDocuments = (token: string) => getJson<DocumentInfo[]>("/documents", token);
export const getUsers = (token: string) => getJson<Profile[]>("/admin/users", token);
export const getAdminDocuments = (token: string) => getJson<AdminDocument[]>("/admin/documents", token);

export function getAudit(token: string, limit: number, offset: number, username: string): Promise<AuditPage> {
  const query = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (username) query.set("username", username);
  return getJson<AuditPage>(`/audit?${query}`, token);
}

/**
 * A PDF page as an image. An <img src="/api/..."> cannot send the
 * Authorization header, so the image is fetched here and shown from memory.
 * With a chunkId the backend marks that passage on the page.
 */
export async function getPageImage(
  token: string, docId: string, page: number, chunkId: string | undefined, signal: AbortSignal,
): Promise<Blob> {
  const query = chunkId ? `?chunk=${encodeURIComponent(chunkId)}` : "";
  const response = await call(`/documents/${encodeURIComponent(docId)}/pages/${page}${query}`, token, { signal });
  return response.blob();
}
