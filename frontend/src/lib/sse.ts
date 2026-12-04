/**
 * Read the answer stream of POST /api/ask (Server-Sent Events).
 *
 * The browser's EventSource cannot send a POST or an Authorization header,
 * so the stream is read with fetch(): the response body arrives in pieces,
 * which are decoded to text and cut into events at each empty line. One
 * event is an "event: <name>" line and a "data: <JSON>" line (backend/app/api.py):
 *   chat       {id, title}          first: the chat of the question (created if chat_id was null)
 *   rewritten  {question}           follow-ups: the standalone question that is searched
 *   token      {"text": ...}        a piece of the answer
 *   done       {answer, sources, chat...}  once, at the end
 *   error      {message, audit_id}  the answer failed
 */
import { ApiError, checkResponse, send } from "./api";
import type { DoneData } from "./types";

export type AskEvent =
  | { event: "chat"; data: { id: number; title: string } }
  | { event: "rewritten"; data: { question: string } }
  | { event: "token"; data: { text: string } }
  | { event: "done"; data: DoneData }
  | { event: "error"; data: { message: string; audit_id: number } };

/** Cut the complete events off the received text. The rest (an event still arriving) waits for the next piece. */
export function parseEvents(buffer: string): { events: AskEvent[]; rest: string } {
  const blocks = buffer.replace(/\r\n/g, "\n").split("\n\n");
  const rest = blocks.pop() ?? ""; // after the last empty line: not complete yet
  const events: AskEvent[] = [];
  for (const block of blocks) {
    let name = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) name = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
    }
    if (data.length) events.push({ event: name, data: JSON.parse(data.join("\n")) } as AskEvent);
  }
  return { events, rest };
}

/** Ask a question (in chat `chatId`, or in a new chat if null) and call onEvent for each event, until the stream ends. */
export async function streamAnswer(
  question: string,
  chatId: number | null,
  token: string,
  onEvent: (event: AskEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await send("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify({ question, chat_id: chatId }),
    signal,
  });
  await checkResponse(response, token);
  if (!response.body) throw new ApiError(response.status, "empty answer stream");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    let piece: ReadableStreamReadResult<Uint8Array>;
    try {
      piece = await reader.read();
    } catch (error) {
      if (signal.aborted) throw error; // cancelled on purpose (sign-out, chat deleted)
      throw new Error("The connection closed before the answer was complete.");
    }
    const { done, value } = piece;
    if (done) break;
    buffer += decoder.decode(value, { stream: true }); // stream: a letter split between two pieces stays whole
    const { events, rest } = parseEvents(buffer);
    buffer = rest;
    events.forEach(onEvent);
  }
}
