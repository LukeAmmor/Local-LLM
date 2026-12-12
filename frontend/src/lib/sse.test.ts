/**
 * Tests of the SSE reader: events cut at empty lines, an event split across
 * two network pieces, and the stream read end to end from a fake fetch().
 * Also which failures are reported as "the web server cannot be reached".
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, describeError, NetworkError, setUnauthorizedListener } from "./api";
import { parseEvents, streamAnswer, type AskEvent } from "./sse";

const sse = (event: string, data: object) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

describe("parseEvents", () => {
  it("reads complete events and keeps the unfinished rest", () => {
    const text = sse("token", { text: "Six" }) + sse("token", { text: " mois" }) + "event: done\ndata: {\"ans";
    const { events, rest } = parseEvents(text);
    expect(events).toEqual([
      { event: "token", data: { text: "Six" } },
      { event: "token", data: { text: " mois" } },
    ]);
    expect(rest).toBe('event: done\ndata: {"ans');
  });

  it("accepts Windows line ends and keeps newlines inside the JSON data", () => {
    const { events, rest } = parseEvents('event: token\r\ndata: {"text": "a\\nb"}\r\n\r\n');
    expect(events).toEqual([{ event: "token", data: { text: "a\nb" } }]);
    expect(rest).toBe("");
  });

  it("reads the chat and rewritten events that come before the answer", () => {
    const text = sse("chat", { id: 3, title: "Délai" }) + sse("rewritten", { question: "Quel délai pour la plainte ?" });
    expect(parseEvents(text).events).toEqual([
      { event: "chat", data: { id: 3, title: "Délai" } },
      { event: "rewritten", data: { question: "Quel délai pour la plainte ?" } },
    ]);
  });
});

/** A fake fetch() whose answer body arrives in the given pieces (bytes). */
function fakeFetch(status: number, pieces: Uint8Array[], contentType = "text/event-stream") {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      pieces.forEach((p) => controller.enqueue(p));
      controller.close();
    },
  });
  return vi.fn(async () => new Response(body, { status, headers: { "Content-Type": contentType } }));
}

describe("streamAnswer", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("rebuilds events and accents split between network pieces", async () => {
    const bytes = new TextEncoder().encode(sse("token", { text: "Délai" }) + sse("done", { answer: "Délai [1]" }));
    const cut = bytes.indexOf(0xc3) + 1; // in the middle of the two bytes of "é"
    const fetchMock = fakeFetch(200, [bytes.slice(0, cut), bytes.slice(cut)]);
    vi.stubGlobal("fetch", fetchMock);

    const events: AskEvent[] = [];
    await streamAnswer("Quel délai ?", 7, "TOKEN", (e) => events.push(e), new AbortController().signal);

    expect(events.map((e) => e.event)).toEqual(["token", "done"]);
    expect(events[0].data).toEqual({ text: "Délai" });
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(new Headers(init.headers).get("Authorization")).toBe("Bearer TOKEN");
    expect(JSON.parse(init.body as string)).toEqual({ question: "Quel délai ?", chat_id: 7 });
  });

  it("turns an error answer into an ApiError, and reports a refused token", async () => {
    const body = new TextEncoder().encode(JSON.stringify({ detail: "invalid or expired token" }));
    vi.stubGlobal("fetch", fakeFetch(401, [body], "application/json"));
    const refused: string[] = [];
    setUnauthorizedListener((token) => refused.push(token));

    const error = await streamAnswer("q", null, "OLD", () => {}, new AbortController().signal).catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(401);
    expect(error.message).toBe("invalid or expired token");
    expect(refused).toEqual(["OLD"]);
  });

  it("reports a network error only when fetch() itself fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const error = await streamAnswer("q", null, "T", () => {}, new AbortController().signal).catch((e) => e);
    expect(error).toBeInstanceOf(NetworkError);
    expect(describeError(error)).toBe(
      "The web server cannot be reached. Check that it is running (npm run dev, or docker compose), then try again.",
    );
    // Any other TypeError is a bug of ours: it keeps its own message.
    expect(describeError(new TypeError("Cannot read properties of undefined"))).toBe(
      "TypeError: Cannot read properties of undefined",
    );
  });

  it("passes a cancelled call on unchanged", async () => {
    const abort = new DOMException("The operation was aborted.", "AbortError");
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(abort)));
    const error = await streamAnswer("q", null, "T", () => {}, new AbortController().signal).catch((e) => e);
    expect(error).toBe(abort);
  });

  it("says the connection closed when the stream breaks after the answer started", async () => {
    let reads = 0; // first read: the chat event; second read: the connection breaks
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (reads++ === 0) controller.enqueue(new TextEncoder().encode(sse("chat", { id: 1, title: "q" })));
        else controller.error(new TypeError("network error"));
      },
    });
    vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status: 200 })));
    const events: AskEvent[] = [];
    const error = await streamAnswer("q", null, "T", (e) => events.push(e), new AbortController().signal).catch(
      (e) => e,
    );
    expect(events.map((e) => e.event)).toEqual(["chat"]);
    expect(error).not.toBeInstanceOf(NetworkError);
    expect(error.message).toBe("The connection closed before the answer was complete.");
  });
});
