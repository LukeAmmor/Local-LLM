/**
 * The questions and answers of each signed-in user (one "thread" per user).
 *
 * The threads live in App.tsx, above the pages, so switching user keeps
 * every thread, and an answer that is still streaming keeps arriving in
 * its own user's thread. Signing a user out aborts their streams and
 * forgets their thread. Nothing is saved: a reload starts empty (the
 * backend's audit log is the record).
 *
 * Each question is answered on its own: the backend does not see the
 * earlier questions of the thread.
 */
import { useRef, useState } from "react";
import { describeError } from "@/lib/api";
import type { Account } from "@/lib/session";
import { streamAnswer } from "@/lib/sse";
import type { DoneData } from "@/lib/types";

export interface Entry {
  id: number;
  question: string;
  askedAt: Date;
  status: "searching" | "writing" | "done" | "error"; // searching: no text yet
  text: string; // the raw text streamed so far (replaced by done.answer at the end)
  done: DoneData | null;
  error: string | null;
  seconds: number | null; // measured here: from sending the question to the last event
}

export type Threads = Record<string, Entry[]>; // username -> entries, oldest first

export function useThreads() {
  const [threads, setThreads] = useState<Threads>({});
  const nextId = useRef(1);
  const streams = useRef(new Map<number, { username: string; controller: AbortController }>());

  function update(username: string, id: number, change: (entry: Entry) => Partial<Entry>) {
    setThreads((all) => {
      if (!all[username]) return all; // signed out meanwhile
      return { ...all, [username]: all[username].map((e) => (e.id === id ? { ...e, ...change(e) } : e)) };
    });
  }

  async function ask(account: Account, question: string): Promise<void> {
    const username = account.profile.username;
    const id = nextId.current++;
    const entry: Entry = {
      id, question, askedAt: new Date(), status: "searching", text: "", done: null, error: null, seconds: null,
    };
    setThreads((all) => ({ ...all, [username]: [...(all[username] ?? []), entry] }));

    const controller = new AbortController();
    streams.current.set(id, { username, controller });
    const start = performance.now();
    const seconds = () => (performance.now() - start) / 1000;
    let finished = false;
    try {
      await streamAnswer(question, account.token, (event) => {
        if (event.event === "token") {
          update(username, id, (e) => ({ status: "writing", text: e.text + event.data.text }));
        } else if (event.event === "done") {
          finished = true;
          update(username, id, () => ({ status: "done", done: event.data, seconds: seconds() }));
        } else {
          finished = true;
          update(username, id, () => ({ status: "error", error: event.data.message, seconds: seconds() }));
        }
      }, controller.signal);
      if (!finished) throw new Error("The connection closed before the answer was complete.");
    } catch (error) {
      if (!controller.signal.aborted) {
        update(username, id, () => ({ status: "error", error: describeError(error), seconds: seconds() }));
      }
    } finally {
      streams.current.delete(id);
    }
  }

  /** Sign-out: stop the user's streams and drop their thread. */
  function forget(username: string): void {
    for (const [id, stream] of streams.current) {
      if (stream.username === username) {
        stream.controller.abort();
        streams.current.delete(id);
      }
    }
    setThreads((all) => {
      const others = { ...all };
      delete others[username];
      return others;
    });
  }

  return { threads, ask, forget };
}
