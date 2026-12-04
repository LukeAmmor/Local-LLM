/**
 * The chats of each signed-in user: their list, the chats opened so far, the
 * "new chat" page, and the answers still streaming.
 *
 * The backend stores the chats (SQLite, one owner per chat), so they survive
 * a reload: the list comes from GET /api/chats, a chat from GET
 * /api/chats/{id} the first time it is opened. This hook keeps what is
 * loaded, per username. It lives in App.tsx, above the pages: switching user
 * keeps every user's state, and an answer still streaming keeps arriving in
 * its own chat. Signing a user out aborts their streams and forgets their
 * state (their chats stay on the server).
 *
 * "New chat" is a draft (active = null): the backend creates the chat with
 * its first question, and the first event of the answer ("chat") gives its
 * id. The draft's question then moves into that chat.
 */
import { useRef, useState } from "react";
import { ApiError, continueChat, deleteChat, describeError, getChat, getChats, renameChat } from "@/lib/api";
import { parseUtc } from "@/lib/format";
import type { Account } from "@/lib/session";
import { streamAnswer } from "@/lib/sse";
import type { ChatDetail, ChatState, ChatSummary, Memory, Source, Turn } from "@/lib/types";

export interface Entry {
  key: string;
  question: string;
  askedAt: Date;
  rewritten: string | null; // follow-ups: the standalone question the search used
  status: "searching" | "writing" | "done" | "error"; // searching: no text yet
  text: string; // the raw text streamed so far, then the checked answer
  answered: boolean; // false for "I don't know"
  sources: Source[]; // cited passages
  invalidCitations: number[];
  error: string | null;
  seconds: number | null; // live: measured here, from sending to the last event; reloaded: the server's
}

export interface ChatView {
  id: number;
  title: string;
  locked: boolean;
  summary: string | null; // the summary of the chat it continues
  memory: Memory; // limit 0: not known yet (a new chat, before its first answer)
  entries: Entry[];
}

export interface UserChats {
  list: ChatSummary[] | null; // null: not loaded yet
  listError: string | null;
  chats: Record<number, ChatView>; // the chats opened (or created) in this tab
  active: number | null; // the chat shown; null = a new chat
  draft: Entry[]; // the new chat's first question, until the backend gives the chat an id
  loading: number | null; // the chat being loaded
  openError: string | null;
}

export const NO_CHATS: UserChats = {
  list: null, listError: null, chats: {}, active: null, draft: [], loading: null, openError: null,
};

const FAILED = "The answer could not be generated (the error is in the audit log).";

const inFlight = (e: Entry) => e.status === "searching" || e.status === "writing";

/** Is an answer of this user still coming? (One question at a time per user.) */
export function isBusy(user: UserChats): boolean {
  return user.draft.some(inFlight) || Object.values(user.chats).some((c) => c.entries.some(inFlight));
}

function entryOf(turn: Turn): Entry {
  return {
    key: `turn-${turn.id}`, question: turn.question, askedAt: parseUtc(turn.created_at),
    rewritten: turn.rewritten_question, status: turn.status === "ok" ? "done" : "error", text: turn.answer ?? "",
    answered: turn.answered, sources: turn.sources, invalidCitations: turn.invalid_citations,
    error: turn.status === "error" ? FAILED : null, seconds: turn.seconds,
  };
}

function viewOf(chat: ChatDetail): ChatView {
  return { id: chat.id, title: chat.title, locked: chat.locked, summary: chat.summary, memory: chat.memory,
           entries: chat.turns.map(entryOf) };
}

function summaryOf(chat: ChatDetail): ChatSummary {
  const { id, title, created_at, updated_at, locked } = chat;
  return { id, title, created_at, updated_at, locked };
}

export function useChats() {
  const [users, setUsers] = useState<Record<string, UserChats>>({});
  const nextKey = useRef(1);
  const streams = useRef(new Map<string, { username: string; chatId: number | null; controller: AbortController }>());

  /** Change one user's state (functional update: always applied to the latest state). */
  function patch(username: string, change: (user: UserChats) => Partial<UserChats>) {
    setUsers((all) => {
      const user = all[username] ?? NO_CHATS;
      return { ...all, [username]: { ...user, ...change(user) } };
    });
  }

  function patchChat(username: string, id: number, change: (chat: ChatView) => Partial<ChatView>) {
    patch(username, (u) => (u.chats[id] ? { chats: { ...u.chats, [id]: { ...u.chats[id], ...change(u.chats[id]) } } } : {}));
  }

  /** Load the list of chats once per user (App calls it when a user becomes active). */
  async function ensureList(account: Account): Promise<void> {
    const username = account.profile.username;
    if (users[username]?.list) return;
    try {
      const list = await getChats(account.token);
      patch(username, () => ({ list, listError: null }));
    } catch (error) {
      patch(username, () => ({ listError: describeError(error) }));
    }
  }

  /** Show a chat; load it the first time. */
  async function open(account: Account, id: number): Promise<void> {
    const username = account.profile.username;
    patch(username, () => ({ active: id, openError: null }));
    if (users[username]?.chats[id]) return;
    patch(username, () => ({ loading: id }));
    try {
      const chat = await getChat(account.token, id);
      patch(username, (u) => ({ chats: { ...u.chats, [id]: viewOf(chat) }, loading: u.loading === id ? null : u.loading }));
    } catch (error) {
      const gone = error instanceof ApiError && error.status === 404; // deleted in another tab
      patch(username, (u) => ({
        loading: null, openError: describeError(error),
        list: gone ? (u.list ?? []).filter((c) => c.id !== id) : u.list,
      }));
    }
  }

  /** "New chat": the empty page (a question still being sent from it stays). */
  function startNew(username: string): void {
    patch(username, (u) => ({ active: null, openError: null, draft: u.draft.filter(inFlight) }));
  }

  async function ask(account: Account, chatId: number | null, question: string): Promise<void> {
    const username = account.profile.username;
    const key = `live-${nextKey.current++}`;
    const entry: Entry = {
      key, question, askedAt: new Date(), rewritten: null, status: "searching", text: "", answered: false,
      sources: [], invalidCitations: [], error: null, seconds: null,
    };
    let id = chatId; // a new chat: null until the "chat" event
    if (id === null) patch(username, (u) => ({ draft: [...u.draft, entry] }));
    else patchChat(username, id, (c) => ({ entries: [...c.entries, entry] }));

    /** Change this entry, wherever it is now (the draft, or its chat). */
    const update = (change: (e: Entry) => Partial<Entry>) => {
      const apply = (entries: Entry[]) => entries.map((e) => (e.key === key ? { ...e, ...change(e) } : e));
      if (id === null) patch(username, (u) => ({ draft: apply(u.draft) }));
      else patchChat(username, id, (c) => ({ entries: apply(c.entries) }));
    };

    const controller = new AbortController();
    const stream = { username, chatId: id, controller };
    streams.current.set(key, stream);
    const start = performance.now();
    const seconds = () => (performance.now() - start) / 1000;
    let finished = false;
    try {
      await streamAnswer(question, chatId, account.token, (event) => {
        if (event.event === "chat") {
          if (id === null) adopt(username, event.data, key);
          id = stream.chatId = event.data.id;
        } else if (event.event === "rewritten") {
          update(() => ({ rewritten: event.data.question }));
        } else if (event.event === "token") {
          update((e) => ({ status: "writing", text: e.text + event.data.text }));
        } else if (event.event === "done") {
          finished = true;
          const d = event.data;
          update(() => ({
            status: "done", text: d.answer, answered: d.answered, sources: d.sources, rewritten: d.rewritten_question,
            invalidCitations: d.invalid_citations, seconds: seconds(),
          }));
          if (d.chat) applyChatState(username, d.chat);
        } else {
          finished = true;
          update(() => ({ status: "error", error: event.data.message, seconds: seconds() }));
        }
      }, controller.signal);
      if (!finished) throw new Error("The connection closed before the answer was complete.");
    } catch (error) {
      if (!controller.signal.aborted) {
        update(() => ({ status: "error", error: describeError(error), seconds: seconds() }));
        if (error instanceof ApiError && error.status === 409 && id !== null) {
          const lockedId = id; // locked in another tab: show the lock here too
          patchChat(username, lockedId, () => ({ locked: true }));
        }
      }
    } finally {
      streams.current.delete(key);
    }
  }

  /** The backend created the new chat: move the draft's question into it, at the top of the list. */
  function adopt(username: string, chat: { id: number; title: string }, key: string) {
    const now = new Date().toISOString();
    patch(username, (u) => ({
      draft: u.draft.filter((e) => e.key !== key),
      chats: {
        ...u.chats,
        [chat.id]: { id: chat.id, title: chat.title, locked: false, summary: null, memory: { used: 0, limit: 0 },
                     entries: u.draft.filter((e) => e.key === key) },
      },
      list: [{ id: chat.id, title: chat.title, created_at: now, updated_at: now, locked: false }, ...(u.list ?? [])],
      active: u.active === null ? chat.id : u.active, // still on the new chat page: show the chat
    }));
  }

  /** After an answer: the chat's memory, its lock, and its place at the top of the list. */
  function applyChatState(username: string, state: ChatState) {
    patchChat(username, state.id, () => ({ memory: state.memory, locked: state.locked }));
    patch(username, (u) => {
      const item = u.list?.find((c) => c.id === state.id);
      if (!u.list || !item) return {};
      const moved = { ...item, locked: state.locked, updated_at: new Date().toISOString() };
      return { list: [moved, ...u.list.filter((c) => c.id !== state.id)] };
    });
  }

  async function rename(account: Account, id: number, title: string): Promise<void> {
    const chat = await renameChat(account.token, id, title);
    const username = account.profile.username;
    patch(username, (u) => ({ list: u.list?.map((c) => (c.id === id ? { ...c, title: chat.title } : c)) ?? null }));
    patchChat(username, id, () => ({ title: chat.title }));
  }

  async function remove(account: Account, id: number): Promise<void> {
    await deleteChat(account.token, id);
    const username = account.profile.username;
    for (const [key, stream] of streams.current) {
      if (stream.username === username && stream.chatId === id) {
        stream.controller.abort(); // the backend still finishes the question and writes its audit row
        streams.current.delete(key);
      }
    }
    patch(username, (u) => {
      const chats = { ...u.chats };
      delete chats[id];
      return { chats, list: u.list?.filter((c) => c.id !== id) ?? null, active: u.active === id ? null : u.active };
    });
  }

  /** "New chat with summary": the backend writes the summary and creates the chat; show it. */
  async function continueWithSummary(account: Account, id: number): Promise<void> {
    const chat = await continueChat(account.token, id);
    patch(account.profile.username, (u) => ({
      chats: { ...u.chats, [chat.id]: viewOf(chat) },
      list: [summaryOf(chat), ...(u.list ?? [])],
      active: chat.id,
      openError: null,
    }));
  }

  /** Sign-out: stop the user's streams and drop their state (the chats stay on the server). */
  function forget(username: string): void {
    for (const [key, stream] of streams.current) {
      if (stream.username === username) {
        stream.controller.abort();
        streams.current.delete(key);
      }
    }
    setUsers((all) => {
      const others = { ...all };
      delete others[username];
      return others;
    });
  }

  return { users, ensureList, open, startNew, ask, rename, remove, continueWithSummary, forget };
}
