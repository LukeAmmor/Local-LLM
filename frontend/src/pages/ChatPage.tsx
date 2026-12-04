/**
 * The chat page: one chat (or the new chat page), the question box, and the
 * side panel of the source that is open.
 *
 * A chat that continues a locked one starts with its summary (a card at the
 * top). A locked chat ends with the "memory limit" card and its two buttons;
 * its question box is disabled. App.tsx draws one ChatPage per user and
 * chat (key), so switching user or chat also closes the panel; the chats
 * themselves live in App.tsx (useChats).
 *
 * Layout: the column is 48rem wide. On a screen of 1536 px or more, with the
 * panel closed, the area keeps on its right an empty margin as wide as the
 * sidebar (17.5rem), so the column is centred on the window, not just on the
 * space beside the sidebar. When the panel opens it takes that space, and
 * the column centres between the sidebar and the panel. The thread reserves
 * its scrollbar's room on both sides (scrollbar-gutter), so its column lines
 * up with the question box whether a scrollbar shows or not.
 */
import { useEffect, useRef, useState } from "react";
import { ArrowRight, History, Loader2, Lock } from "lucide-react";
import { AnswerText } from "@/components/AnswerText";
import { Composer } from "@/components/Composer";
import { DeptTag, Eyebrow } from "@/components/marks";
import { SourcePanel } from "@/components/SourcePanel";
import { ThreadEntry } from "@/components/ThreadEntry";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import type { ChatView, Entry } from "@/hooks/useChats";
import { describeError } from "@/lib/api";
import { departmentName, EXAMPLES, sortDepartments } from "@/lib/departments";
import type { Account } from "@/lib/session";
import type { DocumentInfo, Source } from "@/lib/types";
import { cn } from "@/lib/utils";

interface Props {
  account: Account;
  chat: ChatView | null; // null: the new chat page (or a chat still loading)
  entries: Entry[]; // the chat's entries, or the new chat's first question
  loading: boolean;
  error: string | null; // the chat could not be opened
  busy: boolean; // an answer of this user is still coming
  documents: Map<string, DocumentInfo>;
  onAsk: (question: string) => void;
  onNewChat: () => void;
  onContinue: () => Promise<void>; // "New chat with summary"
}

export function ChatPage({ account, chat, entries, loading, error, busy, documents, onAsk, onNewChat, onContinue }: Props) {
  const [open, setOpen] = useState<{ entryKey: string; source: Source } | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const groups = account.profile.effective_groups;
  const locked = chat?.locked ?? false;

  useEffect(() => composer.current?.focus(), []);

  // Follow the end of the thread while the answer grows (text, then source cards),
  // unless the user scrolled up to read: `stick` is updated on every scroll.
  const stick = useRef(true);
  const count = entries.length;
  useEffect(() => {
    stick.current = true; // a new question: follow again
  }, [count]);
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }); // after every render

  // The window-centring margin (see the module docstring): only when the panel is closed.
  const centring = open ? "" : "2xl:pr-[17.5rem]";

  return (
    <div className="flex min-w-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
        <div
          ref={scroller}
          className="flex-1 overflow-y-auto [scrollbar-gutter:stable_both-edges]"
          onScroll={(event) => {
            const el = event.currentTarget;
            stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          <div className={centring}>
            <div className="mx-auto max-w-3xl px-6 pt-16 pb-10">
              {error ? (
                <p className="rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive">
                  This chat could not be opened: {error}
                </p>
              ) : loading ? (
                <div className="space-y-4" aria-label="Loading the chat">
                  <Skeleton className="h-4 w-32" />
                  <Skeleton className="h-9 w-3/4" />
                  <Skeleton className="h-24 w-full" />
                </div>
              ) : (
                <>
                  {chat?.summary && <SummaryCard summary={chat.summary} />}
                  {entries.length === 0 && !chat ? (
                    <Welcome name={account.profile.full_name} groups={groups} onAsk={onAsk} />
                  ) : (
                    entries.map((entry, i) => (
                      <div key={entry.key}>
                        {(i > 0 || chat?.summary) && <p aria-hidden className="my-12 text-center font-serif text-lg text-muted-foreground/60">⁂</p>}
                        <ThreadEntry
                          entry={entry}
                          number={i + 1}
                          groups={groups}
                          documents={documents}
                          openNumber={open?.entryKey === entry.key ? open.source.number : null}
                          onOpen={(source) => setOpen({ entryKey: entry.key, source })}
                        />
                      </div>
                    ))
                  )}
                  {locked && <LockedCard onContinue={onContinue} onNewChat={onNewChat} />}
                </>
              )}
            </div>
          </div>
        </div>
        <div className={centring}>
          <Composer
            ref={composer}
            groups={groups}
            busy={busy}
            locked={locked}
            followUp={entries.length > 0 || Boolean(chat?.summary)}
            memory={chat?.memory ?? null}
            onAsk={onAsk}
          />
        </div>
      </div>
      {open && (
        <SourcePanel
          key={`${open.entryKey}-${open.source.number}`}
          source={open.source}
          document={documents.get(open.source.doc_id)}
          token={account.token}
          onClose={() => setOpen(null)}
        />
      )}
    </div>
  );
}

/** The top of a chat continued from a locked one: the summary it starts from. */
function SummaryCard({ summary }: { summary: string }) {
  return (
    <section className="animate-rise rounded-xl border border-dashed border-foreground/25 bg-card/50 px-5 py-4">
      <div className="flex items-center gap-2">
        <History className="size-4 text-muted-foreground" strokeWidth={1.7} />
        <Eyebrow>Carried over from an earlier chat</Eyebrow>
      </div>
      <AnswerText text={summary} className="mt-3 text-[0.98rem]" />
      <p className="mt-3 font-mono text-[11px] text-muted-foreground">
        This summary is the chat's starting memory: follow-up questions can refer to it.
      </p>
    </section>
  );
}

/** The end of a locked chat: why it is locked, and the two ways to go on. */
function LockedCard({ onContinue, onNewChat }: { onContinue: () => Promise<void>; onNewChat: () => void }) {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function continueWithSummary() {
    setPending(true);
    setError(null);
    try {
      await onContinue(); // App then shows the new chat: this card goes away
    } catch (e) {
      setError(describeError(e));
      setPending(false);
    }
  }

  return (
    <section className="animate-rise mt-12 rounded-xl border border-primary/30 bg-primary/5 px-5 py-4" aria-live="polite">
      <div className="flex gap-3.5">
        <Lock className="mt-1 size-5 shrink-0 text-primary" strokeWidth={1.7} />
        <div className="min-w-0">
          <p className="font-mono text-[11px] tracking-[0.14em] text-primary uppercase">Memory full</p>
          <p className="mt-1.5 font-serif text-[1.15rem] leading-snug">This chat has reached its memory limit.</p>
          <p className="mt-1.5 text-[13.5px] leading-relaxed text-muted-foreground">
            It stays readable here. To go on, start a new chat: with a summary of this one as its starting memory, or
            empty.
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button onClick={continueWithSummary} disabled={pending}>
              {pending ? <Loader2 className="animate-spin" /> : null}
              {pending ? "Writing the summary…" : "New chat with summary"}
            </Button>
            <Button variant="outline" onClick={onNewChat} disabled={pending}>
              New chat
            </Button>
          </div>
          {error && <p className="mt-3 text-[13px] text-destructive">{error}</p>}
        </div>
      </div>
    </section>
  );
}

function greeting(): string {
  const hour = new Date().getHours();
  return hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
}

/** The empty page: a greeting, what will be searched, and example questions for the user's departments. */
function Welcome({ name, groups, onAsk }: { name: string; groups: string[]; onAsk: (q: string) => void }) {
  const departments = sortDepartments(groups);
  const examples = departments.flatMap((group) => (EXAMPLES[group] ?? []).map((question) => ({ group, question })));
  return (
    <div>
      <Eyebrow className="animate-rise text-primary">The reading room</Eyebrow>
      <h1 className="animate-rise mt-4 font-serif text-[2.75rem] leading-[1.08] tracking-[-0.025em] [animation-delay:60ms]">
        {greeting()}, {name}.
        <br />
        <span className="text-muted-foreground italic">What would you like to look up?</span>
      </h1>
      <p className="animate-rise mt-5 max-w-xl text-[15px] leading-relaxed text-muted-foreground [animation-delay:120ms]">
        Folio answers from the documents of{" "}
        {departments.map((g, i) => (
          <span key={g}>
            {i > 0 && (i === departments.length - 1 ? " and " : ", ")}
            <span className="font-medium text-foreground">{departmentName(g)}</span>
          </span>
        ))}{" "}
        only, and shows the passage behind every claim.
      </p>

      {examples.length > 0 && (
        <>
          <Eyebrow className="animate-rise mt-12 [animation-delay:180ms]">Try one of these</Eyebrow>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            {examples.map(({ group, question }, i) => (
              <button
                key={question}
                type="button"
                onClick={() => onAsk(question)}
                className={cn(
                  "animate-rise group flex flex-col items-start rounded-xl border bg-card/70 p-4 text-left transition-[transform,box-shadow,border-color]",
                  "hover:-translate-y-0.5 hover:border-primary/35 hover:shadow-paper",
                )}
                style={{ animationDelay: `${220 + i * 60}ms` }}
              >
                <DeptTag group={group} />
                <span className="mt-3 font-serif text-[1.02rem] leading-snug">{question}</span>
                <span className="mt-auto inline-flex items-center gap-1 pt-3 text-xs text-muted-foreground transition-colors group-hover:text-primary">
                  Ask <ArrowRight className="size-3 transition-transform group-hover:translate-x-0.5" />
                </span>
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
