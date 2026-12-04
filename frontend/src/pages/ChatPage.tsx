/**
 * The chat page: the current user's thread, the question box, and the side
 * panel of the source that is open.
 *
 * App.tsx draws one ChatPage per user (key = username), so switching user
 * also closes the panel. The thread itself lives in App.tsx (useThreads).
 */
import { useEffect, useRef, useState } from "react";
import { ArrowRight } from "lucide-react";
import { Composer } from "@/components/Composer";
import { DeptTag, Eyebrow } from "@/components/marks";
import { SourcePanel } from "@/components/SourcePanel";
import { ThreadEntry } from "@/components/ThreadEntry";
import type { Entry } from "@/hooks/useThreads";
import { departmentName, EXAMPLES, sortDepartments } from "@/lib/departments";
import type { Account } from "@/lib/session";
import type { DocumentInfo, Source } from "@/lib/types";

interface Props {
  account: Account;
  entries: Entry[];
  documents: Map<string, DocumentInfo>;
  onAsk: (question: string) => void;
}

export function ChatPage({ account, entries, documents, onAsk }: Props) {
  const [open, setOpen] = useState<{ entryId: number; source: Source } | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const groups = account.profile.effective_groups;
  const last = entries.at(-1);
  const busy = last?.status === "searching" || last?.status === "writing";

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

  return (
    <div className="flex min-w-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
        <div
          ref={scroller}
          className="flex-1 overflow-y-auto"
          onScroll={(event) => {
            const el = event.currentTarget;
            stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          <div className="mx-auto max-w-3xl px-6 pt-16 pb-10">
            {entries.length === 0 ? (
              <Welcome name={account.profile.full_name} groups={groups} onAsk={onAsk} />
            ) : (
              entries.map((entry, i) => (
                <div key={entry.id}>
                  {i > 0 && <p aria-hidden className="my-12 text-center font-serif text-lg text-muted-foreground/60">⁂</p>}
                  <ThreadEntry
                    entry={entry}
                    number={i + 1}
                    groups={groups}
                    documents={documents}
                    openNumber={open?.entryId === entry.id ? open.source.number : null}
                    onOpen={(source) => setOpen({ entryId: entry.id, source })}
                  />
                </div>
              ))
            )}
          </div>
        </div>
        <Composer ref={composer} groups={groups} busy={busy} onAsk={onAsk} />
      </div>
      {open && (
        <SourcePanel
          key={`${open.entryId}-${open.source.number}`}
          source={open.source}
          document={documents.get(open.source.doc_id)}
          token={account.token}
          onClose={() => setOpen(null)}
        />
      )}
    </div>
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
                className="animate-rise group flex flex-col items-start rounded-xl border bg-card/70 p-4 text-left transition-[transform,box-shadow,border-color] hover:-translate-y-0.5 hover:border-primary/35 hover:shadow-paper"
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
