/**
 * One entry of the conversation: the question as a heading (for a follow-up,
 * a muted "Searched as" line with the rewritten question), then, by state:
 *   searching  "Searching HR · Public" (retrieval and reranking, no text yet)
 *   writing    the streamed text with a caret, grey citation chips
 *   done       the checked answer with clickable chips, the source cards
 *              and a muted line ("3.8 s · 2 sources"); an answer that cites
 *              no passage says so ("This answer cites no document"),
 *              or, for "I don't know", a distinct dashed card
 *   error      the error message
 */
import { CircleAlert, SearchX } from "lucide-react";
import { AnswerText } from "@/components/AnswerText";
import { CitationChip, DeptTag } from "@/components/marks";
import type { Entry } from "@/hooks/useChats";
import { departmentColor, departmentName, sortDepartments } from "@/lib/departments";
import { formatSeconds, formatTime, pageLabel, plural, rewriteChanged } from "@/lib/format";
import type { DocumentInfo, Source } from "@/lib/types";

interface Props {
  entry: Entry;
  number: number; // position in the thread, from 1
  groups: string[]; // the departments the question searched
  documents: Map<string, DocumentInfo>;
  openNumber: number | null; // the citation open in the side panel, if it belongs to this entry
  onOpen: (source: Source) => void;
}

export function ThreadEntry({ entry, number, groups, documents, openNumber, onOpen }: Props) {
  const done = entry.status === "done";
  const sourceOf = (n: number) => entry.sources.find((s) => s.number === n);

  return (
    <article className="animate-rise">
      <p className="font-mono text-[11px] tracking-[0.14em] text-muted-foreground uppercase">
        No. {String(number).padStart(2, "0")} · {formatTime(entry.askedAt)}
      </p>
      <h2 className={`mt-2 font-serif leading-[1.2] tracking-[-0.015em] text-balance ${entry.question.length > 140 ? "text-xl" : "text-[1.7rem]"}`}>
        {entry.question}
      </h2>
      {rewriteChanged(entry.question, entry.rewritten) && (
        <p className="mt-2 text-[13px] leading-snug text-muted-foreground" title="Follow-up rewritten from the chat's memory, then searched">
          <span className="font-mono text-[10.5px] tracking-[0.12em] uppercase">Searched as</span>{" "}
          <span className="font-serif italic">{entry.rewritten}</span>
        </p>
      )}

      <div className="mt-5">
        {entry.status === "searching" && <Searching groups={groups} />}
        {entry.status === "writing" && <AnswerText text={entry.text} streaming />}
        {entry.status === "error" && (
          <div className="flex gap-2.5 rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive">
            <CircleAlert className="mt-0.5 size-4 shrink-0" />
            <p>{entry.error}</p>
          </div>
        )}
        {done && !entry.answered && <DontKnow answer={entry.text} groups={groups} />}
        {done && entry.answered && (
          <>
            <AnswerText
              text={entry.text}
              activeNumber={openNumber}
              onCite={(n) => {
                const source = sourceOf(n);
                if (source) onOpen(source);
              }}
            />
            {entry.sources.length === 0 && (
              <p className="mt-4 text-[13px] text-muted-foreground">This answer cites no document.</p>
            )}
            {entry.sources.length > 0 && (
              <div className="mt-6 grid gap-2 sm:grid-cols-2">
                {entry.sources.map((source, i) => (
                  <SourceCard
                    key={source.number}
                    source={source}
                    department={documents.get(source.doc_id)?.department}
                    active={source.number === openNumber}
                    delay={i * 70}
                    onClick={() => onOpen(source)}
                  />
                ))}
              </div>
            )}
          </>
        )}
        {done && entry.seconds !== null && (
          <p className="mt-4 font-mono text-[11px] text-muted-foreground">
            {formatSeconds(entry.seconds)} · {entry.sources.length > 0 ? plural(entry.sources.length, "source") : "no source"}
            {entry.invalidCitations.length > 0 &&
              ` · ${plural(entry.invalidCitations.length, "invalid citation")} removed (${entry.invalidCitations.map((n) => `[${n}]`).join(" ")})`}
          </p>
        )}
      </div>
    </article>
  );
}

function Searching({ groups }: { groups: string[] }) {
  return (
    <p className="flex items-center gap-2 font-mono text-[12px] text-muted-foreground">
      Searching {sortDepartments(groups).map(departmentName).join(" · ")}
      <span className="flex gap-1" aria-hidden>
        {[0, 1, 2].map((i) => (
          <span key={i} className="animate-bob size-1 rounded-full bg-primary" style={{ animationDelay: `${i * 0.15}s` }} />
        ))}
      </span>
    </p>
  );
}

/** "I don't know": no chips, no sources; a dashed card, the sentence in italics, what was searched. */
function DontKnow({ answer, groups }: { answer: string; groups: string[] }) {
  return (
    <div className="rounded-xl border border-dashed border-foreground/25 px-5 py-4">
      <div className="flex gap-3.5">
        <SearchX className="mt-1 size-5 shrink-0 text-muted-foreground" strokeWidth={1.6} />
        <div>
          <p className="font-mono text-[11px] tracking-[0.14em] text-muted-foreground uppercase">No answer in your documents</p>
          <p className="mt-1.5 font-serif text-[1.08rem] leading-relaxed italic">{answer}</p>
          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <span className="mr-1 font-mono text-[11px] text-muted-foreground">Searched:</span>
            {sortDepartments(groups).map((g) => <DeptTag key={g} group={g} />)}
          </div>
        </div>
      </div>
    </div>
  );
}

interface CardProps {
  source: Source;
  department: string | undefined;
  active: boolean;
  delay: number;
  onClick: () => void;
}

function SourceCard({ source, department, active, delay, onClick }: CardProps) {
  const where = pageLabel(source) ?? (source.section ? `§ ${source.section}` : "Word document");
  return (
    <button
      type="button"
      onClick={onClick}
      className={`animate-rise group flex gap-3 rounded-lg border border-l-[3px] bg-card p-3 text-left transition-[border-color,box-shadow,transform] hover:-translate-y-px hover:shadow-paper ${active ? "border-primary/60 shadow-paper" : ""}`}
      style={{ animationDelay: `${delay}ms`, borderLeftColor: department ? departmentColor(department) : undefined }}
    >
      <CitationChip number={source.number} active={active} />
      <span className="min-w-0">
        <span className="line-clamp-2 font-serif text-[0.95rem] leading-snug">{source.title}</span>
        <span className="mt-1 block truncate font-mono text-[11px] text-muted-foreground">{where}</span>
      </span>
    </button>
  );
}
