/**
 * The question box at the bottom of the chat page. Enter sends, Shift+Enter
 * starts a new line. It shows which departments will be searched and how
 * full the chat memory is: follow-up questions are rewritten from this
 * chat's earlier questions and answers before the search, and the chat locks
 * when its memory is full (the box is then disabled). The box grows with its
 * text (CSS field-sizing).
 */
import { useState, type Ref } from "react";
import { ArrowUp } from "lucide-react";
import { DeptTag } from "@/components/marks";
import { Button } from "@/components/ui/button";
import { sortDepartments } from "@/lib/departments";
import { memoryLabel, memoryPercent } from "@/lib/format";
import type { Memory } from "@/lib/types";
import { cn } from "@/lib/utils";

interface Props {
  groups: string[];
  busy: boolean; // an answer of this user is still coming
  locked: boolean; // the chat reached its memory limit
  followUp: boolean; // the chat already has questions (or a summary): the next one is a follow-up
  memory: Memory | null; // null or limit 0: not known yet (a new chat)
  onAsk: (question: string) => void;
  ref: Ref<HTMLTextAreaElement>; // so the chat page can focus the box (React 19: ref is a normal prop)
}

export function Composer({ groups, busy, locked, followUp, memory, onAsk, ref }: Props) {
  const [text, setText] = useState("");
  const canSend = text.trim().length > 0 && !busy && !locked;

  function send() {
    if (!canSend) return;
    onAsk(text.trim());
    setText("");
  }

  return (
    <form
      className="mx-auto w-full max-w-3xl px-6 pt-2 pb-5"
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
    >
      <div className={cn("rounded-2xl border bg-card shadow-paper transition-colors focus-within:border-primary/45", locked && "opacity-60")}>
        <textarea
          ref={ref}
          value={text}
          disabled={locked}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              send();
            }
          }}
          rows={1}
          placeholder={locked ? "This chat has reached its memory limit" : followUp ? "Ask a follow-up…" : "Ask a question about your documents…"}
          aria-label="Your question"
          className="block max-h-48 min-h-[3.4rem] w-full resize-none bg-transparent px-5 pt-4 pb-1 font-serif text-[1.08rem] leading-relaxed outline-none [field-sizing:content] placeholder:text-muted-foreground/70 disabled:cursor-not-allowed"
        />
        <div className="flex items-center justify-between gap-3 py-2.5 pr-2.5 pl-5">
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <span className="mr-0.5 font-mono text-[11px] text-muted-foreground">Searching</span>
            {sortDepartments(groups).map((g) => <DeptTag key={g} group={g} />)}
          </div>
          <div className="flex shrink-0 items-center gap-3">
            {memory && memory.limit > 0 && <MemoryMeter memory={memory} />}
            <Button type="submit" size="icon" className="rounded-full" disabled={!canSend} aria-label="Ask">
              <ArrowUp className="size-[1.1rem]" />
            </Button>
          </div>
        </div>
      </div>
      <p className="mt-2 truncate text-center font-mono text-[10.5px] text-muted-foreground">
        Follow-up questions use this chat's memory · Shift+Enter for a new line
      </p>
    </form>
  );
}

/** "Memory ▰▰▱▱ 38%": how much of the chat memory the history uses (the backend's estimate). */
function MemoryMeter({ memory }: { memory: Memory }) {
  const percent = memoryPercent(memory);
  const label = `Chat memory: ${memoryLabel(memory)}. Follow-up questions are rewritten from it; the chat locks when it is full.`;
  return (
    <span className="flex items-center gap-1.5" title={label} role="meter" aria-label="Chat memory"
          aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
      <span className="font-mono text-[10.5px] text-muted-foreground">Memory</span>
      <span className="h-1 w-11 overflow-hidden rounded-full bg-muted">
        <span
          className={cn("block h-full rounded-full transition-[width] duration-500", percent >= 80 ? "bg-primary" : "bg-muted-foreground/60")}
          style={{ width: `${percent}%` }}
        />
      </span>
      <span className={cn("w-8 font-mono text-[10.5px]", percent >= 80 ? "text-primary" : "text-muted-foreground")}>{percent}%</span>
    </span>
  );
}
