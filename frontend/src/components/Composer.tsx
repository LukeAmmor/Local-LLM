/**
 * The question box at the bottom of the chat page. Enter sends, Shift+Enter
 * starts a new line. It shows which departments will be searched, and that
 * each question is answered on its own (the backend has no memory of the
 * earlier questions). The box grows with its text (CSS field-sizing).
 */
import { useState, type Ref } from "react";
import { ArrowUp } from "lucide-react";
import { DeptTag } from "@/components/marks";
import { Button } from "@/components/ui/button";
import { sortDepartments } from "@/lib/departments";

interface Props {
  groups: string[];
  busy: boolean; // an answer of this user is still coming
  onAsk: (question: string) => void;
  ref: Ref<HTMLTextAreaElement>; // so the chat page can focus the box (React 19: ref is a normal prop)
}

export function Composer({ groups, busy, onAsk, ref }: Props) {
  const [text, setText] = useState("");
  const canSend = text.trim().length > 0 && !busy;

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
      <div className="rounded-2xl border bg-card shadow-paper transition-colors focus-within:border-primary/45">
        <textarea
          ref={ref}
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              send();
            }
          }}
          rows={1}
          placeholder="Ask a question about your documents…"
          aria-label="Your question"
          className="block max-h-48 min-h-[3.4rem] w-full resize-none bg-transparent px-5 pt-4 pb-1 font-serif text-[1.08rem] leading-relaxed outline-none [field-sizing:content] placeholder:text-muted-foreground/70"
        />
        <div className="flex items-center justify-between gap-3 py-2.5 pr-2.5 pl-5">
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <span className="mr-0.5 font-mono text-[11px] text-muted-foreground">Searching</span>
            {sortDepartments(groups).map((g) => <DeptTag key={g} group={g} />)}
          </div>
          <Button type="submit" size="icon" className="shrink-0 rounded-full" disabled={!canSend} aria-label="Ask">
            <ArrowUp className="size-[1.1rem]" />
          </Button>
        </div>
      </div>
      <p className="mt-2 truncate text-center font-mono text-[10.5px] text-muted-foreground">
        Each question is answered on its own · Shift+Enter for a new line
      </p>
    </form>
  );
}
