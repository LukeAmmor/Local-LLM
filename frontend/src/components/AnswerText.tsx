/**
 * Draw an answer: paragraphs and lists in the reading serif, with the
 * citation chips in place of the [n] markers (parsing: lib/answer.ts).
 *
 * `onCite` is given once the answer is complete and checked: the chips can
 * then be clicked. While the answer streams, they are grey and a caret
 * blinks at the end of the text.
 */
import type { ReactNode } from "react";
import { CitationChip } from "@/components/marks";
import { parseAnswer, type Inline } from "@/lib/answer";
import { cn } from "@/lib/utils";

interface Props {
  text: string;
  streaming?: boolean;
  activeNumber?: number | null;
  onCite?: (number: number) => void;
  className?: string;
}

export function AnswerText({ text, streaming = false, activeNumber = null, onCite, className }: Props) {
  const blocks = parseAnswer(text);
  const caret = streaming ? <span className="caret" aria-hidden /> : null;

  const inlines = (pieces: Inline[], last: boolean): ReactNode => (
    <>
      {pieces.map((piece, i) =>
        piece.kind === "text" ? (
          piece.bold ? <strong key={i} className="font-semibold">{piece.text}</strong> : <span key={i}>{piece.text}</span>
        ) : (
          piece.numbers.map((n) => (
            <CitationChip key={`${i}-${n}`} number={n} active={n === activeNumber} muted={!onCite} onClick={onCite && (() => onCite(n))} />
          ))
        ),
      )}
      {last && caret}
    </>
  );

  return (
    <div className={cn("space-y-3.5 font-serif text-[1.08rem] leading-[1.72] text-pretty", className)}>
      {blocks.length === 0 && caret}
      {blocks.map((block, b) => {
        const lastBlock = b === blocks.length - 1;
        if (block.kind === "paragraph") return <p key={b}>{inlines(block.inlines, lastBlock)}</p>;
        const List = block.ordered ? "ol" : "ul";
        return (
          <List key={b} className={cn("space-y-1.5 pl-6 marker:text-primary", block.ordered ? "list-decimal marker:font-mono marker:text-[0.8em]" : "list-disc")}>
            {block.items.map((item, i) => (
              <li key={i} className="pl-1">{inlines(item, lastBlock && i === block.items.length - 1)}</li>
            ))}
          </List>
        );
      })}
    </div>
  );
}
