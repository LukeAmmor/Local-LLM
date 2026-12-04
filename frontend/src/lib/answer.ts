/**
 * Turn an answer's text into blocks (paragraphs, lists) and inline pieces
 * (text, bold text, citation markers), so React can draw it.
 *
 * Why not render the LLM's text as HTML: the text stays text. Whatever a
 * document or the LLM writes ("<script>...") is shown, never run, so it
 * cannot read the login tokens of the page.
 *
 * The LLM writes a little Markdown (lists with "-" or "1.", **bold**) and
 * citations like [2], [1][3] or [1, 3] (the forms backend/app/generation.py
 * checks). "[1][3]" gives two citation pieces, drawn side by side.
 */

export type Inline = { kind: "text"; text: string; bold: boolean } | { kind: "cite"; numbers: number[] };

export type Block = { kind: "paragraph"; inlines: Inline[] } | { kind: "list"; ordered: boolean; items: Inline[][] };

const CITATION = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
const BOLD = /\*\*(.+?)\*\*/; // with a group: split() keeps the bold text at the odd positions
const LIST_ITEM = /^(?:[-*•]|(\d+)[.)])\s+(.*)$/;

export function parseInline(text: string): Inline[] {
  const inlines: Inline[] = [];
  text.split(BOLD).forEach((piece, index) => {
    const bold = index % 2 === 1;
    let start = 0;
    for (const match of piece.matchAll(CITATION)) {
      if (match.index > start) inlines.push({ kind: "text", text: piece.slice(start, match.index), bold });
      inlines.push({ kind: "cite", numbers: match[1].split(",").map((n) => Number(n.trim())) });
      start = match.index + match[0].length;
    }
    if (start < piece.length) inlines.push({ kind: "text", text: piece.slice(start), bold });
  });
  return inlines;
}

export function parseAnswer(text: string): Block[] {
  const blocks: Block[] = [];
  let paragraph: string[] = []; // lines of the paragraph being read

  for (const raw of [...text.split("\n"), ""]) {
    const line = raw.trim().replace(/^#+\s+/, ""); // a Markdown heading becomes a plain line
    const item = LIST_ITEM.exec(line);
    if (paragraph.length && (!line || item)) {
      // an empty line or a list item ends the paragraph
      blocks.push({ kind: "paragraph", inlines: parseInline(paragraph.join(" ")) });
      paragraph = [];
    }
    if (item) {
      const ordered = item[1] !== undefined;
      const last = blocks.at(-1);
      if (last?.kind === "list" && last.ordered === ordered) last.items.push(parseInline(item[2]));
      else blocks.push({ kind: "list", ordered, items: [parseInline(item[2])] });
    } else if (line) {
      paragraph.push(line);
    }
  }
  return blocks;
}
