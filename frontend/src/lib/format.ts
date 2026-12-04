/**
 * Small text formatters shared by the pages: page labels, durations, dates,
 * the chat memory meter, and whether a follow-up was really rewritten.
 */
import type { Memory, Source } from "./types";

/** "p. 3", "pp. 3–4", or null for a DOCX passage (no pages: it is cited by its section). */
export function pageLabel(source: Pick<Source, "page_start" | "page_end">): string | null {
  const { page_start: start, page_end: end } = source;
  if (start === null) return null;
  return end !== null && end !== start ? `pp. ${start}–${end}` : `p. ${start}`;
}

export function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

export function formatSeconds(seconds: number): string {
  return `${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)} s`;
}

/**
 * The backend stores UTC times; SQLite gives them back without a time zone
 * ("2026-11-26T13:32:00"). Without the "Z", JavaScript would read them as local time.
 */
export function parseUtc(value: string): Date {
  return new Date(/(Z|[+-]\d\d:\d\d)$/.test(value) ? value : `${value}Z`);
}

export function formatDateTime(value: string): string {
  return parseUtc(value).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatTime(date: Date): string {
  return date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
}

/** "jane.doe" -> "JD", "HR Manager" -> "HM": the initials on a user's badge. */
export function initials(fullName: string): string {
  const words = fullName.split(/[\s.]+/).filter(Boolean);
  return words.slice(0, 2).map((w) => w[0].toUpperCase()).join("") || "?";
}

/** The chat memory as a whole percentage, at most 100 (the answer that locks a chat can pass the limit). */
export function memoryPercent(memory: Memory): number {
  if (memory.limit <= 0) return 0;
  return Math.min(100, Math.round((memory.used / memory.limit) * 100));
}

/** "about 760 of 2,000 tokens": the meter's tooltip (the backend estimates tokens as characters / 3). */
export function memoryLabel(memory: Memory): string {
  const n = (value: number) => value.toLocaleString("en-GB");
  return `about ${n(memory.used)} of ${n(memory.limit)} tokens`;
}

/**
 * Did the rewrite change the question? The "Searched as" line is shown only
 * then: case, spaces and the final punctuation do not count.
 */
export function rewriteChanged(question: string, rewritten: string | null): boolean {
  if (!rewritten) return false;
  const plain = (text: string) => text.toLowerCase().replace(/\s+/g, " ").replace(/[\s?.!]+$/, "").trim();
  return plain(question) !== plain(rewritten);
}
