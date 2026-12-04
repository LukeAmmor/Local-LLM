/**
 * Small visual marks used everywhere: the Folio wordmark, a department tag
 * (an archive folder-tab colour), a user's initials badge, a citation chip
 * and the small capital labels in mono type.
 */
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { departmentColor, departmentName } from "@/lib/departments";
import { initials } from "@/lib/format";
import type { Profile } from "@/lib/types";

/** The logo: a closed book with a vermilion ribbon bookmark, and the name in italic serif. */
export function Wordmark({ large = false }: { large?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2.5 select-none">
      <svg viewBox="0 0 32 32" aria-hidden className={large ? "size-9" : "size-7"}>
        <rect x="5" y="3" width="21" height="26" rx="2.5" fill="currentColor" />
        <rect x="8" y="3" width="1.4" height="26" fill="var(--background)" opacity="0.35" />
        <path d="M18.5 3h5v12.5l-2.5-2.2-2.5 2.2z" fill="var(--primary)" />
      </svg>
      <span className={cn("font-serif italic tracking-[-0.02em]", large ? "text-[2rem]" : "text-[1.6rem]")}>
        Folio
      </span>
    </span>
  );
}

/** "DEPARTMENT RECORDS": the small spaced capitals that label sections. */
export function Eyebrow({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <p className={cn("font-mono text-[11px] font-medium tracking-[0.16em] text-muted-foreground uppercase", className)}>
      {children}
    </p>
  );
}

export function DeptTag({ group, className }: { group: string; className?: string }) {
  const color = departmentColor(group);
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-[3px] px-1.5 py-[3px] font-mono text-[10.5px] leading-none font-medium tracking-[0.08em] uppercase",
        className,
      )}
      style={{ color, background: `color-mix(in oklab, ${color} 13%, transparent)` }}
    >
      <span className="size-1.5 rounded-[1px]" style={{ background: color }} />
      {departmentName(group)}
    </span>
  );
}

/** Initials in the colour of the user's first department (the admin, with no department: ink). */
export function UserBadge({ profile, className }: { profile: Profile; className?: string }) {
  const color = profile.groups.length ? departmentColor(profile.groups[0]) : "var(--foreground)";
  return (
    <span
      aria-hidden
      className={cn("grid size-8 shrink-0 place-items-center rounded-md font-mono text-[11px] font-medium", className)}
      style={{ color, background: `color-mix(in oklab, ${color} 14%, transparent)` }}
    >
      {initials(profile.full_name)}
    </span>
  );
}

const CHIP = "inline-flex h-[1.2rem] min-w-[1.2rem] items-center justify-center rounded-[4px] px-1 font-mono text-[0.68rem] leading-none font-medium";

/**
 * A citation [n]. Grey (muted) while the answer streams; clickable once the
 * answer is complete (onClick given): it then "inks in" (grey to vermilion)
 * and opens the passage. Filled when its passage is the one open.
 */
export function CitationChip(props: { number: number; active?: boolean; muted?: boolean; onClick?: () => void }) {
  const { number, active = false, muted = false, onClick } = props;
  const look = muted ? "bg-muted text-muted-foreground" : active ? "bg-primary text-primary-foreground" : "bg-primary/12 text-primary";
  const chip = cn(CHIP, "mx-[0.15em] align-[0.12em]", look);
  if (!onClick) return <span className={chip}>{number}</span>;
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={`Open source ${number}`}
      aria-pressed={active}
      className={cn(
        chip,
        "animate-ink transition-colors hover:bg-primary hover:text-primary-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none",
      )}
    >
      {number}
    </button>
  );
}
