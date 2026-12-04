/**
 * The left column: the wordmark, "New chat", the records link, the user's
 * chats (ChatList), "Your access" (the departments the user can search,
 * folded into one line; each department opens its list of documents), the
 * user switcher and the light/dark switch.
 *
 * The records link follows the role: a manager sees the audit log of their
 * departments, an admin the admin page (audit log, users, documents). The
 * backend enforces the same rules (403); hiding the links only keeps the UI
 * tidy. Access itself comes only from the signed-in account: there is no
 * department picker.
 */
import { useState } from "react";
import { Check, ChevronRight, ChevronsUpDown, LogOut, Moon, Plus, ScrollText, Sun, UserPlus, Users, type LucideIcon } from "lucide-react";
import { ChatList } from "@/components/ChatList";
import { DeptTag, Eyebrow, UserBadge, Wordmark } from "@/components/marks";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { departmentColor, departmentName, sortDepartments } from "@/lib/departments";
import { plural } from "@/lib/format";
import type { Account } from "@/lib/session";
import { currentTheme, setTheme, type Theme } from "@/lib/theme";
import type { ChatSummary, DocumentInfo } from "@/lib/types";
import { cn } from "@/lib/utils";

export type View = "ask" | "records";

interface Props {
  account: Account;
  accounts: Account[];
  documents: DocumentInfo[];
  view: View;
  onView: (view: View) => void;
  chats: ChatSummary[] | null;
  chatsError: string | null;
  activeChat: number | null; // null: the new chat page
  onNewChat: () => void;
  onOpenChat: (id: number) => void;
  onRenameChat: (id: number, title: string) => Promise<void>;
  onDeleteChat: (id: number) => Promise<void>;
  onSwitch: (username: string) => void;
  onAddAccount: () => void;
  onSignOut: () => void;
  onSignOutAll: () => void;
}

export function Sidebar(props: Props) {
  const { account, documents, view, onView, chats, chatsError, activeChat, onNewChat, onOpenChat, onRenameChat, onDeleteChat } = props;
  const role = account.profile.role;
  return (
    <aside className="flex w-[17.5rem] shrink-0 flex-col border-r bg-sidebar">
      <div className="px-5 pt-5 pb-5">
        <Wordmark />
      </div>

      <nav className="space-y-0.5 px-3">
        <Button
          variant="outline"
          onClick={onNewChat}
          className={cn("mb-1.5 w-full justify-start gap-2.5 bg-card/70 px-2.5 text-[14px]", view === "ask" && activeChat === null && "border-primary/40")}
        >
          <Plus /> New chat
        </Button>
        {role === "manager" && <NavItem icon={ScrollText} label="Audit log" active={view === "records"} onClick={() => onView("records")} />}
        {role === "admin" && <NavItem icon={Users} label="Admin" active={view === "records"} onClick={() => onView("records")} />}
      </nav>

      <div className="mt-6 min-h-0 flex-1 overflow-y-auto px-3 pb-4">
        <ChatList
          chats={chats}
          error={chatsError}
          active={view === "ask" ? activeChat : undefined}
          onOpen={onOpenChat}
          onRename={onRenameChat}
          onDelete={onDeleteChat}
        />
      </div>

      <AccessSection account={account} documents={documents} />

      <div className="flex items-center gap-1 border-t p-2.5">
        <UserSwitcher {...props} />
        <ThemeToggle />
      </div>
    </aside>
  );
}

function NavItem({ icon: Icon, label, active, onClick }: { icon: LucideIcon; label: string; active: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      className={cn(
        "relative flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-[14px] transition-colors",
        active ? "bg-card font-medium text-foreground shadow-xs" : "text-muted-foreground hover:bg-accent hover:text-foreground",
      )}
    >
      {active && <span className="absolute inset-y-2 left-0 w-[3px] rounded-r bg-primary" />}
      <Icon className="size-4" />
      {label}
    </button>
  );
}

/**
 * "Your access", folded into one line ("HR · Public") above the user
 * switcher; unfolded: the departments, each opening its documents, and what
 * the role adds.
 */
function AccessSection({ account, documents }: { account: Account; documents: DocumentInfo[] }) {
  const [open, setOpen] = useState(false);
  const role = account.profile.role;
  const groups = account.profile.effective_groups;
  return (
    <div className="border-t px-3 py-2">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left transition-colors hover:bg-accent"
      >
        <Eyebrow className="shrink-0">Your access</Eyebrow>
        <span className="min-w-0 flex-1 truncate text-right text-[12px] text-muted-foreground">
          {sortDepartments(groups).map(departmentName).join(" · ")}
        </span>
        <ChevronRight className={cn("size-3.5 shrink-0 text-muted-foreground transition-transform", open && "-rotate-90")} />
      </button>
      {open && (
        <div className="animate-rise max-h-[40vh] overflow-y-auto pb-1">
          <AccessList groups={groups} documents={documents} />
          <p className="mt-3 px-2 text-[12px] leading-relaxed text-muted-foreground">
            {role === "admin"
              ? "Administrator: every department, the users and the full audit log."
              : role === "manager"
                ? `Manager: also reads the audit log of ${account.profile.groups.map(departmentName).join(", ")}.`
                : "Other departments' documents are never searched for you."}
          </p>
        </div>
      )}
    </div>
  );
}

/** The departments the user can search; a click shows the department's documents. */
function AccessList({ groups, documents }: { groups: string[]; documents: DocumentInfo[] }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <ul className="mt-2.5 space-y-0.5">
      {sortDepartments(groups).map((group) => {
        const docs = documents.filter((d) => d.department === group);
        const isOpen = open === group;
        return (
          <li key={group}>
            <button
              type="button"
              onClick={() => setOpen(isOpen ? null : group)}
              aria-expanded={isOpen}
              className="flex w-full items-center gap-2.5 rounded-md px-2 py-1.5 text-left text-[13.5px] transition-colors hover:bg-accent"
            >
              <span className="h-4 w-[5px] rounded-[1.5px]" style={{ background: departmentColor(group) }} />
              <span className="flex-1">{departmentName(group)}</span>
              <span className="font-mono text-[11px] text-muted-foreground" title={plural(docs.length, "document")}>{docs.length}</span>
              <ChevronRight className={cn("size-3.5 text-muted-foreground transition-transform", isOpen && "rotate-90")} />
            </button>
            {isOpen && (
              <ul className="animate-rise my-1 ml-[0.85rem] space-y-2.5 border-l py-1.5 pl-3.5">
                {docs.length === 0 && <li className="text-[12px] text-muted-foreground">No indexed document.</li>}
                {docs.map((d) => (
                  <li key={d.doc_id} className="text-[12.5px] leading-snug">
                    <span className="line-clamp-2">{d.title}</span>
                    <span className="mt-0.5 block font-mono text-[10.5px] text-muted-foreground uppercase">
                      {d.language} · {d.format}
                      {d.page_count ? ` · ${d.page_count} pp.` : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/**
 * Switch between the accounts signed in in this tab. Each one has its own
 * token, obtained with its own password: switching never asks the server
 * to act as another user.
 */
function UserSwitcher({ account, accounts, onSwitch, onAddAccount, onSignOut, onSignOutAll }: Props) {
  const me = account.profile;
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button type="button" className="flex min-w-0 flex-1 items-center gap-2.5 rounded-lg px-2 py-1.5 text-left transition-colors hover:bg-accent">
          <UserBadge profile={me} />
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[13.5px] font-medium">{me.full_name}</span>
            <span className="block truncate font-mono text-[10.5px] text-muted-foreground">{me.role} · {me.username}</span>
          </span>
          <ChevronsUpDown className="size-3.5 shrink-0 text-muted-foreground" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent side="top" align="start" sideOffset={8} className="w-[17rem]">
        <DropdownMenuLabel className="font-mono text-[10.5px] tracking-[0.14em] uppercase">Signed in on this tab</DropdownMenuLabel>
        {accounts.map(({ profile }) => (
          <DropdownMenuItem key={profile.username} onSelect={() => onSwitch(profile.username)} className="gap-2.5 py-1.5">
            <UserBadge profile={profile} className="size-7 text-[10px]" />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[13px]">{profile.full_name}</span>
              <span className="flex flex-wrap gap-1 pt-0.5">
                {profile.groups.length ? profile.groups.map((g) => <DeptTag key={g} group={g} className="px-1 py-[2px] text-[9px]" />) : (
                  <span className="font-mono text-[10px] text-muted-foreground">all departments</span>
                )}
              </span>
            </span>
            {profile.username === me.username && <Check className="text-primary" />}
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={onAddAccount}>
          <UserPlus /> Sign in another account
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={onSignOut}>
          <LogOut /> Sign out {me.username}
        </DropdownMenuItem>
        {accounts.length > 1 && (
          <DropdownMenuItem variant="destructive" onSelect={onSignOutAll}>
            <LogOut /> Sign out of all accounts
          </DropdownMenuItem>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function ThemeToggle() {
  const [theme, setThemeState] = useState<Theme>(currentTheme);
  const next: Theme = theme === "dark" ? "light" : "dark";
  return (
    <Button
      variant="ghost"
      size="icon"
      aria-label={`Switch to ${next} mode`}
      title={`Switch to ${next} mode`}
      onClick={() => {
        setTheme(next);
        setThemeState(next);
      }}
    >
      {theme === "dark" ? <Sun /> : <Moon />}
    </Button>
  );
}
