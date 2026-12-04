/**
 * The user's chats in the sidebar, latest question first (the backend sorts
 * them). A click opens a chat; the ⋯ menu renames it (edited in place: Enter
 * saves, Escape cancels) or deletes it (after a confirmation). A locked chat
 * (memory full) shows a lock and stays readable.
 *
 * Only the signed-in user's own chats are ever listed: the backend answers
 * GET /api/chats with that user's chats only, whoever asks.
 */
import { useRef, useState } from "react";
import { Lock, MoreHorizontal, Pencil, Trash2 } from "lucide-react";
import { Eyebrow } from "@/components/marks";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { describeError } from "@/lib/api";
import type { ChatSummary } from "@/lib/types";
import { cn } from "@/lib/utils";

interface Props {
  chats: ChatSummary[] | null; // null: still loading
  error: string | null;
  active: number | null | undefined; // the chat shown (null: a new chat; undefined: another page)
  onOpen: (id: number) => void;
  onRename: (id: number, title: string) => Promise<void>;
  onDelete: (id: number) => Promise<void>;
}

export function ChatList({ chats, error, active, onOpen, onRename, onDelete }: Props) {
  const [editing, setEditing] = useState<number | null>(null);
  const [deleting, setDeleting] = useState<ChatSummary | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  async function attempt(action: () => Promise<void>, what: string) {
    setFailure(null);
    try {
      await action();
    } catch (e) {
      setFailure(`Could not ${what}: ${describeError(e)}`);
    }
  }

  return (
    <div>
      <Eyebrow className="px-2">Chats</Eyebrow>
      {failure && <p className="mt-2 px-2 text-[12px] text-destructive">{failure}</p>}
      {error ? (
        <p className="mt-2 px-2 text-[12px] text-destructive">The chats could not be loaded: {error}</p>
      ) : chats === null ? (
        <p className="mt-2 px-2 text-[12px] text-muted-foreground">Loading…</p>
      ) : chats.length === 0 ? (
        <p className="mt-2 px-2 text-[12px] leading-relaxed text-muted-foreground">No chat yet: your first question starts one.</p>
      ) : (
        <ul className="mt-2 space-y-px">
          {chats.map((chat) =>
            editing === chat.id ? (
              <li key={chat.id}>
                <RenameField
                  title={chat.title}
                  onDone={(title) => {
                    setEditing(null);
                    if (title && title !== chat.title) attempt(() => onRename(chat.id, title), "rename the chat");
                  }}
                />
              </li>
            ) : (
              <li key={chat.id} className="group/chat relative">
                <button
                  type="button"
                  onClick={() => onOpen(chat.id)}
                  aria-current={active === chat.id ? "page" : undefined}
                  title={chat.title}
                  className={cn(
                    "relative flex w-full items-center gap-2 rounded-md py-1.5 pr-8 pl-2.5 text-left text-[13.5px] transition-colors",
                    active === chat.id ? "bg-card font-medium text-foreground shadow-xs" : "text-muted-foreground hover:bg-accent hover:text-foreground",
                  )}
                >
                  {active === chat.id && <span className="absolute inset-y-1.5 left-0 w-[3px] rounded-r bg-primary" />}
                  <span className="min-w-0 flex-1 truncate">{chat.title}</span>
                  {chat.locked && <Lock className="size-3 shrink-0 text-muted-foreground" aria-label="Memory full" />}
                </button>
                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <button
                      type="button"
                      aria-label={`Actions for ${chat.title}`}
                      className="absolute top-1/2 right-1 grid size-6 -translate-y-1/2 place-items-center rounded text-muted-foreground opacity-0 transition-opacity group-hover/chat:opacity-100 hover:bg-muted hover:text-foreground focus-visible:opacity-100 aria-expanded:opacity-100"
                    >
                      <MoreHorizontal className="size-4" />
                    </button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="start" side="right" className="w-40">
                    <DropdownMenuItem onSelect={() => setEditing(chat.id)}>
                      <Pencil /> Rename
                    </DropdownMenuItem>
                    <DropdownMenuItem variant="destructive" onSelect={() => setDeleting(chat)}>
                      <Trash2 /> Delete
                    </DropdownMenuItem>
                  </DropdownMenuContent>
                </DropdownMenu>
              </li>
            ),
          )}
        </ul>
      )}

      <AlertDialog open={deleting !== null} onOpenChange={(open) => !open && setDeleting(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete this chat?</AlertDialogTitle>
            <AlertDialogDescription>
              “{deleting?.title}” and its answers will disappear from your chats. The audit log keeps its record of the
              questions.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                const chat = deleting;
                if (chat) attempt(() => onDelete(chat.id), "delete the chat");
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

/**
 * The title being edited: Enter or leaving the field saves, Escape cancels
 * (onDone with null). `finished` makes sure onDone runs once: removing a
 * focused field can also fire its blur event. The backend checks the length.
 */
function RenameField({ title, onDone }: { title: string; onDone: (title: string | null) => void }) {
  const [value, setValue] = useState(title);
  const finished = useRef(false);
  const finish = (result: string | null) => {
    if (finished.current) return;
    finished.current = true;
    onDone(result);
  };
  return (
    <input
      autoFocus
      value={value}
      aria-label="Chat title"
      onChange={(event) => setValue(event.target.value)}
      onFocus={(event) => event.currentTarget.select()}
      onKeyDown={(event) => {
        if (event.key === "Enter") finish(value.trim());
        if (event.key === "Escape") finish(null);
      }}
      onBlur={() => finish(value.trim())}
      className="w-full rounded-md border border-primary/45 bg-card px-2.5 py-1.5 text-[13.5px] outline-none"
    />
  );
}
