/**
 * The panel that slides in on the right: a source passage (chat page) or
 * an audit entry (admin page). On a wide screen it sits next to the page;
 * on a narrow one it covers the page. Escape or the X closes it.
 */
import { useEffect, type ReactNode } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";

export function SidePanel({ title, onClose, children }: { title: ReactNode; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside className="animate-panel fixed inset-y-0 right-0 z-40 flex w-full max-w-[30rem] flex-col border-l bg-popover shadow-2xl xl:static xl:z-auto xl:w-[30rem] xl:shrink-0 xl:shadow-none">
      <header className="flex h-14 shrink-0 items-center justify-between border-b px-5">
        <div className="flex min-w-0 items-center gap-2">{title}</div>
        <Button variant="ghost" size="icon-sm" onClick={onClose} aria-label="Close the panel" title="Close (Esc)">
          <X />
        </Button>
      </header>
      <div className="flex-1 overflow-y-auto px-6 py-6">{children}</div>
    </aside>
  );
}
