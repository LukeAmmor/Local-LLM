/**
 * The records page.
 *   admin    tabs: the whole audit log, the users, the indexed documents
 *   manager  the audit log of their departments only (the backend filters
 *            it: questions asked by users who share one of the manager's
 *            groups, public excluded)
 * Employees never see this page (and the backend answers 403).
 *
 * A click on an audit row opens its detail in the side panel: who asked,
 * which departments were searched, the chat and (for a follow-up) the
 * rewritten question and the exact search text (previous question + this
 * one), the answer, the LLM token counts,
 * the passages given to the LLM (cited or not) and every candidate the
 * search retrieved, with its dense and sparse ranks and its rerank score.
 * Chats themselves are never shown here: the audit log is the record.
 */
import { useState, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, RotateCw } from "lucide-react";
import { AnswerText } from "@/components/AnswerText";
import { DeptTag, Eyebrow } from "@/components/marks";
import { SidePanel } from "@/components/SidePanel";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useLoad } from "@/hooks/useLoad";
import { getAdminDocuments, getAudit, getUsers } from "@/lib/api";
import { departmentName, sortDepartments } from "@/lib/departments";
import { formatDateTime, formatSeconds } from "@/lib/format";
import type { Account } from "@/lib/session";
import type { AuditEntry } from "@/lib/types";
import { cn } from "@/lib/utils";

const PAGE_SIZE = 25;

export function AdminPage({ account }: { account: Account }) {
  const [selected, setSelected] = useState<AuditEntry | null>(null);
  const isAdmin = account.profile.role === "admin";
  const departments = account.profile.groups.map(departmentName).join(", ");

  const audit = <AuditLog token={account.token} selectedId={selected?.id ?? null} onSelect={setSelected} />;
  return (
    <div className="flex min-w-0 flex-1">
      <div className="min-w-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-6xl px-8 pt-14 pb-16">
          <Eyebrow className="animate-rise text-primary">{isAdmin ? "Administration" : "Department records"}</Eyebrow>
          <h1 className="animate-rise mt-3 font-serif text-[2.6rem] leading-tight tracking-[-0.025em] [animation-delay:60ms]">
            {isAdmin ? "The register" : `Questions asked in ${departments}`}
          </h1>
          <p className="animate-rise mt-2 max-w-2xl text-[15px] text-muted-foreground [animation-delay:120ms]">
            {isAdmin
              ? "Every question asked, every account and every indexed document."
              : `Questions asked by members of ${departments}. Questions from other departments are not shown.`}
          </p>
          <div className="animate-rise mt-10 [animation-delay:180ms]">
            {isAdmin ? (
              <Tabs defaultValue="audit">
                <TabsList variant="line" className="mb-6">
                  <TabsTrigger value="audit">Audit log</TabsTrigger>
                  <TabsTrigger value="users">Users</TabsTrigger>
                  <TabsTrigger value="documents">Documents</TabsTrigger>
                </TabsList>
                <TabsContent value="audit">{audit}</TabsContent>
                <TabsContent value="users"><UsersTable token={account.token} /></TabsContent>
                <TabsContent value="documents"><DocumentsTable token={account.token} /></TabsContent>
              </Tabs>
            ) : (
              audit
            )}
          </div>
        </div>
      </div>
      {selected && (
        <SidePanel title={<Eyebrow>Audit entry No. {selected.id}</Eyebrow>} onClose={() => setSelected(null)}>
          <AuditDetail entry={selected} />
        </SidePanel>
      )}
    </div>
  );
}

function Status({ message, error }: { message?: string; error?: string | null }) {
  if (error) return <p className="py-6 text-sm text-destructive">{error}</p>;
  return <p className="py-6 text-sm text-muted-foreground">{message}</p>;
}

function Groups({ groups }: { groups: string[] }) {
  return (
    <span className="flex flex-wrap gap-1">
      {groups.length ? sortDepartments(groups).map((g) => <DeptTag key={g} group={g} />) : <span className="text-muted-foreground">—</span>}
    </span>
  );
}

function Outcome({ entry }: { entry: AuditEntry }) {
  if (entry.status === "error") return <span className="text-destructive">Error</span>;
  if (!entry.answered) return <span className="font-serif text-muted-foreground italic">I don't know</span>;
  const cited = entry.passages.filter((p) => p.cited).length;
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="size-1.5 rounded-full bg-primary" /> Answered
      <span className="font-mono text-[11px] text-muted-foreground">· {cited} cited</span>
    </span>
  );
}

function AuditLog({ token, selectedId, onSelect }: { token: string; selectedId: number | null; onSelect: (e: AuditEntry) => void }) {
  const [offset, setOffset] = useState(0);
  const { data, error, loading, reload } = useLoad(() => getAudit(token, PAGE_SIZE, offset, ""), `${token}:${offset}`);
  const total = data?.total ?? 0;

  return (
    <div>
      <div className="mb-3 flex items-center justify-between">
        <span className="font-mono text-[11px] text-muted-foreground">
          {data ? `${total ? offset + 1 : 0}–${Math.min(offset + PAGE_SIZE, total)} of ${total} ${total === 1 ? "entry" : "entries"}` : " "}
        </span>
        <div className="flex items-center gap-1">
          <Button variant="ghost" size="icon-sm" onClick={reload} aria-label="Refresh" title="Refresh">
            <RotateCw className={cn(loading && "animate-spin")} />
          </Button>
          <Button variant="ghost" size="icon-sm" disabled={offset === 0} onClick={() => setOffset(offset - PAGE_SIZE)} aria-label="Newer entries">
            <ChevronLeft />
          </Button>
          <Button variant="ghost" size="icon-sm" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)} aria-label="Older entries">
            <ChevronRight />
          </Button>
        </div>
      </div>
      {error || !data ? (
        <Status message="Loading…" error={error} />
      ) : data.entries.length === 0 ? (
        <Status message="No question has been asked yet." />
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <Th>No.</Th><Th>When</Th><Th>Asked by</Th><Th>Question</Th><Th>Result</Th><Th className="text-right">Time</Th>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.entries.map((entry) => (
              <TableRow
                key={entry.id}
                onClick={() => onSelect(entry)}
                data-state={entry.id === selectedId ? "selected" : undefined}
                className="cursor-pointer"
              >
                <TableCell className="font-mono text-[12px] text-muted-foreground">{entry.id}</TableCell>
                <TableCell className="font-mono text-[12px] whitespace-nowrap">{formatDateTime(entry.created_at)}</TableCell>
                <TableCell>
                  <span className="block font-mono text-[12px]">{entry.username}</span>
                  <span className="mt-1 flex gap-1"><Groups groups={entry.user_groups} /></span>
                </TableCell>
                <TableCell className="max-w-[26rem] min-w-[13rem]">
                  <span className="line-clamp-2 font-serif text-[0.98rem] leading-snug whitespace-normal">{entry.question}</span>
                </TableCell>
                <TableCell className="text-[13px] whitespace-nowrap"><Outcome entry={entry} /></TableCell>
                <TableCell className="text-right font-mono text-[12px] text-muted-foreground">{formatSeconds(entry.seconds)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </div>
  );
}

function Th({ children, className }: { children: ReactNode; className?: string }) {
  return <TableHead className={cn("font-mono text-[10.5px] tracking-[0.12em] text-muted-foreground uppercase", className)}>{children}</TableHead>;
}

function AuditDetail({ entry }: { entry: AuditEntry }) {
  const given = new Map(entry.passages.map((p) => [p.chunk_id, p]));
  return (
    <div className="space-y-7">
      <div className="font-mono text-[12px] text-muted-foreground">
        {formatDateTime(entry.created_at)} · {formatSeconds(entry.seconds)} · {entry.mode}
        {entry.reranked ? " + rerank" : ""} · {entry.language}
      </div>

      <dl className="grid grid-cols-[6.5rem_1fr] gap-x-3 gap-y-2.5 text-[13px]">
        <dt className="text-muted-foreground">Asked by</dt>
        <dd><span className="font-mono">{entry.username}</span> <span className="text-muted-foreground">({entry.role})</span></dd>
        <dt className="text-muted-foreground">Own groups</dt>
        <dd><Groups groups={entry.user_groups} /></dd>
        <dt className="text-muted-foreground">Searched</dt>
        <dd><Groups groups={entry.groups} /></dd>
        {entry.chat_id !== null && (
          <>
            <dt className="text-muted-foreground">Chat</dt>
            <dd className="font-mono">No. {entry.chat_id}{entry.rewritten_question ? " · follow-up" : ""}</dd>
          </>
        )}
        {entry.prompt_tokens !== null && (
          <>
            <dt className="text-muted-foreground">LLM tokens</dt>
            <dd className="font-mono">
              {/* each count stays on one line: the line may break only between them */}
              <span className="whitespace-nowrap">{entry.prompt_tokens} read</span> ·{" "}
              <span className="whitespace-nowrap">{entry.answer_tokens} written</span>
              {entry.rewrite_prompt_tokens !== null && (
                <>
                  {" "}· <span className="whitespace-nowrap">rewrite read {entry.rewrite_prompt_tokens}</span>
                </>
              )}
            </dd>
          </>
        )}
      </dl>

      <div>
        <Eyebrow>Question</Eyebrow>
        <p className="mt-2 font-serif text-[1.2rem] leading-snug">{entry.question}</p>
        {entry.rewritten_question && (
          <>
            <Eyebrow className="mt-4">Searched as (rewritten from the chat)</Eyebrow>
            <p className="mt-2 font-serif text-[1.05rem] leading-snug text-muted-foreground italic">{entry.rewritten_question}</p>
          </>
        )}
        {entry.search_text && (
          <>
            <Eyebrow className="mt-4">Search text (previous question + this one)</Eyebrow>
            <p className="mt-2 font-mono text-[12.5px] whitespace-pre-line text-muted-foreground">{entry.search_text}</p>
          </>
        )}
      </div>

      <div>
        <Eyebrow>Answer</Eyebrow>
        {entry.status === "error" ? (
          <p className="mt-2 font-mono text-[12px] break-words text-destructive">{entry.error}</p>
        ) : entry.answered ? (
          <AnswerText text={entry.answer ?? ""} className="mt-2 text-[0.98rem]" />
        ) : (
          <p className="mt-2 font-serif italic">{entry.answer}</p>
        )}
      </div>

      <div>
        <Eyebrow>Retrieved candidates ({entry.retrieved.length})</Eyebrow>
        <p className="mt-1.5 text-[12px] text-muted-foreground">
          Hybrid search: dense and sparse ranks fused (RRF), then reranked. The top passages go to the model as [n].
        </p>
        <table className="mt-3 w-full text-[12px]">
          <thead>
            <tr className="border-b text-left font-mono text-[10px] tracking-[0.1em] text-muted-foreground uppercase">
              <th className="py-1.5 pr-2 font-medium">#</th>
              <th className="py-1.5 pr-2 font-medium">Chunk</th>
              <th className="py-1.5 pr-2 text-right font-medium">Dense</th>
              <th className="py-1.5 pr-2 text-right font-medium">Sparse</th>
              <th className="py-1.5 pr-2 text-right font-medium">Rerank</th>
              <th className="py-1.5 text-right font-medium">LLM</th>
            </tr>
          </thead>
          <tbody className="font-mono">
            {entry.retrieved.map((r, i) => {
              const passage = given.get(r.chunk_id);
              return (
                <tr key={r.chunk_id} className={cn("border-b border-border/60", passage?.cited && "bg-primary/7")}>
                  <td className="py-1.5 pr-2 text-muted-foreground">{i + 1}</td>
                  <td className="max-w-[11rem] truncate py-1.5 pr-2" title={r.chunk_id}>{r.chunk_id}</td>
                  <td className="py-1.5 pr-2 text-right">{r.ranks.dense ?? "—"}</td>
                  <td className="py-1.5 pr-2 text-right">{r.ranks.sparse ?? "—"}</td>
                  <td className="py-1.5 pr-2 text-right">{r.rerank_score === null ? "—" : r.rerank_score.toFixed(3)}</td>
                  <td className={cn("py-1.5 text-right", passage?.cited ? "text-primary" : "text-muted-foreground")}>
                    {passage ? `[${passage.number}]${passage.cited ? " cited" : ""}` : ""}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function UsersTable({ token }: { token: string }) {
  const { data, error } = useLoad(() => getUsers(token), token);
  if (!data) return <Status message="Loading…" error={error} />;
  return (
    <Table>
      <TableHeader>
        <TableRow><Th>User</Th><Th>Role</Th><Th>Own groups</Th><Th>Searches</Th></TableRow>
      </TableHeader>
      <TableBody>
        {data.map((user) => (
          <TableRow key={user.username}>
            <TableCell>
              <span className="block text-[14px]">{user.full_name}</span>
              <span className="font-mono text-[12px] text-muted-foreground">{user.username}</span>
            </TableCell>
            <TableCell className="font-mono text-[12px]">{user.role}</TableCell>
            <TableCell><Groups groups={user.groups} /></TableCell>
            <TableCell><Groups groups={user.effective_groups} /></TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

function DocumentsTable({ token }: { token: string }) {
  const { data, error } = useLoad(() => getAdminDocuments(token), token);
  if (!data) return <Status message="Loading…" error={error} />;
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <Th>Document</Th><Th>Department</Th><Th>Readable by</Th><Th>Lang · format</Th>
          <Th className="text-right">Pages</Th><Th className="text-right">Chunks</Th><Th>Indexed</Th>
        </TableRow>
      </TableHeader>
      <TableBody>
        {data.map((doc) => (
          <TableRow key={doc.doc_id}>
            <TableCell className="max-w-[24rem]">
              <span className="line-clamp-2 font-serif text-[0.98rem] leading-snug whitespace-normal">{doc.title}</span>
              <span className="font-mono text-[11.5px] text-muted-foreground">{doc.doc_id}</span>
            </TableCell>
            <TableCell><DeptTag group={doc.department} /></TableCell>
            <TableCell><Groups groups={doc.allowed_groups} /></TableCell>
            <TableCell className="font-mono text-[12px] uppercase">{doc.language} · {doc.format}</TableCell>
            <TableCell className="text-right font-mono text-[12px]">{doc.page_count ?? "—"}</TableCell>
            <TableCell className={cn("text-right font-mono text-[12px]", doc.chunks === 0 && "text-destructive")}>{doc.chunks}</TableCell>
            <TableCell className="font-mono text-[12px] whitespace-nowrap text-muted-foreground">
              {doc.indexed_at ? formatDateTime(doc.indexed_at) : "not indexed"}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
