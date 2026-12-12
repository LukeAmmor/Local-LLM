/**
 * The side panel of a cited source: the passage given to the LLM, and for a
 * PDF the page it comes from, rendered by the backend as an image with the
 * passage marked in yellow (arrows when it runs over several pages). A DOCX has no fixed pages
 * (Word lays them out when it opens the file), so it is cited by its section.
 */
import { useState } from "react";
import { ChevronLeft, ChevronRight, FileText } from "lucide-react";
import { CitationChip, DeptTag, Eyebrow } from "@/components/marks";
import { SidePanel } from "@/components/SidePanel";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { usePageImage } from "@/hooks/usePageImage";
import { pageLabel } from "@/lib/format";
import type { DocumentInfo, Source } from "@/lib/types";

interface Props {
  source: Source;
  document: DocumentInfo | undefined;
  token: string;
  onClose: () => void;
}

export function SourcePanel({ source, document, token, onClose }: Props) {
  const pages = pageLabel(source);
  const kind = source.page_start === null ? "DOCX" : "PDF";
  return (
    <SidePanel title={<><Eyebrow>Source</Eyebrow><CitationChip number={source.number} active /></>} onClose={onClose}>
      <div className="flex flex-wrap items-center gap-2">
        {document && <DeptTag group={document.department} />}
        <span className="font-mono text-[11px] text-muted-foreground uppercase">{source.language} · {kind}</span>
      </div>
      <h2 className="mt-3 font-serif text-[1.35rem] leading-snug tracking-[-0.01em]">{source.title}</h2>
      <p className="mt-2 font-mono text-[12px] leading-relaxed text-muted-foreground">
        {source.section && <>§ {source.section}</>}
        {source.section && pages && " · "}
        {pages}
      </p>

      <Eyebrow className="mt-7">Passage given to the model</Eyebrow>
      <blockquote className="mt-2.5 border-l-2 border-primary pl-4 font-serif text-[0.98rem] leading-[1.7] whitespace-pre-line">
        {source.text}
      </blockquote>

      {source.page_start === null ? (
        <div className="mt-8 flex gap-3 rounded-lg border border-dashed p-4 text-[13px] text-muted-foreground">
          <FileText className="mt-0.5 size-4 shrink-0" />
          <p>
            Word document: cited by section. A .docx file has no fixed pages (Word lays them out when it opens the
            file), so Folio shows the section instead of a page image.
          </p>
        </div>
      ) : (
        <PageViewer key={source.chunk_id ?? `${source.doc_id}-${source.page_start}`} token={token} source={source} />
      )}
    </SidePanel>
  );
}

function PageViewer({ token, source }: { token: string; source: Source }) {
  const first = source.page_start as number;
  const last = source.page_end ?? first;
  const [page, setPage] = useState(first);
  const image = usePageImage(token, source.doc_id, page, source.chunk_id);

  return (
    <div className="mt-8">
      <div className="flex items-center justify-between">
        <Eyebrow>Page {page} of the document</Eyebrow>
        {last > first && (
          <div className="flex items-center gap-1">
            <Button variant="ghost" size="icon-xs" disabled={page <= first} onClick={() => setPage(page - 1)} aria-label="Previous page">
              <ChevronLeft />
            </Button>
            <span className="font-mono text-[11px] text-muted-foreground">{page - first + 1}/{last - first + 1}</span>
            <Button variant="ghost" size="icon-xs" disabled={page >= last} onClick={() => setPage(page + 1)} aria-label="Next page">
              <ChevronRight />
            </Button>
          </div>
        )}
      </div>
      <div className="mt-2.5 overflow-hidden rounded-[3px] border bg-white shadow-paper">
        {image.url ? (
          <img src={image.url} alt={`Page ${page} of ${source.title}`} className="animate-rise block w-full dark:brightness-[0.92]" />
        ) : image.error ? (
          <p className="p-6 text-sm text-destructive">The page image could not be loaded: {image.error}</p>
        ) : (
          <Skeleton className="aspect-[1/1.414] w-full rounded-none" />
        )}
      </div>
    </div>
  );
}
