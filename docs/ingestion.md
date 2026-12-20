# Ingestion and chunking

From a file to passages ready to embed. Modules `manifest`, `download`,
`parsing`, `cleaning`, `langdetect`, `chunking`, run by `ingest`
(Phase 1). Embedding and storage: [embeddings.md](embeddings.md).

```powershell
uv run python -m app.download          # fetch and check the files of data/manifest.yaml
uv run python -m app.ingest --dry-run  # parse, clean, chunk only -> data/processed/chunks/<doc_id>.jsonl
uv run python -m app.ingest            # + embed and store; skips unchanged documents
uv run python -m app.ingest --force    # required after a change in parsing, cleaning or chunking code
```

## What it does

```mermaid
flowchart LR
    M["manifest entry"] --> D["download + check"] --> P["parse: blocks<br/>text, page, heading level"]
    P --> C["clean"] --> L{"English or French?"}
    L -->|"no"| X["skipped, with a message"]
    L -->|"yes"| K["chunk: at most 400 tokens"] --> E["embed + store<br/>(embeddings.md)"]
```

**The manifest** (`data/manifest.yaml`) is the one list of documents: id,
title, path, department, language, `allowed_groups`, source URL. Pydantic
validates it at load time: a missing field, a duplicated id, a path outside
its department folder or a malformed group name stops the program. A typo in
`allowed_groups` would be an access-control bug, so it must fail loudly. Two
optional fields: `manual_download: true` (the site refuses scripts; the file
is placed by hand) and `exclude: <reason>` (kept as a documented finding,
never indexed: the three Arabic files).

**Download** (`app.download`) skips files already there, writes to a `.part`
file renamed only when complete, and checks each file: characters per page
("possible scan" under 200), nearly empty pages, declared against detected
language.

**Parse** (`app.parsing`) gives a list of blocks: text, page, heading or not,
heading level.
- PDF: PyMuPDF's "dict" mode gives blocks, lines and spans with their font
  size and bold flag. The body size is the most common size, counted in
  characters. A block is a heading when it is short (at most 150 characters
  and 3 lines), has at least 3 letters besides numbers ("III" alone is
  decoration) and is at least 1 point larger than the body or bold. Levels
  come from font sizes (sizes less than 1 point apart share a level, at most
  3 levels). Two same-level headings just below each other are merged.
- Blocks keep the order the PDF stores them in. Sorting by position mixes
  two-column pages line by line.
- DOCX: python-docx gives paragraphs and table rows in order. Headings come
  from Word's outline level (what builds Word's table of contents), so custom
  styles such as "REGs H1" count; then from the style name. A DOCX has no
  pages (see the questions below).

**Clean** (`app.cleaning`), in order:
1. Headers and footers: text in the top or bottom 8% of the page that repeats
   on at least 3 pages (digits ignored), and lone page numbers.
2. Unicode NFKC ("ﬁ" becomes "fi"), invisible characters removed.
3. A word cut by a hyphen at a line end is joined when the next line starts
   in lowercase ("infor-mation"); "Jean-Pierre" and "COVID-19" keep theirs.
4. Lines of a paragraph joined, except before a list item.
5. Dot leaders of tables of contents collapsed to " … ".
6. Blocks without a letter or digit, and lone roman numerals, dropped.

**Language** (`app.langdetect`): fewer than half Latin letters gives "other";
otherwise a vote between frequent English and French words. A document whose
language is not in `supported_languages` (en, fr) is skipped, and its old
chunks removed. Each chunk also stores its own detected language.

**Chunk** (`app.chunking`):
1. Each paragraph gets its section path from the headings above it
   ("Section III > Procurement Methods").
2. Paragraphs are split into sentences, the pieces that are packed.
3. Sentences are added until the next one would pass 400 bge-m3 tokens.
4. A heading starts a new chunk, unless the current one is still under 25%
   of the size (short bold lines would otherwise make tiny chunks).
5. When a chunk is cut because it is full, the next one repeats its last
   sentences, up to 15% (60 tokens). No overlap after a heading.
6. Each chunk keeps its pages, its section (shown in citations), every
   section it covers, and two texts: `text` (shown to the user) and
   `embed_text` = "Title > Section" + text (what the embedder and the
   reranker read).

**Registry** (`app.db`, table `indexed_documents`): the SHA-256 of the file
and a settings key (model, chunk size, overlap, header) per collection. Same
file and same settings: skipped. The key does not include our code, hence
`--force` after a code change.

## Measured

| What | Result |
|---|---|
| Corpus | 9 documents, 789 chunks (393 EN, 396 FR); 3 Arabic files excluded |
| Speed of the embedding step | about 0.05 s per chunk on the GPU, 1.8 s on the CPU (Phase 0) |
| Chunk size, hybrid + rerank (Phase 5) | MRR 0.932 at 400 tokens, 0.914 at 256, 0.911 at 800 (and 800 misses one question, needs an 8k context) |
| Header "Title > Section" | nDCG@10 0.713 with, 0.678 without; unanswerable refused 20/24 with, 19/24 without, 1 wrong refusal without |
| Page numbers | every one of the 535 PDF chunks found again on its own pages by the highlight code (step 7.5), none 3 pages further |
| DOCX page markers | 145 markers for 151 pages, drift up to 8 pages: DOCX chunks have no page |
| Arabic | 3 of 4 Arabic PDFs gave broken text (font mappings): dropped ([corpus.md](corpus.md)) |

## Likely jury questions

**Why 400 tokens?** Five passages of about 450 tokens (with the header) and
the instructions fit the LLM's 4,096-token context, the size that fits the
8 GB GPU (Phase 0). The Phase 5 test then compared 256, 400 and 800: 256 was
as good, 800 lost a question and needed twice the context.

**Why count with bge-m3's tokenizer?** The limit belongs to the embedder; the
same tokenizer gives exact counts.

**Why overlap only when a chunk is full?** A sentence near the cut is then in
both chunks, so the search still finds it. After a heading a new section
starts, and repeating the end of the previous section would mix two topics.

**Why is a DOCX cited by section and not by page?** A DOCX has no fixed
pages: Word lays them out each time it opens the file. Its saved page-break
markers drifted by up to 8 pages on our document, so a page number would
send the user to the wrong place.

**What about scanned PDFs?** None in the corpus. `app.download` flags them
("possible scan"); OCR is future work.

**How do you know the chunks are right?** `--dry-run` writes every chunk to a
JSONL file that we read; 37 test functions cover parsing, cleaning,
chunking, language detection and the manifest; the highlight check located
every PDF chunk on its pages.

**Why a stop-word vote and not a language-detection package?** Two languages
only: 47 lines that can be explained one by one.
