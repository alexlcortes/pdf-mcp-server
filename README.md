# pdf-mcp-server

A local [Model Context Protocol](https://modelcontextprotocol.io) (MCP) server that lets Claude Desktop semantically search and read a local PDF file to answer questions about it.

## Why

Claude can't read large local files directly. This server exposes a small set of tools — list, summarize, search, and read specific pages — that Claude calls on demand while chatting with you, so it can answer questions grounded in the actual contents of your PDF instead of guessing.

## How it works

1. When the server starts, it indexes every PDF in the background, smallest first (a book that's already indexed is skipped in a moment). For each, it extracts text per page (`pdfplumber`, falling back to `pypdf`), cleans up extraction artifacts, and splits it into overlapping chunks.
2. Each chunk is embedded locally using `sentence-transformers` (`all-MiniLM-L6-v2` — no API key, runs offline) and stored in a persistent [Chroma](https://www.trychroma.com/) vector database (`.index/`), keyed by document + content hash so it only re-indexes when the PDF actually changes.
3. Claude calls `search_pdf` with a natural-language query — for one book, a list of books, or all of them at once — gets back the most semantically relevant chunks (with document and page numbers), and uses that to answer your question.

Indexing every book takes a while the first time (about 7 minutes for ~20 rulebooks on an M-series Mac) and again after an update that changes text extraction, but searches don't wait for it: a search across several books returns results from those already indexed and lists the rest under `still_indexing`. Searching a single book by name indexes it right away if needed. To index only on first search instead, set `PDF_MCP_BACKGROUND_INDEX` to `0`.

## Tools exposed

| Tool | Purpose |
|---|---|
| `list_pdfs` | List available documents (filenames without `.pdf`) |
| `search_pdf(query, document, max_results)` | Semantic search over one book, a list of books, or (no `document`) all of them, ranked together; returns document, text, page range, and relevance score |
| `find_exact_text(document, phrase, max_results)` | Literal, case-insensitive phrase search across every page — catches exact proper nouns (item/faction/NPC names) semantic search can miss |
| `get_pdf_page(document, page_number)` | Raw extracted text of one page |
| `get_pdf_summary(document, max_pages)` | Text of the first few pages, for a quick overview |
| `get_pdf_page_count(document)` | Total page count |
| `find_visual_pages(document)` | Pages that are mostly pictures (maps, art, portraits, handouts) — little extractable text, so view them as images |
| `list_page_images(document, page_number)` | Picture regions on a page, with positions as page fractions |
| `get_page_image(document, page_number, region)` | The page (or a region of it, to zoom in) as an image Claude can look at |
| `get_image(document, page_number, image_index)` | One picture from `list_page_images`, cropped and zoomed |
| `record_visual_note(document, page_number, kind, title, description, ...)` | Save what Claude saw in a picture (map, character, handout, ...) as a searchable note |
| `search_visual_notes(query, document, kind, max_results)` | Search saved notes, across every document by default — exact name matches first, then by meaning |
| `list_visual_notes(document, page_number)` | List saved notes, e.g. to see which pages are already catalogued |
| `delete_visual_note(note_id)` | Delete a note |

## Maps, artwork, and handouts

Text search can't see pictures, so the server also lets Claude look at pages directly. It renders a page (or part of one) as a JPEG and returns it to Claude, which reads it with its own vision — no extra model or API key needed.

- Pages with fewer than 80 words of extractable text are treated as *mostly visual*: `find_visual_pages` lists them, and `get_pdf_page` adds a note telling Claude to view the page instead of trusting the text.
- Images are capped at 1568 px on the long edge (Claude downsamples anything larger), so small map labels may need a closer look: `get_page_image` takes a `region` (`[x0, y0, x1, y1]` as fractions of the page, top-left origin) and renders smaller regions at higher resolution, up to 600 dpi.
- `list_page_images` merges picture pieces that touch (many PDFs slice one illustration into strips or tiles) and lists full-page pictures separately, since they're usually background textures.
- Each image Claude views costs roughly 1–1.5k tokens of context.

Try it in Claude Desktop with e.g. "Show me the floor plan on page 1 of Blade_Runner_RPG_Fiery_Angels_Maps_231128" or "Which pages of the map pack are maps? Describe the first one."

## Visual notes: cataloguing maps and art

Looking at a picture costs context every time, and search can't see pictures at all. So once Claude has looked at a map, portrait, or handout, it can record a **visual note**: a kind (`map`, `character`, `creature`, `scene`, `item`, `handout`, `diagram`, `other`), a title, a description, the names it shows, and any text in it. Notes are searchable with `search_visual_notes` — "which map has a sewer entrance?", "what does Ellis Vale look like?" — and `get_pdf_page` shows a page's notes alongside its text.

To catalogue a whole book, use one of the server's prompts. In Claude Desktop, open the **+** menu in the message box, choose **pdf-reader**, and pick:

| Prompt | Does |
|---|---|
| `catalog_maps(document, pages)` | Each map: areas and how they connect, exits, hazards, the key, and all labels |
| `catalog_art(document, pages)` | Character portraits, creatures, scenes, items: who or what, and what they look like |
| `transcribe_handouts(document, pages)` | Each handout's full text, plus what photos show |

Leave `pages` empty to work through every page `find_visual_pages` reports, or give a range such as `1-14`. Claude works in batches of about 10 pages, skips pages that already have notes, and checks in after each batch.

Notes are saved to `notes/visual_notes.json` (set `PDF_MCP_NOTES_FILE` to change it). It's plain JSON you can read, edit, or back up, and it's gitignored like `pdfs/`. Unlike `.index/`, it isn't a cache: deleting it deletes the notes. (The notes' search index lives in `.index/` and is rebuilt from the file automatically.) Recording a note for the same page region again replaces the old one.

## Naming your PDFs

A PDF's filename (without `.pdf`) is its document name: it's what `list_pdfs` returns and what Claude passes to every other tool. Claude sees only these names — no titles or descriptions — so keep them short and recognizable, and use the same name when you ask about a book. For example:

| File in `pdfs/` | Document name | Book |
|---|---|---|
| `FAGE.pdf` | `FAGE` | Fantasy AGE 2nd Edition Core Rulebook |
| `BREAK.pdf` | `BREAK` | BREAK!! RPG Core Rules |

Then just name the book in your question in Claude Desktop, e.g. "In FAGE, how does initiative work?" or "Look up the exact name *Opportunistic Butcher* in BREAK." If you don't name one, Claude picks from the names or searches each book in turn.

Renaming or removing a PDF is safe: it's re-indexed under its new name on the next search, and the old name's index entries are deleted when the server next starts. Visual notes are kept, though, under the old name: to carry them over, replace the old name with the new one in `notes/visual_notes.json`.

## Quick Start

1. **Install dependencies**
   ```bash
   uv sync
   ```
2. **Add your PDFs**
   Copy the PDFs you want to query into `pdfs/` (this folder is gitignored — PDFs are your own content, not part of the repo). Give each a short name — see [Naming your PDFs](#naming-your-pdfs).
3. **Test it locally with MCP Inspector** (a browser UI for calling tools directly, before involving Claude)
   ```bash
   uv run mcp dev src/pdf_mcp_server/server.py
   ```
   Open the URL printed in the terminal, click **Connect**, then go to the **Tools** tab and try `list_pdfs` to confirm your PDF is detected. Stop this process (Ctrl+C) once you're done testing.
4. **Find your absolute project path and `uv` path** (needed for the next step)
   ```bash
   pwd            # your project path
   which uv       # your uv path
   ```
5. **Register the server with Claude Desktop**
   Add an entry to `~/Library/Application Support/Claude/claude_desktop_config.json` (create the file if it doesn't exist) using the absolute paths from step 4 — see [Connecting to Claude Desktop](#connecting-to-claude-desktop) below for the exact JSON.
6. **Fully quit and reopen Claude Desktop**
   It only reads the config file at launch, so a config edit while it's running won't take effect until you restart.
7. **Verify the connection**
   In Claude Desktop, check the tools/plug icon in the chat UI — `pdf-reader` should appear as a connected server with its tools listed. Ask Claude a question about your PDF to confirm it calls `search_pdf` and answers using real content.

## Running locally (for testing)


Use the MCP Inspector to call tools manually in a browser before wiring into Claude Desktop:
```bash
uv run mcp dev src/pdf_mcp_server/server.py
```

## Connecting to Claude Desktop

Add this to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS), using **absolute paths** since Claude Desktop launches the server with its own working directory and minimal environment:

```json
{
  "mcpServers": {
    "pdf-reader": {
      "command": "/absolute/path/to/uv",
      "args": [
        "--directory", "/absolute/path/to/pdf-mcp-server",
        "run", "pdf-mcp-server"
      ],
      "env": {
        "PDF_DIR": "/absolute/path/to/pdf-mcp-server/pdfs",
        "PDF_MCP_INDEX_DIR": "/absolute/path/to/pdf-mcp-server/.index"
      }
    }
  }
}
```

Fully quit and reopen Claude Desktop afterward — it only reads this file at launch.

## Known limitations (v1)

- Chunking is fixed-size (character-based), not section-aware — a chunk can span unrelated content (e.g. a short lore blurb next to an unrelated stat table).
- Two-column pages are read column by column, but more complex layouts — three or more columns, a full-width section above two columns, rotated/sidebar elements (e.g. character sheet forms) — can still come out in a garbled reading order. This is a limitation of coordinate-based PDF text extraction, not specific to this tool.
- Semantic search uses a small local model that matches meaning loosely. Across many books, a big book can outrank the right small one, and version numbers or codes ("5.2.1") count for little: describe what you're after ("revised rules for monster actions"), name the book, or use `find_exact_text` for exact terms.
- `list_page_images` reports picture *regions*, not what they show: decorative page borders and frames are listed alongside real illustrations. Claude has to look to tell them apart.
- The "mostly visual" check is a word count, so a page with a large illustration *and* plenty of text isn't flagged; Claude can still view any page with `get_page_image`.
