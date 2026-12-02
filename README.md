# pdf-mcp-server

[![Tests](https://github.com/alexlcortes/pdf-mcp-server/actions/workflows/tests.yml/badge.svg)](https://github.com/alexlcortes/pdf-mcp-server/actions/workflows/tests.yml)

A local [Model Context Protocol](https://modelcontextprotocol.io) (MCP) server that lets Claude Desktop search and read your own PDFs (built for tabletop RPG rulebooks, maps, and handouts) and answer questions from what's actually in them. It also lets Claude look at maps and artwork and keep searchable notes about them. Everything runs on your computer. To install it, see [Setup](#setup).

## Why

Claude can't read large local files directly. This server exposes a small set of tools — list, summarize, search, and read specific pages — that Claude calls on demand while chatting with you, so it can answer questions grounded in the actual contents of your PDF instead of guessing.

## How it works

1. When the server starts, it indexes every PDF in the background, smallest first (a book that's already indexed is skipped in a moment). For each, it extracts text per page (`pdfplumber`, falling back to `pypdf`), cleans up extraction artifacts (two-column pages read column by column, words split by hidden layout characters rejoined), drops page furniture (a store's purchase watermark with your name and order number, running navigation bars and titles), and splits it into overlapping chunks.
2. Each chunk is embedded locally using `sentence-transformers` (`all-MiniLM-L6-v2` — no API key, runs offline) and stored in a single SQLite file (`.index/vectors.sqlite3`), keyed by document + content hash so it only re-indexes when the PDF actually changes. Searches score every chunk, which is exact and takes about 30 ms for a shelf of rulebooks. Several copies of the server (from different apps, or two Claude Desktop windows) can use the same index at once: SQLite handles the locking, and each copy picks up the others' changes. The extracted page text is saved there too (`.index/text/`), so later runs read a book's text back in a moment instead of re-extracting it.
3. Claude calls `search_pdf` with a natural-language query — for one book, a list of books, or all of them at once — gets back the most semantically relevant chunks (with document and page numbers), and uses that to answer your question.

Indexing every book takes a while the first time (about 7 minutes for ~20 rulebooks on an M-series Mac) and again after an update that changes text extraction, but searches don't wait for it: a search across several books returns results from those already indexed and lists the rest under `still_indexing`. Searching a single book by name indexes it right away if needed. To index only on first search instead, set `PDF_MCP_BACKGROUND_INDEX` to `0`.

## Tools exposed

| Tool | Purpose |
|---|---|
| `list_pdfs` | List available documents (filenames without `.pdf`) |
| `search_pdf(query, document, max_results, game)` | Semantic search over one book, a list of books, a game's books, or (no `document`) all of them, ranked together; returns document, text, PDF and printed page range, and relevance score |
| `find_exact_text(phrase, document, max_results, game)` | Literal, case-insensitive phrase search over one book, a list, a game's books, or (no `document`) all of them — catches exact proper nouns (item/faction/NPC names) semantic search can miss, with a count of matches per book |
| `get_pdf_page(document, page_number)` | Raw extracted text of one page, with its printed page number |
| `get_page_range(document, first_page, last_page)` | Up to 20 consecutive pages in one call, each with its printed page number |
| `get_outline(document, max_depth, section)` | The book's bookmarks: chapter and section titles with the pages each covers |
| `gather_topic(game, terms, queries)` | Where a topic is covered across a game's books: sections whose titles name it (with the book's own terms from their headings), plus related pages elsewhere found by searching, each with printed pages — a map to read from, not the text |
| `list_games` / `register_game(game, title, documents)` | The games in the library and which PDFs make up each (see [Games and page numbers](#games-and-page-numbers)) |
| `check_page_numbers(document)` / `set_page_numbers(document, ranges)` | Compare a book's printed page numbers with the numbers on its pages, and record corrections |
| `get_pdf_summary(document, max_pages)` | Text of the first few pages, for a quick overview |
| `get_pdf_page_count(document)` | Total page count |
| `find_visual_pages(document)` | Pages that are mostly pictures (maps, art, portraits, handouts) — little extractable text, so view them as images |
| `list_page_images(document, page_number)` | Picture regions on a page, with positions as page fractions |
| `get_page_image(document, page_number, region)` | The page (or a region of it, to zoom in) as an image Claude can look at |
| `get_image(document, page_number, image_index)` | One picture from `list_page_images`, cropped and zoomed |
| `get_page_thumbnails(document, first_page, count)` | Up to 40 pages as numbered thumbnails in one image, to spot maps and art anywhere in a book |
| `record_visual_note(document, page_number, kind, title, description, ...)` | Save what Claude saw in a picture (map, character, handout, ...) as a searchable note |
| `search_visual_notes(query, document, kind, max_results)` | Search saved notes, across every document by default — exact name matches first, then by meaning |
| `list_visual_notes(document, page_number)` | List saved notes, e.g. to see which pages are already catalogued |
| `delete_visual_note(note_id)` | Delete a note |

## Games and page numbers

Most games come as several PDFs: a core book, supplements, adventures. Register a game once, and searches can be limited to its books:

> Register The One Ring 2e: the core rules (core) and Moria (adventure).

Claude calls `register_game`, and from then on `search_pdf(game="the-one-ring-2e", ...)` searches both books and nothing else. Games are saved to `games.json` (set `PDF_MCP_GAMES_FILE` to change it), which is gitignored like your PDFs and notes.

**Printed page numbers.** A PDF's page 115 is often the book's page 111: covers and front matter come first. Citations need the printed number, so every search result, page, and outline entry gives it alongside the PDF page (`printed_page`, or `printed_start`/`printed_end`). They come from corrections you've recorded, else the numbers built into the PDF, else they're `null`: the server never guesses. Built-in numbers are often missing (Moria has none) or wrong (The One Ring's core book labels page 212 as "10212"), so before citing a book, ask Claude to check it:

> Check the page numbers of The One Ring 2e Core Rules.

`check_page_numbers` reads the numbers printed in each page's header or footer, proposes ranges, and lists pages where the current numbers disagree. Claude can then record the ranges with `set_page_numbers`, e.g. "PDF pages 5–230 are printed 1–226, pages 1–4 and 231–236 have no number". Corrections are kept in `games.json` too.

## Maps, artwork, and handouts

Text search can't see pictures, so the server also lets Claude look at pages directly. It renders a page (or part of one) as a JPEG and returns it to Claude, which reads it with its own vision — no extra model or API key needed.

- Pages with fewer than 80 words of extractable text are treated as *mostly visual*: `find_visual_pages` lists them, and `get_pdf_page` adds a note telling Claude to view the page instead of trusting the text.
- Maps and illustrations on pages that also have text (most rulebook and adventure art) aren't caught by that word count, and the PDF's own structure can't reliably tell an illustration from a decorative border. So Claude finds those by looking: `get_page_thumbnails` shows 40 numbered pages in one image, so scanning a 250-page book takes about 7 images, and Claude then opens the pages that show a map or picture.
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

Leave `pages` empty to work through the whole book (Claude finds the pages with `find_visual_pages` and by scanning thumbnails), or give a range such as `1-14`. Claude works in batches of about 10 pages, skips pages that already have notes, and checks in after each batch.

Notes are saved to `notes/visual_notes.json` (set `PDF_MCP_NOTES_FILE` to change it). It's plain JSON you can read, edit, or back up, and it's gitignored like `pdfs/`. Unlike `.index/`, it isn't a cache: deleting it deletes the notes. (The notes' search index lives in `.index/` and is rebuilt from the file automatically.) Recording a note for the same page region again replaces the old one.

## Naming your PDFs

A PDF's filename (without `.pdf`) is its document name: it's what `list_pdfs` returns and what Claude passes to every other tool. Claude sees only these names — no titles or descriptions — so keep them short and recognizable, and use the same name when you ask about a book. For example:

| File in `pdfs/` | Document name | Book |
|---|---|---|
| `FAGE.pdf` | `FAGE` | Fantasy AGE 2nd Edition Core Rulebook |
| `BREAK.pdf` | `BREAK` | BREAK!! RPG Core Rules |

Then just name the book in your question in Claude Desktop, e.g. "In FAGE, how does initiative work?" or "Look up the exact name *Opportunistic Butcher* in BREAK." If you don't name one, Claude picks from the names or searches each book in turn.

Renaming or removing a PDF is safe: it's re-indexed under its new name on the next search, and the old name's index entries are deleted when the server next starts. Visual notes are kept, though, under the old name: to carry them over, replace the old name with the new one in `notes/visual_notes.json`.

## Setup

Everything runs on your own computer: the server reads PDFs from a local folder, and the app you chat in starts it directly. It never opens a network port. The only download after installation is the search model, once.

### Requirements

- **macOS.** That's where it's tested; Windows may work (see step 6) but hasn't been tried.
- **[uv](https://docs.astral.sh/uv/)**, the Python package manager used to install and run the server. It also installs a suitable Python (3.12+) for you. Install it with `brew install uv`, or:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **git**, to download the code (`xcode-select --install` provides it on macOS).
- **[Claude Desktop](https://claude.ai/download)**, or another app that can run local MCP servers (see [Other apps](#other-apps)).
- About **1.5 GB of disk** for dependencies and the search model, plus room for the search index, which grows with the amount of text (about 125 MB for twenty rulebooks).

### 1. Download the code

```bash
git clone https://github.com/alexlcortes/pdf-mcp-server.git
cd pdf-mcp-server
```

### 2. Install dependencies

```bash
uv sync
```

This creates a `.venv/` folder in the project with everything the server needs (about 1.2 GB, mostly PyTorch for the search model).

### 3. Download the search model (once)

```bash
uv run python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

This fetches the small embedding model used for search (under 200 MB) into `~/.cache/huggingface/`. Doing it now, rather than letting the server fetch it the first time Claude Desktop starts it, avoids a slow first launch that can time out.

### 4. Add your PDFs

Copy your PDFs into the `pdfs/` folder. It's gitignored: your books stay out of the repository. Give each file a short, recognizable name, because the filename is what you and Claude call the book. See [Naming your PDFs](#naming-your-pdfs).

### 5. Optional: try the tools in a browser

The MCP Inspector lets you call the tools by hand before involving Claude. It needs [Node.js](https://nodejs.org/) (`brew install node`).

```bash
uv run mcp dev src/pdf_mcp_server/server.py
```

Open the URL it prints, click **Connect**, go to the **Tools** tab, and run `list_pdfs` to check your PDFs are found. Stop it with Ctrl+C when you're done.

### 6. Connect it to Claude Desktop

Find the two paths the config needs:

```bash
which uv   # the uv path, e.g. /Users/you/.local/bin/uv or /opt/homebrew/bin/uv
pwd        # the project path (run this inside pdf-mcp-server)
```

Open Claude Desktop's config file, creating it if it doesn't exist. In Claude Desktop, **Settings → Developer → Edit Config** opens it, or find it at:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

Add this, with your two paths. Use full paths: Claude Desktop starts the server without your terminal's settings, so a bare `uv` or a `~/` path won't be found.

```json
{
  "mcpServers": {
    "pdf-reader": {
      "command": "/absolute/path/to/uv",
      "args": ["--directory", "/absolute/path/to/pdf-mcp-server", "run", "pdf-mcp-server"],
      "env": {
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

If the file already has an `mcpServers` section, add the `"pdf-reader": { ... }` entry inside it alongside the others.

`HF_HUB_OFFLINE` stops the server checking Hugging Face for model updates every time it starts, so after step 3 it never goes online. Leave it out if you skipped step 3. To keep your PDFs, index, or notes somewhere other than the project folder, add the settings from [Configuration](#configuration) to `env`.

### 7. Restart Claude Desktop and check

Fully quit Claude Desktop (**Claude → Quit**, not just closing the window) and reopen it. It reads the config only at launch.

- `pdf-reader` should appear in the tools menu in the message box, with its tools listed.
- Ask "What PDFs do you have?" and Claude should call `list_pdfs`.
- The first launch indexes every PDF in the background: a few minutes for a shelf of rulebooks (about 7 for twenty). You can ask questions meanwhile; books not indexed yet are reported as still indexing, and naming a book searches it right away.

If `pdf-reader` doesn't appear, or shows an error, open **Settings → Developer**. The server's log is in `~/Library/Logs/Claude/mcp-server-pdf-reader.log` on macOS. The usual causes are a wrong path in the config or skipping `uv sync`.

### Other apps

Any app that runs local MCP servers over stdio can use the same command. For Claude Code, run this inside the project folder:

```bash
claude mcp add pdf-reader -e HF_HUB_OFFLINE=1 -- uv --directory "$(pwd)" run pdf-mcp-server
```

Apps that use a JSON config (Cursor, Windsurf, LM Studio, and others) take the same `command`, `args`, and `env` as the Claude Desktop entry above. Apps share the PDFs, index, and visual notes, so maps catalogued in one are searchable from another. The map and art tools need a model that can see images, and not every app supports the cataloguing prompts; typed requests work everywhere.

### Configuration

Set these in the config's `env` section. Relative paths are resolved from the project folder.

| Setting | Default | What it does |
|---|---|---|
| `PDF_DIR` | `./pdfs` | Folder the PDFs are read from |
| `PDF_MCP_INDEX_DIR` | `./.index` | Search index and extracted text. A cache: safe to delete, it's rebuilt |
| `PDF_MCP_NOTES_FILE` | `./notes/visual_notes.json` | Visual notes. Not a cache: back it up |
| `PDF_MCP_GAMES_FILE` | `./games.json` | Games and page number corrections. Not a cache: back it up |
| `PDF_MCP_BACKGROUND_INDEX` | `1` | `0` indexes a book only when it's first searched |
| `HF_HUB_OFFLINE` | unset | `1` keeps the server from contacting Hugging Face at startup |

### Updating

```bash
cd pdf-mcp-server
git pull
uv sync
```

Then restart Claude Desktop. If an update changes how text is extracted, the server re-indexes your books in the background on the next start; your visual notes are kept.

Updating from a version that used Chroma: the first start deletes the old index (`.index/chroma.sqlite3` and its folders) and re-embeds your books in the background, about 3 minutes for twenty rulebooks. The extracted text and your visual notes are kept.

### Running the tests

```bash
uv run python -m unittest discover -s tests
```

The tests build small PDFs of their own, so they don't need your books or the search model. GitHub runs them on every push to `main` and every pull request, on Linux with Python 3.12 and 3.14.

## Known limitations (v1)

- Chunking is fixed-size (character-based), not section-aware — a chunk can span unrelated content (e.g. a short lore blurb next to an unrelated stat table).
- Two-column pages are read column by column, but more complex layouts — three or more columns, a full-width section above two columns, rotated/sidebar elements (e.g. character sheet forms) — can still come out in a garbled reading order. This is a limitation of coordinate-based PDF text extraction, not specific to this tool.
- Semantic search uses a small local model that matches meaning loosely. Across many books, a big book can outrank the right small one, and version numbers or codes ("5.2.1") count for little: describe what you're after ("revised rules for monster actions"), name the book, or use `find_exact_text` for exact terms.
- `list_page_images` reports picture *regions*, not what they show: decorative page borders and frames are listed alongside real illustrations. Claude has to look to tell them apart.
- The "mostly visual" check is a word count, so a page with a large illustration *and* plenty of text isn't flagged by `find_visual_pages`; Claude finds those by scanning `get_page_thumbnails`, which costs about one image per 40 pages.

## License

The code is under the [MIT License](LICENSE). It covers this server only: the PDFs you use with it, and any notes made from them, remain under their publishers' terms.
