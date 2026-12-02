"""Structured notes Claude records about pictures in PDFs (maps, character
art, handouts), so what it saw can be searched later without viewing the
image again.

Notes are the user's work rather than a cache, so a JSON file is the source
of truth: human-readable, easy to back up, and kept apart from the
disposable search index. A vector store collection mirrors it for semantic search
and is resynced from the file whenever they differ.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, get_args

NoteKind = Literal[
    "map", "character", "creature", "scene", "item", "handout", "diagram", "other"
]
NOTE_KINDS: tuple[str, ...] = get_args(NoteKind)

_FILE_VERSION = 1

# Same typographic normalization as exact-phrase search over PDF text, so a
# typed straight apostrophe matches a recorded curly one.
_NORMALIZE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
    }
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_NORMALIZE).lower()).strip()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class VisualNote:
    id: str
    document: str
    page: int
    # [x0, y0, x1, y1] as page fractions, or None for the whole page.
    region: list[float] | None
    kind: str
    title: str
    description: str
    entities: list[str] = field(default_factory=list)
    transcription: str = ""
    tags: list[str] = field(default_factory=list)
    created: str = ""
    updated: str = ""

    def search_text(self) -> str:
        """The text embedded for semantic search."""
        parts = [f"{self.kind}: {self.title}", self.description]
        if self.entities:
            parts.append("Named: " + ", ".join(self.entities))
        if self.tags:
            parts.append("Tags: " + ", ".join(self.tags))
        if self.transcription:
            parts.append("Text: " + self.transcription)
        return "\n".join(parts)

    def fingerprint(self) -> str:
        return hashlib.sha1(self.search_text().encode()).hexdigest()[:16]

    def literal_text(self) -> str:
        return _normalize(
            " ".join(
                [
                    self.title,
                    self.description,
                    self.transcription,
                    *self.entities,
                    *self.tags,
                ]
            )
        )


def note_id(document: str, page: int, region: list[float] | None) -> str:
    """Stable id for the note about one region of one page, so recording a
    note for the same spot again updates it instead of adding a duplicate."""
    spot = "page" if region is None else ",".join(f"{v:.3f}" for v in region)
    return hashlib.sha1(f"{document}|{page}|{spot}".encode()).hexdigest()[:12]


class VisualNotes:
    """Visual notes persisted to a JSON file and mirrored into a vector
    store collection for semantic search."""

    def __init__(self, notes_file: Path, collection: Any):
        self.notes_file = notes_file
        self._collection = collection
        self._notes: dict[str, VisualNote] = {}
        self._file_stamp: tuple[int, int] | None = None
        self._synced = False
        self._refresh()

    # -- persistence -------------------------------------------------------

    def _stamp(self) -> tuple[int, int] | None:
        try:
            stat = self.notes_file.stat()
        except FileNotFoundError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _refresh(self) -> None:
        """Reload the notes if the file changed since this process last read
        or wrote it (e.g. it was edited by hand), so a stale in-memory copy
        never overwrites those changes."""
        stamp = self._stamp()
        if stamp != self._file_stamp:
            self._notes = self._load()
            self._file_stamp = stamp
            self._synced = False

    def _load(self) -> dict[str, VisualNote]:
        if not self.notes_file.exists():
            return {}
        data = json.loads(self.notes_file.read_text(encoding="utf-8"))
        notes = [VisualNote(**raw) for raw in data.get("notes", [])]
        return {note.id: note for note in notes}

    def _save(self) -> None:
        self.notes_file.parent.mkdir(parents=True, exist_ok=True)
        notes = sorted(self._notes.values(), key=lambda n: (n.document, n.page, n.id))
        payload = {"version": _FILE_VERSION, "notes": [asdict(n) for n in notes]}
        # Write to a temp file and swap it in, so a crash mid-write can't
        # leave a truncated notes file.
        fd, temp_path = tempfile.mkstemp(
            dir=self.notes_file.parent, prefix=".visual_notes.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp_path, self.notes_file)
        except BaseException:
            Path(temp_path).unlink(missing_ok=True)
            raise
        self._file_stamp = self._stamp()

    # -- search index sync -------------------------------------------------

    def _metadata(self, note: VisualNote) -> dict:
        return {
            "document": note.document,
            "page": note.page,
            "kind": note.kind,
            "fingerprint": note.fingerprint(),
        }

    def _upsert(self, notes: list[VisualNote]) -> None:
        if notes:
            self._collection.upsert(
                ids=[n.id for n in notes],
                documents=[n.search_text() for n in notes],
                metadatas=[self._metadata(n) for n in notes],
            )

    def _sync(self) -> None:
        """Make the search collection match the notes file (e.g. after the
        file was edited by hand, or the index directory was deleted)."""
        if self._synced:
            return
        indexed = self._collection.get(include=["metadatas"])
        indexed_fingerprints = {
            id_: (meta or {}).get("fingerprint")
            for id_, meta in zip(indexed["ids"], indexed["metadatas"])
        }
        stale = [id_ for id_ in indexed_fingerprints if id_ not in self._notes]
        if stale:
            self._collection.delete(ids=stale)
        self._upsert(
            [
                note
                for note in self._notes.values()
                if indexed_fingerprints.get(note.id) != note.fingerprint()
            ]
        )
        self._synced = True

    # -- operations --------------------------------------------------------

    def record(
        self,
        document: str,
        page: int,
        kind: str,
        title: str,
        description: str,
        entities: list[str] | None = None,
        transcription: str = "",
        tags: list[str] | None = None,
        region: list[float] | None = None,
    ) -> tuple[VisualNote, bool]:
        """Create or replace the note for this page region. Returns the note
        and whether it replaced an existing one."""
        self._refresh()
        if kind not in NOTE_KINDS:
            raise ValueError(f"kind must be one of {', '.join(NOTE_KINDS)}.")
        if not title.strip() or not description.strip():
            raise ValueError("title and description must not be empty.")
        id_ = note_id(document, page, region)
        existing = self._notes.get(id_)
        now = _now()
        note = VisualNote(
            id=id_,
            document=document,
            page=page,
            region=region,
            kind=kind,
            title=title.strip(),
            description=description.strip(),
            entities=[e.strip() for e in entities or [] if e.strip()],
            transcription=transcription.strip(),
            tags=[t.strip() for t in tags or [] if t.strip()],
            created=existing.created if existing else now,
            updated=now,
        )
        self._notes[id_] = note
        self._save()
        if self._synced:
            self._upsert([note])
        return note, existing is not None

    def delete(self, id_: str) -> VisualNote:
        self._refresh()
        note = self._notes.pop(id_, None)
        if note is None:
            raise ValueError(f"No visual note with id '{id_}'.")
        self._save()
        if self._synced:
            self._collection.delete(ids=[id_])
        return note

    def list(
        self, document: str | None = None, page: int | None = None
    ) -> list[VisualNote]:
        self._refresh()
        notes = [
            n
            for n in self._notes.values()
            if (document is None or n.document == document)
            and (page is None or n.page == page)
        ]
        return sorted(notes, key=lambda n: (n.document, n.page, n.region or []))

    def search(
        self,
        query: str,
        document: str | None = None,
        kind: str | None = None,
        max_results: int = 8,
    ) -> list[dict]:
        """Notes matching a query: exact matches of the query text (e.g. a
        name) first, then the most semantically similar notes."""
        self._refresh()
        if kind is not None and kind not in NOTE_KINDS:
            raise ValueError(f"kind must be one of {', '.join(NOTE_KINDS)}.")

        def wanted(note: VisualNote) -> bool:
            return (document is None or note.document == document) and (
                kind is None or note.kind == kind
            )

        candidates = [n for n in self._notes.values() if wanted(n)]
        needle = _normalize(query)
        results: list[dict] = []
        seen: set[str] = set()
        for note in self.list():
            if wanted(note) and needle and needle in note.literal_text():
                results.append({**asdict(note), "match": "exact"})
                seen.add(note.id)
        if len(results) >= max_results or not candidates:
            return results[:max_results]

        self._sync()
        filters = [{"document": document}] if document else []
        if kind:
            filters.append({"kind": kind})
        where: dict | None = None
        if len(filters) == 1:
            where = filters[0]
        elif filters:
            where = {"$and": filters}
        response = self._collection.query(
            query_texts=[query],
            n_results=min(max_results + len(seen), len(candidates)),
            where=where,
        )
        for id_, distance in zip(response["ids"][0], response["distances"][0]):
            note = self._notes.get(id_)
            if note is None or id_ in seen:
                continue
            results.append({**asdict(note), "relevance_score": round(1 - distance, 4)})
            if len(results) >= max_results:
                break
        return results
