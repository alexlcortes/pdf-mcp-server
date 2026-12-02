"""The game library: which PDFs belong to which game, and corrections to
PDFs' printed page numbers.

Like visual notes, this is the user's own data, kept in a JSON file
(games.json) they can read, edit, and back up. The file is re-read whenever
it changes on disk, so hand edits and other server processes' changes are
picked up, and saves replace it atomically.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pdf_mcp_server.page_numbers import PageRange

DocumentRole = Literal[
    "core", "supplement", "adventure", "errata", "handout", "map", "other"
]
DOCUMENT_ROLES: tuple[str, ...] = get_args(DocumentRole)

_FILE_VERSION = 1
_GAME_ID_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class GameDocument:
    document: str
    role: str


@dataclass(frozen=True)
class Game:
    id: str
    title: str
    documents: tuple[GameDocument, ...]

    def document_ids(self) -> list[str]:
        return [d.document for d in self.documents]

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "documents": [
                {"document": d.document, "role": d.role} for d in self.documents
            ],
        }


class GameLibrary:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._stamp: tuple[int, int] | None = None
        self._games: dict[str, Game] = {}
        self._page_numbers: dict[str, list[PageRange]] = {}

    # -- persistence -------------------------------------------------------

    def _file_stamp(self) -> tuple[int, int] | None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _refresh(self) -> None:
        stamp = self._file_stamp()
        if stamp == self._stamp:
            return
        games: dict[str, Game] = {}
        page_numbers: dict[str, list[PageRange]] = {}
        if stamp is not None:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for game_id, raw in data.get("games", {}).items():
                games[game_id] = Game(
                    id=game_id,
                    title=raw.get("title", game_id),
                    documents=tuple(
                        GameDocument(d["document"], d.get("role", "other"))
                        for d in raw.get("documents", [])
                    ),
                )
            for document, raw in data.get("documents", {}).items():
                ranges = raw.get("page_numbers", [])
                if ranges:
                    page_numbers[document] = [PageRange.from_dict(r) for r in ranges]
        self._games, self._page_numbers = games, page_numbers
        self._stamp = stamp

    def _save(self) -> None:
        payload = {
            "version": _FILE_VERSION,
            "games": {
                game_id: game.to_dict()
                for game_id, game in sorted(self._games.items())
            },
            "documents": {
                document: {"page_numbers": [r.to_dict() for r in ranges]}
                for document, ranges in sorted(self._page_numbers.items())
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            dir=self.path.parent, prefix=".games.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp_path, self.path)
        except BaseException:
            Path(temp_path).unlink(missing_ok=True)
            raise
        self._stamp = self._file_stamp()

    # -- games -------------------------------------------------------------

    def games(self) -> list[Game]:
        with self._lock:
            self._refresh()
            return sorted(self._games.values(), key=lambda g: g.id)

    def game(self, game_id: str) -> Game:
        with self._lock:
            self._refresh()
            game = self._games.get(game_id)
        if game is None:
            known = ", ".join(sorted(self._games)) or "none yet"
            raise ValueError(
                f"Unknown game '{game_id}' (registered: {known}). "
                "Use register_game to add it."
            )
        return game

    def register_game(
        self, game_id: str, title: str, documents: list[GameDocument]
    ) -> tuple[Game, bool]:
        """Create or replace a game. Returns it and whether it replaced one."""
        if not _GAME_ID_RE.fullmatch(game_id):
            raise ValueError(
                "game id must be lowercase letters and digits separated by "
                "single hyphens, e.g. 'the-one-ring-2e'."
            )
        if not title.strip():
            raise ValueError("title must not be empty.")
        if not documents:
            raise ValueError("A game needs at least one document.")
        seen: set[str] = set()
        for d in documents:
            if d.role not in DOCUMENT_ROLES:
                raise ValueError(f"role must be one of {', '.join(DOCUMENT_ROLES)}.")
            if d.document in seen:
                raise ValueError(f"'{d.document}' is listed twice.")
            seen.add(d.document)
        game = Game(game_id, title.strip(), tuple(documents))
        with self._lock:
            self._refresh()
            replaced = game_id in self._games
            self._games[game_id] = game
            self._save()
        return game, replaced

    # -- printed page numbers ----------------------------------------------

    def page_numbers(self, document: str) -> list[PageRange]:
        with self._lock:
            self._refresh()
            return list(self._page_numbers.get(document, []))

    def all_page_numbers(self) -> dict[str, list[PageRange]]:
        with self._lock:
            self._refresh()
            return {d: list(r) for d, r in self._page_numbers.items()}

    def set_page_numbers(self, document: str, ranges: list[PageRange]) -> None:
        """Replace a document's corrections (validate them first); an empty
        list removes them."""
        with self._lock:
            self._refresh()
            if ranges:
                self._page_numbers[document] = list(ranges)
            else:
                self._page_numbers.pop(document, None)
            self._save()
