"""A small vector store in one SQLite file, safe to share between processes.

Replaces Chroma, whose on-disk index is corrupted when two server processes
use it at once (Claude Desktop alone can start two). Here SQLite does the
locking: every write is one transaction, and each process keeps an
in-memory copy of a collection that it reloads whenever another process has
written to it. Search is exact (every vector is scored), which takes about
10 ms for tens of thousands of chunks.

Collections mimic the subset of Chroma's interface the server uses (add,
upsert, get, delete, query), including its "where" metadata filters.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

# Texts in, one L2-normalized float32 row per text out.
EmbedFn = Callable[[list[str]], np.ndarray]

# How long a write waits for another process's write to finish.
_BUSY_TIMEOUT_SECONDS = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    collection TEXT NOT NULL,
    id TEXT NOT NULL,
    document TEXT NOT NULL,
    metadata TEXT NOT NULL,
    embedding BLOB NOT NULL,
    PRIMARY KEY (collection, id)
);
CREATE TABLE IF NOT EXISTS generations (
    collection TEXT PRIMARY KEY,
    generation INTEGER NOT NULL
);
"""


class SentenceTransformerEmbedder:
    """Embeds text with a sentence-transformers model, loaded on first use
    so the server starts without waiting for it."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def __call__(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            vectors = self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(vectors, dtype=np.float32)


def matches(metadata: dict, where: dict | None) -> bool:
    """Whether metadata satisfies a Chroma-style filter: {"key": value},
    {"key": {"$eq"|"$ne"|"$in"|"$nin": ...}}, {"$and": [...]}, {"$or": [...]}.
    """
    if not where:
        return True
    for key, condition in where.items():
        if key == "$and":
            if not all(matches(metadata, c) for c in condition):
                return False
        elif key == "$or":
            if not any(matches(metadata, c) for c in condition):
                return False
        elif isinstance(condition, dict):
            for op, operand in condition.items():
                value = metadata.get(key)
                if op == "$eq":
                    ok = value == operand
                elif op == "$ne":
                    ok = value != operand
                elif op == "$in":
                    ok = value in operand
                elif op == "$nin":
                    ok = value not in operand
                else:
                    raise ValueError(f"Unsupported filter operator {op!r}.")
                if not ok:
                    return False
        elif metadata.get(key) != condition:
            return False
    return True


class VectorStore:
    """One SQLite file holding any number of named collections."""

    def __init__(self, path: Path, embed: EmbedFn):
        self.path = path
        self.embed = embed
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            # WAL lets readers in other processes carry on during a write.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
        self._collections: dict[str, Collection] = {}
        self._lock = threading.Lock()

    @contextmanager
    def _connect(self):
        # A connection per operation: cheap for SQLite, and safe to use from
        # the background indexing thread and tool calls at once.
        conn = sqlite3.connect(
            self.path, timeout=_BUSY_TIMEOUT_SECONDS, isolation_level=None
        )
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def write(self, collection: str):
        """A write transaction that bumps the collection's generation, so
        every process's cached copy is reloaded on its next read."""
        with self._connect() as conn:
            # IMMEDIATE takes the write lock up front, so two writers queue
            # instead of failing partway through.
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute(
                    "INSERT INTO generations (collection, generation) VALUES (?, 1) "
                    "ON CONFLICT(collection) DO UPDATE SET generation = generation + 1",
                    (collection,),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def generation(self, collection: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT generation FROM generations WHERE collection = ?",
                (collection,),
            ).fetchone()
        return row[0] if row else 0

    def collection(self, name: str) -> Collection:
        with self._lock:
            if name not in self._collections:
                self._collections[name] = Collection(self, name)
            return self._collections[name]


class Collection:
    def __init__(self, store: VectorStore, name: str):
        self._store = store
        self.name = name
        self._lock = threading.Lock()
        self._generation = -1
        self._ids: list[str] = []
        self._documents: list[str] = []
        self._metadatas: list[dict] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    # -- reading -----------------------------------------------------------

    def _snapshot(self) -> tuple[list[str], list[str], list[dict], np.ndarray]:
        """The collection's current contents, reloaded from disk if any
        process has written to it since this process last read it."""
        with self._lock:
            generation = self._store.generation(self.name)
            if generation != self._generation:
                self._reload(generation)
            return self._ids, self._documents, self._metadatas, self._matrix

    def _reload(self, generation: int) -> None:
        with self._store._connect() as conn:
            # One read transaction, so the rows and generation agree.
            conn.execute("BEGIN")
            rows = conn.execute(
                "SELECT id, document, metadata, embedding FROM items "
                "WHERE collection = ? ORDER BY rowid",
                (self.name,),
            ).fetchall()
            row = conn.execute(
                "SELECT generation FROM generations WHERE collection = ?",
                (self.name,),
            ).fetchone()
            conn.execute("COMMIT")
        self._generation = row[0] if row else generation
        self._ids = [r[0] for r in rows]
        self._documents = [r[1] for r in rows]
        self._metadatas = [json.loads(r[2]) for r in rows]
        if rows:
            self._matrix = np.vstack(
                [np.frombuffer(r[3], dtype=np.float32) for r in rows]
            )
        else:
            self._matrix = np.zeros((0, 0), dtype=np.float32)

    def count(self) -> int:
        return len(self._snapshot()[0])

    def get(
        self,
        ids: Sequence[str] | None = None,
        where: dict | None = None,
        limit: int | None = None,
        include: Sequence[str] = ("metadatas", "documents"),
    ) -> dict:
        all_ids, documents, metadatas, _ = self._snapshot()
        wanted = set(ids) if ids is not None else None
        picked = [
            i
            for i, id_ in enumerate(all_ids)
            if (wanted is None or id_ in wanted) and matches(metadatas[i], where)
        ]
        if limit is not None:
            picked = picked[:limit]
        result: dict[str, Any] = {"ids": [all_ids[i] for i in picked]}
        if "metadatas" in include:
            result["metadatas"] = [metadatas[i] for i in picked]
        if "documents" in include:
            result["documents"] = [documents[i] for i in picked]
        return result

    def query(
        self, query_texts: list[str], n_results: int = 10, where: dict | None = None
    ) -> dict:
        """The n_results items most similar to each query text. distances
        are 1 - cosine similarity, so 1 - distance is the similarity."""
        ids, documents, metadatas, matrix = self._snapshot()
        candidates = np.array(
            [i for i, meta in enumerate(metadatas) if matches(meta, where)],
            dtype=np.int64,
        )
        result: dict[str, list] = {
            "ids": [],
            "documents": [],
            "metadatas": [],
            "distances": [],
        }
        vectors = self._store.embed(list(query_texts))
        for vector in vectors:
            if len(candidates) == 0 or n_results <= 0:
                top = np.array([], dtype=np.int64)
                scores = np.array([], dtype=np.float32)
            else:
                scores = matrix[candidates] @ vector
                k = min(n_results, len(candidates))
                top = np.argpartition(-scores, k - 1)[:k]
                top = top[np.argsort(-scores[top], kind="stable")]
            rows = candidates[top] if len(top) else top
            result["ids"].append([ids[i] for i in rows])
            result["documents"].append([documents[i] for i in rows])
            result["metadatas"].append([metadatas[i] for i in rows])
            result["distances"].append([float(1 - scores[j]) for j in top])
        return result

    # -- writing -----------------------------------------------------------

    def _rows(
        self, ids: Sequence[str], documents: Sequence[str], metadatas: Sequence[dict]
    ) -> list[tuple]:
        if not (len(ids) == len(documents) == len(metadatas)):
            raise ValueError("ids, documents and metadatas must be the same length.")
        if len(set(ids)) != len(ids):
            raise ValueError("ids must be unique.")
        # Embed before taking the write lock: it's the slow part.
        vectors = self._store.embed(list(documents)) if documents else []
        return [
            (
                self.name,
                id_,
                doc,
                json.dumps(meta, ensure_ascii=False),
                np.asarray(vec, dtype=np.float32).tobytes(),
            )
            for id_, doc, meta, vec in zip(ids, documents, metadatas, vectors)
        ]

    def upsert(
        self, ids: Sequence[str], documents: Sequence[str], metadatas: Sequence[dict]
    ) -> None:
        """Add items, replacing any with the same ids."""
        rows = self._rows(ids, documents, metadatas)
        if not rows:
            return
        with self._store.write(self.name) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO items "
                "(collection, id, document, metadata, embedding) VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    add = upsert

    def replace(
        self,
        where: dict,
        ids: Sequence[str],
        documents: Sequence[str],
        metadatas: Sequence[dict],
    ) -> None:
        """Delete the items matching where and add these, in one
        transaction, so no process ever sees a half-replaced set."""
        rows = self._rows(ids, documents, metadatas)
        with self._store.write(self.name) as conn:
            self._delete_matching(conn, where)
            conn.executemany(
                "INSERT OR REPLACE INTO items "
                "(collection, id, document, metadata, embedding) VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    def delete(
        self, ids: Sequence[str] | None = None, where: dict | None = None
    ) -> None:
        if ids is None and where is None:
            raise ValueError("delete needs ids or where.")
        with self._store.write(self.name) as conn:
            if ids is not None and where is None:
                conn.executemany(
                    "DELETE FROM items WHERE collection = ? AND id = ?",
                    [(self.name, id_) for id_ in ids],
                )
            else:
                self._delete_matching(conn, where, set(ids) if ids is not None else None)

    def _delete_matching(
        self, conn: sqlite3.Connection, where: dict | None, ids: set[str] | None = None
    ) -> None:
        # Match against what's on disk inside the transaction, not this
        # process's cached copy, which another process may have outdated.
        stale = [
            (self.name, id_)
            for id_, metadata in conn.execute(
                "SELECT id, metadata FROM items WHERE collection = ?", (self.name,)
            )
            if (ids is None or id_ in ids) and matches(json.loads(metadata), where)
        ]
        conn.executemany("DELETE FROM items WHERE collection = ? AND id = ?", stale)
