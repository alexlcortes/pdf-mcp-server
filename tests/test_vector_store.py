import hashlib
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path

import numpy as np

from pdf_mcp_server.vector_store import VectorStore, matches

_DIM = 4096


def fake_embed(texts: list[str]) -> np.ndarray:
    """Bag-of-words vectors: texts sharing more words score higher."""
    out = np.zeros((len(texts), _DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().split():
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % _DIM
            out[row, bucket] += 1
        norm = np.linalg.norm(out[row])
        if norm:
            out[row] /= norm
    return out


class StoreTestCase(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.path = Path(temp_dir.name) / "vectors.sqlite3"

    def open(self) -> VectorStore:
        """A separate store on the same file, like another server process."""
        return VectorStore(self.path, fake_embed)


class MatchesTests(unittest.TestCase):
    def test_filters(self) -> None:
        meta = {"doc_id": "BREAK", "page": 3}
        self.assertTrue(matches(meta, None))
        self.assertTrue(matches(meta, {"doc_id": "BREAK"}))
        self.assertFalse(matches(meta, {"doc_id": "FAGE"}))
        self.assertTrue(matches(meta, {"doc_id": {"$in": ["FAGE", "BREAK"]}}))
        self.assertFalse(matches(meta, {"doc_id": {"$nin": ["BREAK"]}}))
        self.assertTrue(matches(meta, {"$and": [{"doc_id": "BREAK"}, {"page": 3}]}))
        self.assertFalse(matches(meta, {"$and": [{"doc_id": "BREAK"}, {"page": 4}]}))
        self.assertTrue(matches(meta, {"$or": [{"doc_id": "FAGE"}, {"page": 3}]}))
        with self.assertRaises(ValueError):
            matches(meta, {"page": {"$gt": 1}})


class CollectionTests(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.chunks = self.open().collection("chunks")
        self.chunks.add(
            ids=["a", "b", "c"],
            documents=[
                "journey rules and travel fatigue",
                "combat and initiative",
                "travel by sea",
            ],
            metadatas=[{"doc_id": "TOR"}, {"doc_id": "TOR"}, {"doc_id": "BREAK"}],
        )

    def test_query_ranks_by_similarity(self) -> None:
        result = self.chunks.query(query_texts=["travel fatigue"], n_results=2)

        self.assertEqual(result["ids"][0], ["a", "c"])
        self.assertEqual(result["metadatas"][0][0], {"doc_id": "TOR"})
        distances = result["distances"][0]
        self.assertLess(distances[0], distances[1])
        self.assertGreaterEqual(1 - distances[0], 0)

    def test_query_applies_filter_and_caps_results(self) -> None:
        result = self.chunks.query(
            query_texts=["travel"], n_results=10, where={"doc_id": "BREAK"}
        )
        self.assertEqual(result["ids"], [["c"]])

        empty = self.chunks.query(
            query_texts=["travel"], n_results=5, where={"doc_id": "none"}
        )
        self.assertEqual(empty["ids"], [[]])

    def test_get_with_filter_limit_and_include(self) -> None:
        result = self.chunks.get(where={"doc_id": "TOR"}, limit=1, include=["metadatas"])

        self.assertEqual(result, {"ids": ["a"], "metadatas": [{"doc_id": "TOR"}]})

    def test_upsert_replaces_by_id(self) -> None:
        self.chunks.upsert(["b"], ["stealth"], [{"doc_id": "TOR", "v": 2}])

        self.assertEqual(self.chunks.count(), 3)
        got = self.chunks.get(ids=["b"])
        self.assertEqual(got["documents"], ["stealth"])
        self.assertEqual(got["metadatas"], [{"doc_id": "TOR", "v": 2}])

    def test_delete_by_ids_and_where(self) -> None:
        self.chunks.delete(ids=["a"])
        self.chunks.delete(where={"doc_id": "BREAK"})

        self.assertEqual(self.chunks.get()["ids"], ["b"])

    def test_replace_swaps_a_documents_chunks(self) -> None:
        self.chunks.replace(
            where={"doc_id": "TOR"},
            ids=["d"],
            documents=["new journey text"],
            metadatas=[{"doc_id": "TOR"}],
        )

        self.assertEqual(sorted(self.chunks.get()["ids"]), ["c", "d"])

    def test_collections_are_separate(self) -> None:
        notes = self.open().collection("notes")

        self.assertEqual(notes.count(), 0)
        self.assertEqual(notes.query(query_texts=["travel"], n_results=3)["ids"], [[]])

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            self.chunks.add(["x", "x"], ["one", "two"], [{}, {}])


class SharedFileTests(StoreTestCase):
    """Several server processes share one index file."""

    def test_other_store_sees_writes(self) -> None:
        first = self.open().collection("chunks")
        second = self.open().collection("chunks")
        self.assertEqual(second.count(), 0)  # caches the empty collection

        first.add(["a"], ["travel"], [{"doc_id": "TOR"}])
        self.assertEqual(second.get()["ids"], ["a"])

        second.delete(ids=["a"])
        self.assertEqual(first.count(), 0)

    def test_concurrent_writers_lose_nothing(self) -> None:
        stores = [self.open().collection("chunks") for _ in range(4)]

        def write(worker: int) -> None:
            for batch in range(10):
                stores[worker].replace(
                    where={"doc_id": f"doc{worker}-{batch}"},
                    ids=[f"{worker}-{batch}-{i}" for i in range(5)],
                    documents=[f"text {worker} {batch} {i}" for i in range(5)],
                    metadatas=[{"doc_id": f"doc{worker}-{batch}"}] * 5,
                )

        threads = [threading.Thread(target=write, args=(w,)) for w in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        reader = self.open().collection("chunks")
        self.assertEqual(reader.count(), 4 * 10 * 5)
        result = reader.query(query_texts=["text 2 7 3"], n_results=1)
        self.assertEqual(result["ids"], [["2-7-3"]])

    def test_concurrent_processes(self) -> None:
        script = textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {str(Path(__file__).parent)!r})
            from test_vector_store import fake_embed
            from pdf_mcp_server.vector_store import VectorStore
            from pathlib import Path
            worker = sys.argv[1]
            chunks = VectorStore(Path({str(self.path)!r}), fake_embed).collection("chunks")
            for batch in range(20):
                chunks.replace(
                    where={{"doc_id": f"{{worker}}-{{batch}}"}},
                    ids=[f"{{worker}}-{{batch}}-{{i}}" for i in range(5)],
                    documents=[f"words {{worker}} {{batch}} {{i}}" for i in range(5)],
                    metadatas=[{{"doc_id": f"{{worker}}-{{batch}}"}}] * 5,
                )
                chunks.query(query_texts=["words"], n_results=3)
            """
        )
        self.open()  # create the file and schema first
        procs = [
            subprocess.Popen([sys.executable, "-c", script, str(w)]) for w in range(3)
        ]
        for proc in procs:
            self.assertEqual(proc.wait(timeout=120), 0)

        self.assertEqual(self.open().collection("chunks").count(), 3 * 20 * 5)


if __name__ == "__main__":
    unittest.main()
