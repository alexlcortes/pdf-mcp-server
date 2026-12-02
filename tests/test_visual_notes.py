import json
import tempfile
import unittest
from pathlib import Path

from pdf_mcp_server.visual_notes import VisualNotes, note_id


class FakeCollection:
    """In-memory stand-in for a vector store collection. query() ranks documents
    by how many query words they contain."""

    def __init__(self) -> None:
        self.items: dict[str, tuple[str, dict]] = {}
        self.upserted: list[str] = []

    def upsert(self, ids, documents, metadatas) -> None:
        for id_, doc, meta in zip(ids, documents, metadatas):
            self.items[id_] = (doc, meta)
            self.upserted.append(id_)

    def get(self, include) -> dict:
        ids = list(self.items)
        return {"ids": ids, "metadatas": [self.items[i][1] for i in ids]}

    def delete(self, ids) -> None:
        for id_ in ids:
            self.items.pop(id_, None)

    def query(self, query_texts, n_results, where=None) -> dict:
        conditions = (where or {}).get("$and", [where] if where else [])

        def matches(meta: dict) -> bool:
            return all(meta.get(k) == v for c in conditions for k, v in c.items())

        words = set(query_texts[0].lower().split())
        scored = sorted(
            (
                (-len(words & set(doc.lower().split())), id_)
                for id_, (doc, meta) in self.items.items()
                if matches(meta)
            )
        )[:n_results]
        return {
            "ids": [[id_ for _, id_ in scored]],
            "distances": [[0.5 for _ in scored]],
        }


class VisualNotesTestCase(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.notes_file = Path(temp_dir.name) / "notes" / "visual_notes.json"
        self.collection = FakeCollection()
        self.notes = VisualNotes(self.notes_file, self.collection)

    def record_map(self, **overrides):
        fields = dict(
            document="Maps",
            page=1,
            kind="map",
            title="Yukon Hotel floor plan",
            description="Small hotel room with a bathroom and a window.",
            entities=["Yukon Hotel", "Hunterwasser St"],
            transcription="YUKON HOTEL 1187 Hunterwasser St",
            region=[0.1045, 0.1537, 0.8955, 0.6401],
        )
        fields.update(overrides)
        return self.notes.record(**fields)


class RecordTests(VisualNotesTestCase):
    def test_saves_notes_to_the_json_file(self) -> None:
        note, replaced = self.record_map()

        self.assertFalse(replaced)
        saved = json.loads(self.notes_file.read_text())
        self.assertEqual([n["id"] for n in saved["notes"]], [note.id])
        self.assertEqual(
            saved["notes"][0]["entities"], ["Yukon Hotel", "Hunterwasser St"]
        )
        reloaded = VisualNotes(self.notes_file, FakeCollection())
        self.assertEqual(reloaded.list(), [note])

    def test_recording_the_same_region_again_replaces_the_note(self) -> None:
        first, _ = self.record_map()

        second, replaced = self.record_map(description="Corrected description.")

        self.assertTrue(replaced)
        self.assertEqual(second.id, first.id)
        self.assertEqual(second.created, first.created)
        self.assertEqual(
            [n.description for n in self.notes.list()], ["Corrected description."]
        )

    def test_different_regions_of_a_page_get_separate_notes(self) -> None:
        self.record_map()
        self.record_map(region=None, title="Whole page")

        self.assertEqual(len(self.notes.list("Maps", 1)), 2)

    def test_rejects_unknown_kind_and_empty_text(self) -> None:
        with self.assertRaises(ValueError):
            self.record_map(kind="painting")
        with self.assertRaises(ValueError):
            self.record_map(title="  ")
        self.assertFalse(self.notes_file.exists())

    def test_note_ids_are_stable(self) -> None:
        self.assertEqual(note_id("Maps", 1, None), note_id("Maps", 1, None))
        self.assertNotEqual(note_id("Maps", 1, None), note_id("Maps", 2, None))
        self.assertNotEqual(
            note_id("Maps", 1, None), note_id("Maps", 1, [0, 0, 0.5, 0.5])
        )


class DeleteTests(VisualNotesTestCase):
    def test_deletes_from_file_and_search_index(self) -> None:
        note, _ = self.record_map()
        self.notes.search("hotel")  # syncs the search index

        self.notes.delete(note.id)

        self.assertEqual(self.notes.list(), [])
        self.assertEqual(json.loads(self.notes_file.read_text())["notes"], [])
        self.assertNotIn(note.id, self.collection.items)

    def test_unknown_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.notes.delete("missing")


class SearchTests(VisualNotesTestCase):
    def test_exact_name_matches_come_first(self) -> None:
        self.record_map()
        mugshot, _ = self.record_map(
            document="Mugshots",
            page=2,
            kind="character",
            title="Ellis Vale mugshot",
            description="Gaunt man, shaved head, scar over the left eye.",
            entities=["Ellis Vale"],
            transcription="",
            region=None,
        )

        results = self.notes.search("ellis vale")

        self.assertEqual(results[0]["id"], mugshot.id)
        self.assertEqual(results[0]["match"], "exact")

    def test_tags_match_exactly(self) -> None:
        tagged, _ = self.record_map(tags=["floor plan", "battle map"])
        self.record_map(page=2, title="Sector map", tags=["regional map"])

        results = self.notes.search("battle map")

        self.assertEqual(results[0]["id"], tagged.id)
        self.assertEqual(results[0]["match"], "exact")
        self.assertEqual([r.get("match") for r in results].count("exact"), 1)

    def test_falls_back_to_semantic_search(self) -> None:
        note, _ = self.record_map()

        results = self.notes.search("where is the bathroom")

        self.assertEqual([r["id"] for r in results], [note.id])
        self.assertIn("relevance_score", results[0])

    def test_filters_by_document_and_kind(self) -> None:
        self.record_map()
        self.record_map(document="Other", kind="scene", title="Hotel lobby scene")

        by_doc = self.notes.search("hotel", document="Other")
        by_kind = self.notes.search("hotel", kind="map")

        self.assertEqual([r["document"] for r in by_doc], ["Other"])
        self.assertEqual([r["kind"] for r in by_kind], ["map"])

    def test_no_notes_returns_nothing(self) -> None:
        self.assertEqual(self.notes.search("anything"), [])


class SyncTests(VisualNotesTestCase):
    def test_search_index_is_rebuilt_from_the_file(self) -> None:
        note, _ = self.record_map()
        # A fresh store over the same file, with an empty search index (as
        # after deleting .index/) that also holds a note no longer on file.
        collection = FakeCollection()
        collection.upsert(["stale"], ["old"], [{"fingerprint": "x"}])
        notes = VisualNotes(self.notes_file, collection)

        notes.search("hotel")

        self.assertEqual(set(collection.items), {note.id})

    def test_unchanged_notes_are_not_re_embedded(self) -> None:
        self.record_map()
        self.notes.search("hotel")
        collection = self.collection
        fresh = VisualNotes(self.notes_file, collection)
        collection.upserted.clear()

        fresh.search("hotel")

        self.assertEqual(collection.upserted, [])


class FileChangeTests(VisualNotesTestCase):
    def test_hand_edits_are_picked_up_and_not_overwritten(self) -> None:
        kept, _ = self.record_map()
        removed, _ = self.record_map(page=2, title="Card back")
        self.notes.search("hotel")  # syncs the search index
        # Edit the file by hand, as another process or the user might.
        data = json.loads(self.notes_file.read_text())
        data["notes"] = [n for n in data["notes"] if n["id"] != removed.id]
        self.notes_file.write_text(json.dumps(data))

        self.record_map(page=3, title="New map")

        ids = [n["id"] for n in json.loads(self.notes_file.read_text())["notes"]]
        self.assertIn(kept.id, ids)
        self.assertNotIn(removed.id, ids)
        self.notes.search("hotel")
        self.assertNotIn(removed.id, self.collection.items)

    def test_deleting_the_file_clears_the_notes(self) -> None:
        self.record_map()

        self.notes_file.unlink()

        self.assertEqual(self.notes.list(), [])


if __name__ == "__main__":
    unittest.main()
