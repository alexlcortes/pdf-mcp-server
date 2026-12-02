import json
import tempfile
import time
import unittest
from pathlib import Path

from pdf_mcp_server.games import GameDocument, GameLibrary
from pdf_mcp_server.page_numbers import PageRange

TOR_DOCS = [
    GameDocument("The One Ring 2e Core Rules", "core"),
    GameDocument("The One Ring 2e Moria Through the Doors of Durin", "adventure"),
]


class GameLibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.path = Path(temp_dir.name) / "games.json"
        self.library = GameLibrary(self.path)

    def test_starts_empty_without_a_file(self) -> None:
        self.assertEqual(self.library.games(), [])
        self.assertEqual(self.library.page_numbers("anything"), [])
        with self.assertRaisesRegex(ValueError, "register_game"):
            self.library.game("the-one-ring-2e")

    def test_registers_and_persists_a_game(self) -> None:
        game, replaced = self.library.register_game(
            "the-one-ring-2e", "The One Ring 2e", TOR_DOCS
        )

        self.assertFalse(replaced)
        reloaded = GameLibrary(self.path).game("the-one-ring-2e")
        self.assertEqual(reloaded, game)
        self.assertEqual(
            reloaded.document_ids(),
            [
                "The One Ring 2e Core Rules",
                "The One Ring 2e Moria Through the Doors of Durin",
            ],
        )

    def test_registering_again_replaces(self) -> None:
        self.library.register_game("tor", "TOR", TOR_DOCS)

        game, replaced = self.library.register_game("tor", "TOR", TOR_DOCS[:1])

        self.assertTrue(replaced)
        self.assertEqual(len(self.library.game("tor").documents), 1)
        self.assertEqual(game.title, "TOR")

    def test_rejects_bad_input(self) -> None:
        cases = [
            ("The One Ring", "t", TOR_DOCS),
            ("tor--2e", "t", TOR_DOCS),
            ("tor", " ", TOR_DOCS),
            ("tor", "t", []),
            ("tor", "t", [GameDocument("x", "rulebook")]),
            ("tor", "t", [GameDocument("x", "core"), GameDocument("x", "errata")]),
        ]
        for game_id, title, docs in cases:
            with self.subTest(game_id=game_id, title=title), self.assertRaises(ValueError):
                self.library.register_game(game_id, title, docs)
        self.assertFalse(self.path.exists())

    def test_page_numbers_persist_and_clear(self) -> None:
        ranges = [PageRange(1, 4, None), PageRange(5, 236, 1)]
        self.library.set_page_numbers("Moria", ranges)

        self.assertEqual(GameLibrary(self.path).page_numbers("Moria"), ranges)
        self.assertEqual(GameLibrary(self.path).all_page_numbers(), {"Moria": ranges})

        self.library.set_page_numbers("Moria", [])
        self.assertEqual(GameLibrary(self.path).page_numbers("Moria"), [])

    def test_picks_up_hand_edits_and_other_processes(self) -> None:
        self.library.register_game("tor", "TOR", TOR_DOCS)
        other = GameLibrary(self.path)
        other.games()  # loads the file

        data = json.loads(self.path.read_text())
        data["games"]["tor"]["title"] = "The One Ring"
        time.sleep(0.01)  # a distinct modification time
        self.path.write_text(json.dumps(data))

        self.assertEqual(other.game("tor").title, "The One Ring")

    def test_saving_keeps_other_entries(self) -> None:
        self.library.register_game("tor", "TOR", TOR_DOCS)
        GameLibrary(self.path).set_page_numbers("Moria", [PageRange(5, 9, 1)])

        self.library.register_game("break", "BREAK", [GameDocument("BREAK", "core")])

        reloaded = GameLibrary(self.path)
        self.assertEqual([g.id for g in reloaded.games()], ["break", "tor"])
        self.assertEqual(reloaded.page_numbers("Moria"), [PageRange(5, 9, 1)])


if __name__ == "__main__":
    unittest.main()
