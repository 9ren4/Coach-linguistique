import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

import numpy as np

import app


class Pieces(unittest.TestCase):
    def test_split_reply(self):
        self.assertEqual(app.split_reply("Ah, super !\n\nSAY: ah, soo-pehr\nFIX: **je suis allé** - use être"),
                         ("Ah, super !", "ah, soo-pehr", "je suis allé - use être"))
        self.assertEqual(app.split_reply("Ça va ?\n"), ("Ça va ?", "", ""))

    def test_translation_is_split_into_words(self):
        with mock.patch.object(app, "ask_claude", return_value="How are you?\n\nComment = how\nallez-vous = are you"):
            self.assertEqual(app.translate("Comment allez-vous ?"),
                             {"text": "How are you?", "words": [["Comment", "how"], ["allez-vous", "are you"]]})

    def test_quiet_noise_is_not_speech(self):
        noise = np.random.default_rng(0).normal(0, 0.003, (100, app.CHUNK)).astype(np.float32)
        self.assertIsNone(app.next_utterance(iter(noise)))

    def test_blocked_microphone_is_reported(self):
        with self.assertRaises(app.UserError):
            app.next_utterance(iter(np.zeros((200, app.CHUNK), dtype=np.float32)))


class Conversation(unittest.TestCase):
    def setUp(self):
        self.partner = app.Partner()
        self.said = []
        self.partner.say = self.said.append

    def turn(self, think):
        with mock.patch.multiple(app, microphone=lambda: iter(()), next_utterance=lambda *a: np.ones(1),
                                 transcribe=lambda a: "Bonjour", think=think):
            self.partner.step()

    def test_greets_first_then_answers(self):
        self.partner.step()
        self.turn(lambda history, level: ("Salut !", "sah-loo", ""))
        self.assertEqual(self.said, [app.GREETING, "Salut !"])
        self.assertEqual(self.partner.turns[1]["heard"], "Bonjour")

    def test_failed_turn_is_not_remembered(self):
        self.partner.step()
        with self.assertRaises(app.UserError):
            self.turn(mock.Mock(side_effect=app.UserError("nope")))
        self.assertEqual(len(self.partner.turns), 1)

    def test_starting_over_drops_a_late_reply(self):
        self.partner.step()

        def think(history, level):
            self.partner.reset()
            return "Trop tard", "", ""
        self.turn(think)
        self.assertEqual(self.partner.turns, [])

    def test_replay_works_while_paused(self):
        self.partner.step()
        self.partner.set_paused(True)
        self.partner.ask_replay(0)
        self.partner.step()
        self.assertEqual(self.said, [app.GREETING, app.GREETING])


class Server(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        patch = mock.patch.object(app, "partner", app.Partner())
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def ask(self, method, path, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        connection.request(method, path, headers=headers)
        response = connection.getresponse()
        result = response.status, json.loads(response.read())
        connection.close()
        return result

    def test_other_websites_are_refused(self):
        self.assertEqual(self.ask("POST", "/reset", Origin="https://evil.example")[0], 403)
        self.assertEqual(self.ask("GET", "/state", Host="evil.example")[0], 403)

    def test_bad_input_is_refused(self):
        for path in ("/level?value=nope", "/replay?value=0", "/translation?value=0", "/grammar?value=-1", "/pause", "/other"):
            self.assertEqual(self.ask("POST", path)[0], 400)

    def test_grammar_and_errors(self):
        app.partner.turns.append({"reply": "Salut !"})
        with mock.patch.object(app, "ask_claude", return_value="Salut is informal."):
            self.assertEqual(self.ask("POST", "/grammar?value=0"), (200, {"text": "Salut is informal."}))
        with mock.patch.object(app, "ask_claude", side_effect=app.UserError("nope")):
            self.assertEqual(self.ask("POST", "/translation?value=0"), (422, {"error": "nope"}))

    def test_settings_change(self):
        self.ask("POST", "/level?value=advanced")
        self.ask("POST", "/pause?value=on")
        state = self.ask("GET", "/state")[1]
        self.assertEqual((state["level"], state["paused"]), ("advanced", True))


if __name__ == "__main__":
    unittest.main()
