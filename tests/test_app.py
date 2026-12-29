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
        self.assertEqual(app.split_reply("Ah, super !\n\nFIX: **je suis allé** - use être"),
                         ("Ah, super !", "je suis allé - use être"))
        self.assertEqual(app.split_reply("Ça va ?\n"), ("Ça va ?", ""))

    def test_silence_is_not_transcribed(self):
        self.assertEqual(app.transcribe(np.zeros(16000, dtype=np.float32)), "")


class Server(unittest.TestCase):
    def setUp(self):
        app.history.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def post(self, path, body=b"", **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        connection.request("POST", path, body, headers)
        response = connection.getresponse()
        result = response.status, json.loads(response.read())
        connection.close()
        return result

    def test_other_websites_are_refused(self):
        self.assertEqual(self.post("/reset", Origin="https://evil.example")[0], 403)
        self.assertEqual(self.post("/reset", Host="evil.example")[0], 403)

    def test_bad_input_is_refused(self):
        self.assertEqual(self.post("/talk?level=nope", b"0000")[0], 400)
        self.assertEqual(self.post("/talk", b"123")[0], 400)

    def test_turn_is_remembered_and_reset(self):
        with mock.patch.multiple(app, transcribe=lambda a: "Bonjour", think=lambda h, l: ("Salut !", ""),
                                 speak=lambda t, s: b"wav"):
            status, data = self.post("/talk", b"\0" * 4)
        self.assertEqual((status, data["heard"], data["reply"]), (200, "Bonjour", "Salut !"))
        self.assertEqual(app.history, [("user", "Bonjour"), ("claude", "Salut !")])
        self.post("/reset")
        self.assertEqual(app.history, [])

    def test_failed_turn_is_not_remembered(self):
        def fail(*_):
            raise app.UserError("nope")
        with mock.patch.multiple(app, transcribe=lambda a: "Bonjour", think=fail):
            self.assertEqual(self.post("/talk", b"\0" * 4), (422, {"error": "nope"}))
        self.assertEqual(app.history, [])


if __name__ == "__main__":
    unittest.main()
