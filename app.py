"""French voice partner: a hands-free French conversation.

The steps are the functions next_utterance(), transcribe(), think() and speak().
Replace any one of them to use a different engine. Partner.run() joins them up.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

PORT = int(os.environ.get("PORT", "8000"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "haiku")
VOICE = os.environ.get("VOICE", "Thomas")
PAUSE = float(os.environ.get("PAUSE", "1.5"))  # seconds of silence that end your turn

SAMPLE_RATE = 16_000
CHUNK = 512  # samples the speech detector needs at a time
MAX_SPEECH = 60  # seconds
PLAYER = ["afplay"]
MAX_TURNS = 20
PAGE = Path(__file__).parent / "static" / "index.html"

LEVELS = {
    "beginner": "a beginner: use very common words, the present tense where possible, and at most two short sentences",
    "intermediate": "intermediate: use everyday French and at most three sentences",
    "advanced": "advanced: speak naturally, with idioms, in at most four sentences",
}
SPEEDS = {"slow": 130, "normal": 175, "fast": 210}  # words per minute

GREETING = "Bonjour ! Comment ça va aujourd'hui ?"
GREETING_SOUNDS = "bohn-zhoor! koh-mahn sah vah oh-zhoor-dwee?"

PROMPT = """You are a warm, curious French conversation partner. The learner is {level}.
Their messages are transcripts of speech. Answer in French and usually end with one simple question.
Your answer is read aloud: plain sentences only, no markdown, emoji or lists.
After your answer, always add a line that starts with "SAY:" and shows how to pronounce the whole
answer, for an English speaker who can't read phonetic symbols. Use simple English-style sounds with
hyphens between syllables, include liaisons, leave out silent letters, and write nasal vowels as
ahn, ohn, an. Example: "Comment allez-vous ?" becomes "koh-mahn tah-lay voo?"
If the learner's latest message has a real grammar or vocabulary mistake, add a final line that
starts with "FIX:" and gives the corrected French and a short reason in simple English.
Ignore spelling, punctuation, capitals, and endings that sound the same aloud, because the
transcriber chose those. If there is no mistake, do not write a FIX line.
Order: your answer, then SAY, then FIX if needed."""


TRANSLATE_PROMPT = """Translate the French text for an English-speaking learner.
Line 1: a natural English translation of the whole text.
Then one line for every French word, in order, written as: French = English meaning here
Keep contractions such as "j'ai" or "s'appelle" as one item, and keep fixed phrases such as
"est-ce que" or "aujourd'hui" together. Skip punctuation. Write nothing else, and no markdown."""

GRAMMAR_PROMPT = """Explain the grammar of the French text to a learner. The learner is {level}.
Write in simple English and explain any grammar term you use. Cover the two to four points that
matter most in this text, such as verb forms, gender, word order or question forms.
Write each point as one short paragraph that quotes the French words and says why they take that
form. Put a blank line between points. Plain text only: no markdown, headings or introduction."""


class UserError(Exception):
    """A problem worth showing to the person using the app."""


def microphone():
    """Yield short pieces of sound. The microphone is on only while this runs."""
    import sounddevice

    try:
        with sounddevice.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK) as stream:
            while True:
                yield stream.read(CHUNK)[0][:, 0].copy()
    except sounddevice.PortAudioError as error:
        raise UserError(f"The microphone didn't work: {error}") from None


def next_utterance(chunks, interrupted=lambda: False, on_speech=lambda: None):
    """Wait for someone to speak and finish. Returns the audio, or None if interrupted."""
    from silero_vad import VADIterator, load_silero_vad

    detector = VADIterator(load_silero_vad(onnx=True), sampling_rate=SAMPLE_RATE, min_silence_duration_ms=int(PAUSE * 1000))
    before = deque(maxlen=16)  # half a second, so the first word isn't clipped
    speech, silent_chunks = None, 0
    for chunk in chunks:
        if interrupted():
            return None
        # macOS sends pure zeros when the microphone is blocked.
        silent_chunks = 0 if chunk.any() else silent_chunks + 1
        if silent_chunks * CHUNK > SAMPLE_RATE * 5:
            raise UserError("No sound from the microphone. Allow Terminal in System Settings > Privacy & Security > Microphone.")
        event = detector(chunk) or {}
        if speech is None:
            before.append(chunk)
            if "start" in event:
                speech = list(before)
                on_speech()
        else:
            speech.append(chunk)
            if "end" in event or len(speech) * CHUNK > SAMPLE_RATE * MAX_SPEECH:
                return np.concatenate(speech)
    return None


def transcribe(audio):
    """Turn 16 kHz mono float32 audio into French text, on this Mac."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        audio, path_or_hf_repo=WHISPER_MODEL, language="fr", condition_on_previous_text=False
    )
    return " ".join(s["text"].strip() for s in result["segments"] if s["no_speech_prob"] < 0.6).strip()


def think(history, level):
    """Get Claude's next reply, its pronunciation and any correction."""
    earlier = "\n".join(f"{'Learner' if who == 'user' else 'You'}: {text}" for who, text in history[:-1])
    message = (
        f"Earlier conversation, already corrected:\n{earlier or '(none)'}\n\n"
        f"The learner's latest message:\n{history[-1][1]}\n\n"
        "Write your reply, without a name label. Only the latest message may get a FIX line."
    )
    return split_reply(ask_claude(PROMPT.format(level=LEVELS[level]), message))


def ask_claude(instructions, message):
    """Send one message through the Claude Code login on this computer."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    env["MAX_THINKING_TOKENS"] = "0"
    command = [
        "claude", "-p", "--model", CLAUDE_MODEL, "--tools", "", "--setting-sources", "",
        "--strict-mcp-config", "--no-session-persistence",
        "--system-prompt", instructions,
    ]
    try:
        done = subprocess.run(
            command, input=message, capture_output=True, text=True, timeout=60, env=env, cwd=tempfile.gettempdir(),
        )
    except FileNotFoundError:
        raise UserError("Claude Code isn't installed. See the README.") from None
    except subprocess.TimeoutExpired:
        raise UserError("Claude took too long to answer. Try again.") from None
    if done.returncode or not done.stdout.strip():
        detail = (done.stdout.strip() or done.stderr.strip())[:300]
        raise UserError(f"Claude couldn't answer: {detail or 'unknown error'}")
    return done.stdout.strip()


def translate(text):
    """Return the English translation and a list of (French, English) words."""
    first, *rest = ask_claude(TRANSLATE_PROMPT, text).replace("**", "").splitlines()
    words = [[part.strip() for part in line.split(" = ", 1)] for line in rest if " = " in line]
    return {"text": first.strip(), "words": words}


def explain_grammar(text, level):
    return {"text": ask_claude(GRAMMAR_PROMPT.format(level=LEVELS[level]), text).replace("**", "")}


def split_reply(text):
    """Separate the spoken reply from its pronunciation and the correction."""
    reply, *rest = re.split(r"^\s*(SAY|FIX):", text.replace("**", ""), flags=re.MULTILINE)
    notes = {label: note.strip() for label, note in zip(rest[::2], rest[1::2])}
    reply = re.sub(r"^(You|Claude):\s*", "", reply.strip())
    if not reply:
        raise UserError("Claude's answer was empty. Try again.")
    return reply, notes.get("SAY", ""), notes.get("FIX", "")


def speak(text, speed):
    """Turn French text into WAV audio with a built-in Mac voice."""
    text = text.replace("[[", "").replace("]]", "")  # `say` treats these as commands
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "reply.wav"
        done = subprocess.run(
            ["say", "-v", VOICE, "-r", str(SPEEDS[speed]), "-o", str(path),
             "--data-format=LEI16@22050", "-f", "-"],
            input=text, capture_output=True, text=True, timeout=60,
        )
        if done.returncode or not path.exists():
            raise UserError(f"The voice {VOICE} didn't work: {done.stderr.strip()[:200]}")
        return path.read_bytes()


class Partner:
    """The conversation. run() stays on one thread; the web page only changes settings."""

    def __init__(self):
        self.turns = []
        self.session = 0
        self.status, self.error = "starting", ""
        self.level, self.speed = "beginner", "slow"
        self.paused, self.replay = False, None
        self.interrupt = threading.Event()

    def state(self):
        return {"session": self.session, "status": self.status, "error": self.error, "level": self.level,
                "speed": self.speed, "paused": self.paused, "turns": list(self.turns)}

    def reset(self):
        self.session += 1
        self.turns, self.error, self.replay = [], "", None
        self.interrupt.set()

    def set_paused(self, paused):
        self.paused = paused
        self.interrupt.set()

    def ask_replay(self, number):
        self.replay = self.turns[number]["reply"]
        self.interrupt.set()

    def say(self, text):
        self.status = "speaking"
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            file.write(speak(text, self.speed))
            file.flush()
            player = subprocess.Popen([*PLAYER, file.name])
            while player.poll() is None:
                if self.interrupt.wait(0.05):
                    player.terminate()
                    player.wait()

    def step(self):
        """Do the next thing: replay, wait, greet, or take one turn."""
        self.interrupt.clear()
        if self.replay:
            text, self.replay = self.replay, None
            return self.say(text)
        if self.paused:
            self.status = "paused"
            self.interrupt.wait()
            return
        if not self.turns:
            self.turns.append({"heard": "", "reply": GREETING, "pronunciation": GREETING_SOUNDS, "fix": ""})
            return self.say(GREETING)
        session, self.status = self.session, "listening"
        audio = next_utterance(microphone(), self.interrupt.is_set, lambda: setattr(self, "status", "hearing"))
        if audio is None:
            return
        self.status, self.error = "thinking", ""
        heard = transcribe(audio)
        if not heard:
            return
        history = []
        for turn in self.turns[-MAX_TURNS:]:
            history += [("user", turn["heard"])] if turn["heard"] else []
            history.append(("claude", turn["reply"]))
        reply, pronunciation, fix = think([*history, ("user", heard)], self.level)
        if session != self.session:
            return  # the learner started over while Claude was thinking
        self.turns.append({"heard": heard, "reply": reply, "pronunciation": pronunciation, "fix": fix})
        if not self.interrupt.is_set():
            self.say(reply)

    def run(self):
        while True:
            try:
                self.step()
            except UserError as error:
                self.error = str(error)
                time.sleep(1)
            except Exception as error:
                print(f"Error: {error!r}", file=sys.stderr)
                self.error = "Something went wrong. See the terminal window."
                time.sleep(1)


partner = Partner()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # keep conversations out of the terminal

    def send(self, status, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def is_local(self):
        """Stop other websites from using this server through the browser."""
        port = self.server.server_port
        hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def do_GET(self):
        if not self.is_local():
            return self.send(403, {"error": "Forbidden"})
        path = urlparse(self.path).path
        if path == "/state":
            return self.send(200, partner.state())
        if path != "/":
            return self.send(404, {"error": "Not found"})
        self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        self.close_connection = True
        if not self.is_local():
            return self.send(403, {"error": "Forbidden"})
        url = urlparse(self.path)
        value = parse_qs(url.query).get("value", [""])[0]
        if url.path == "/reset":
            partner.reset()
        elif url.path == "/pause" and value in ("on", "off"):
            partner.set_paused(value == "on")
        elif url.path == "/level" and value in LEVELS:
            partner.level = value
        elif url.path == "/speed" and value in SPEEDS:
            partner.speed = value
        elif url.path == "/replay" and value.isdecimal() and int(value) < len(partner.turns):
            partner.ask_replay(int(value))
        elif url.path in ("/translation", "/grammar") and value.isdecimal() and int(value) < len(partner.turns):
            text = partner.turns[int(value)]["reply"]
            try:
                answer = translate(text) if url.path == "/translation" else explain_grammar(text, partner.level)
            except UserError as error:
                return self.send(422, {"error": str(error)})
            return self.send(200, answer)
        else:
            return self.send(400, {"error": "Bad request"})
        self.send(200, partner.state())


def main():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"Address {PORT} is already in use. Is the app already running in another window?")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if "--open" in sys.argv:
        subprocess.run(["open", f"http://localhost:{PORT}"])
    try:
        print("Loading speech recognition (the first run downloads about 1.6 GB)...", flush=True)
        transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
        print(f"Ready. Just speak French. Text: http://localhost:{PORT}  (Control-C to stop)", flush=True)
        partner.run()
    except KeyboardInterrupt:
        print("\nAu revoir !")


if __name__ == "__main__":
    main()
