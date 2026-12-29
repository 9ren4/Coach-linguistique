"""French voice partner: speak French, hear Claude answer in French.

The three steps are the functions transcribe(), think() and speak().
Replace any one of them to use a different engine.
"""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

PORT = int(os.environ.get("PORT", "8000"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "haiku")
VOICE = os.environ.get("VOICE", "Thomas")

SAMPLE_RATE = 16_000
MAX_BYTES = SAMPLE_RATE * 4 * 120  # two minutes of 32-bit audio
MAX_TURNS = 20
PAGE = Path(__file__).parent / "static" / "index.html"

LEVELS = {
    "beginner": "a beginner: use very common words, the present tense where possible, and at most two short sentences",
    "intermediate": "intermediate: use everyday French and at most three sentences",
    "advanced": "advanced: speak naturally, with idioms, in at most four sentences",
}
SPEEDS = {"slow": 130, "normal": 175, "fast": 210}  # words per minute

PROMPT = """You are a warm, curious French conversation partner. The learner is {level}.
Their messages are transcripts of speech. Answer in French and usually end with one simple question.
Your answer is read aloud: plain sentences only, no markdown, emoji or lists.
If the learner's latest message has a real grammar or vocabulary mistake, add a final line that
starts with "FIX:" and gives the corrected French and a short reason in simple English.
Ignore spelling, punctuation, capitals, and endings that sound the same aloud, because the
transcriber chose those. If there is no mistake, do not write a FIX line."""


class UserError(Exception):
    """A problem worth showing to the person using the app."""


# MLX models must stay on one thread, so all transcription runs on this one.
whisper_thread = ThreadPoolExecutor(max_workers=1)


def _transcribe(audio):
    import mlx_whisper

    result = mlx_whisper.transcribe(
        audio, path_or_hf_repo=WHISPER_MODEL, language="fr", condition_on_previous_text=False
    )
    return " ".join(s["text"].strip() for s in result["segments"] if s["no_speech_prob"] < 0.6)


def transcribe(audio):
    """Turn 16 kHz mono float32 audio into French text, on this Mac."""
    # Whisper invents words when given silence, so reject it first.
    if len(audio) < SAMPLE_RATE * 0.3 or np.sqrt(np.mean(audio**2)) < 0.002:
        return ""
    return whisper_thread.submit(_transcribe, audio).result().strip()


def think(history, level):
    """Get Claude's reply through the Claude Code login on this computer."""
    earlier = "\n".join(f"{'Learner' if who == 'user' else 'You'}: {text}" for who, text in history[:-1])
    message = (
        f"Earlier conversation, already corrected:\n{earlier or '(none)'}\n\n"
        f"The learner's latest message:\n{history[-1][1]}\n\n"
        "Write your reply, without a name label. Only the latest message may get a FIX line."
    )
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    env["MAX_THINKING_TOKENS"] = "0"
    command = [
        "claude", "-p", "--model", CLAUDE_MODEL, "--tools", "", "--setting-sources", "",
        "--strict-mcp-config", "--no-session-persistence",
        "--system-prompt", PROMPT.format(level=LEVELS[level]),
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
    return split_reply(done.stdout)


def split_reply(text):
    """Separate the spoken reply from the correction."""
    reply, _, fix = re.sub(r"\*\*", "", text).partition("FIX:")
    return re.sub(r"^(You|Claude):\s*", "", reply.strip()), fix.strip()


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


history = []
turn_lock = threading.Lock()


def take_turn(audio, level, speed):
    with turn_lock:
        heard = transcribe(audio)
        if not heard:
            raise UserError("I didn't hear anything. Hold the button while you speak.")
        reply, fix = think([*history[-MAX_TURNS:], ("user", heard)], level)
        wav = speak(reply, speed)
        history.extend([("user", heard), ("claude", reply)])
        return {"heard": heard, "reply": reply, "fix": fix, "audio": base64.b64encode(wav).decode()}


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
        if urlparse(self.path).path != "/":
            return self.send(404, {"error": "Not found"})
        self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        self.close_connection = True
        if not self.is_local():
            return self.send(403, {"error": "Forbidden"})
        url = urlparse(self.path)
        if url.path == "/reset":
            with turn_lock:
                history.clear()
            return self.send(200, {})
        if url.path != "/talk":
            return self.send(404, {"error": "Not found"})
        query = parse_qs(url.query)
        level, speed = query.get("level", ["beginner"])[0], query.get("speed", ["slow"])[0]
        length = self.headers.get("Content-Length", "")
        if level not in LEVELS or speed not in SPEEDS or not length.isdigit() or int(length) % 4:
            return self.send(400, {"error": "Bad request"})
        if int(length) > MAX_BYTES:
            return self.send(413, {"error": "That was too long. Keep it under two minutes."})
        audio = np.frombuffer(self.rfile.read(int(length)), dtype="<f4")
        if not np.isfinite(audio).all():
            return self.send(400, {"error": "Bad audio"})
        try:
            self.send(200, take_turn(audio, level, speed))
        except UserError as error:
            self.send(422, {"error": str(error)})
        except BrokenPipeError:
            pass
        except Exception as error:
            print(f"Error: {error!r}", file=sys.stderr)
            self.send(500, {"error": "Something went wrong. See the terminal window."})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print("Loading speech recognition (the first run downloads about 1.6 GB)...", flush=True)
    whisper_thread.submit(_transcribe, np.zeros(SAMPLE_RATE, dtype=np.float32)).result()
    print(f"Ready: http://localhost:{PORT}  (press Control-C to stop)", flush=True)
    if "--open" in sys.argv:
        subprocess.run(["open", f"http://localhost:{PORT}"])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nAu revoir !")


if __name__ == "__main__":
    main()
