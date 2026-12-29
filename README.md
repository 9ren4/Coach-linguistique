# Coach-linguistique

A hands-free French conversation partner. Start the app and it greets you aloud. Speak French, stop when you finish, and Claude answers in French, then listens again. Each answer comes with a simple pronunciation guide, and mistakes are corrected on screen in simple English.

Press **English translation** under an answer to see the whole meaning and a word-by-word list. Press **Grammar** inside it for an explanation. Claude writes these only when you ask.

```
your voice → Whisper → Claude Code → Mac voice → your speakers
            (your Mac)   (online)     (your Mac)
```

Your recordings stay on your Mac and are never saved. The text of the conversation is sent to Anthropic to get each reply.

## What you need

- A Mac with an Apple chip (M1 or later) and about 3 GB of free space
- [uv](https://docs.astral.sh/uv/), which installs Python and the packages
- [Claude Code](https://code.claude.com/docs), installed and signed in

## Start

Double-click `start.command`, or run:

```sh
uv run python app.py --open
```

The first start downloads the speech model (about 1.6 GB). Allow the microphone when macOS asks. The browser page shows the text and has a Pause button that turns the microphone off. Press Control-C in the terminal to stop.

## Settings

Level and speed are on the page. These can be set in the terminal before starting:

| Name | Default | What it changes |
|---|---|---|
| `VOICE` | `Thomas` | Any French voice listed by `say -v '?'` |
| `CLAUDE_MODEL` | `haiku` | The Claude model |
| `WHISPER_MODEL` | `mlx-community/whisper-large-v3-turbo` | The speech recognition model |
| `PAUSE` | `1.5` | Seconds of silence that end your turn |
| `PORT` | `8000` | The local address |

## Claude account

The app runs your own copy of Claude Code, so it uses whichever account you are signed in to and counts towards that plan's limits. It never sees your login details. It ignores `ANTHROPIC_API_KEY`. Check [Anthropic's terms](https://code.claude.com/docs/en/legal-and-compliance) before building this into something you offer to other people.

## Changing the parts

`app.py` has one function for each step: `next_utterance()`, `transcribe()`, `think()` and `speak()`. Replace one to use another engine. Windows and Linux would need new versions of `transcribe()` and `speak()`.

Whisper sometimes tidies up what you said, so small mistakes can go unnoticed, and the app doesn't judge pronunciation.

## Tests

```sh
uv run python -m unittest
```

## Credits

- Speech recognition: [Whisper](https://github.com/openai/whisper) by OpenAI, using [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) and the [model converted by the MLX community](https://huggingface.co/mlx-community/whisper-large-v3-turbo)
- Knowing when you start and stop talking: [Silero VAD](https://github.com/snakers4/silero-vad)
- Replies: [Claude](https://claude.com) by Anthropic, through Claude Code
- Voice: Apple's built-in macOS voices

## Licence

This app's code is under the [MIT licence](LICENSE). The tools above have their own licences and terms.
