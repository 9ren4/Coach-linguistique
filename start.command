#!/bin/zsh
# Double-click this file to start the app and open it in your browser.
cd "${0:A:h}" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
exec uv run python app.py --open
