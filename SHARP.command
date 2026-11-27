#!/bin/bash
# Double-click this file on a Mac to start the SHARP app in your browser.
cd "$(dirname "$0")" || exit 1

for env in .venv venv; do
  if [ -x "$env/bin/sharp" ]; then
    exec "$env/bin/sharp" app "$@"
  fi
done

if command -v sharp >/dev/null 2>&1; then
  exec sharp app "$@"
fi

echo "SHARP is not installed yet. In Terminal, run:"
echo
echo "  cd \"$PWD\""
echo "  uv venv --python 3.13"
echo "  uv pip install -r requirements.txt"
echo
read -r -p "Press Return to close."
