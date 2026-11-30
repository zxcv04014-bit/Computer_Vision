#!/bin/zsh
set -e
cd -- "${0:A:h}"
if [[ -x .venv/bin/python ]]; then
    runner=.venv/bin/python
elif [[ -x /tmp/cv-pilot-venv/bin/python ]]; then
    runner=/tmp/cv-pilot-venv/bin/python
else
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    runner=.venv/bin/python
fi
exec "$runner" test_photos.py "$@"
