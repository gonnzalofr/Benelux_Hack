# Instructions for AI coding agents working in `app/` (Task B)

Two people build this together. Keep their parts consistent:

- **`app/API.md` is the contract.** Read it before editing. Never change an endpoint, JSON field,
  unit or CSV column without updating `API.md` in the same change, and say so in your summary so
  the human can tell their teammate.
- **Ownership:** Tuana owns `app/static/index.html` (the tablet page). Her teammate owns
  `app/server.py`. Edit the other person's file only if your human asks, and keep that edit small.
- Coordinates are normalised 0..1 from the top-left of the screen. Don't introduce pixels or
  millimetres into the API.
- Keep it simple: one HTML file with inline CSS/JS and no build step; Flask only on the server.
  The humans are beginners, so comment the code in plain words.
- Repo rules apply: see `REVIEW.md` (no secrets, no hard-coded ports or devices, ruff clean).
  Run `ruff check .` and `ruff format .` before committing Python.
- Test without the robot: run the server, open `http://localhost:5000/?finger=1` (port `5000` is
  the default; replace it with `APP_PORT` if configured differently) — or tick "finger mode", which
  is off by default — tap with a finger, and check that a row appears in `results/taps.csv`.
