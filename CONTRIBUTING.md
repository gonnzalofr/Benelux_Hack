# Contributing

0. Once per clone, turn on the commit guard: `git config core.hooksPath .githooks`. Each commit is
   then checked in under a second for secrets, datasets/checkpoints, big files and ruff. Skip it once
   (urgent) with `git commit --no-verify`; CI runs the same checks on the PR.
1. Branch from `main` as `<name>/<topic>` (e.g. `alex/teleop-config`). Nobody can push to `main`.
2. Keep the PR small and focused on one area, then open it against `main` and fill in the template.
3. Self-review first: run your AI assistant against [REVIEW.md](REVIEW.md) (e.g. Claude Code `/code-review`) and fix what it finds.
4. CodeRabbit reviews automatically; if it didn't, comment `@coderabbitai review`. Resolve every thread (fix or reply).
5. CI (`lint`: ruff + pytest if `tests/` exists) must be green. Run `ruff check .` and `ruff format .` locally, as separate commands (Windows PowerShell 5.1 doesn't support `&&`).
6. Merge with **Squash and merge** (the only allowed method) and delete the branch.
