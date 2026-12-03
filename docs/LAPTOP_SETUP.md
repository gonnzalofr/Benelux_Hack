# Laptop setup checklist

Set up your laptop before Thursday 3 Dec. This is the machine that plugs into the robot arms by
USB, so every teammate needs it working. Tick each box as you go.

Prefer to let your AI coding assistant do it? Paste [LOCAL_AGENT_PROMPT.md](LOCAL_AGENT_PROMPT.md)
into a session in your projects folder. It follows this same checklist.

**Before you start:** note your OS and shell (Windows / macOS / Linux). If a program is already
installed, check its version and move on. Don't reinstall it.

## Where work runs

- **Your laptop:** hardware work: calibration, teleoperation, recording datasets and running
  policies on the arm.
- **A cloud GPU:** heavy training (Colab, or Hugging Face / Nebius credits). Not your laptop.
- **The team server:** pure code changes can be written there.

## 1. Install the programs

- [ ] **Git** and the **GitHub CLI** (`gh`). Then log in: `gh auth login` (HTTPS, browser login).
- [ ] **Miniforge** (conda). Create and activate the env, then add ffmpeg:

  ```bash
  conda create -y -n lerobot python=3.12
  conda activate lerobot
  conda install -y ffmpeg -c conda-forge
  ```

  Check the [LeRobot install docs](https://huggingface.co/docs/lerobot/en/installation) first. If
  they now recommend a different Python version or install command, follow the docs and tell the
  team. (If you only run the tap bench, tablet app or Dobot without LeRobot, a standard Python 3.12
  `.venv` works too.)
- [ ] **LeRobot**, inside the env, with the motor drivers for the SO-101 arms (`feetech`) and the
  record / replay / calibrate tools (`core_scripts`):
  `pip install "lerobot[feetech,core_scripts]"`. Keep the double quotes so it also works in
  Windows cmd.exe.
- [ ] **Hugging Face login** with your own token: `hf auth login` (older versions:
  `huggingface-cli login`). Paste the token at the prompt. Never write it to a file in the repo.
- [ ] **Dev and app tools**, inside the env: `pip install ruff==0.17.6 pytest flask`. That's the
  same ruff version the repo's CI uses, and `flask` is needed for the tablet app and its tests.
  (On the laptop plugged into the Dobot Magician, also install `pip install "pyserial>=3.5"` and
  `pip install --no-deps pydobot`; see [DOBOT.md](DOBOT.md).)

### USB access to the arm

Pick your OS:

- **Linux:** add yourself to the `dialout` group, then log out and back in:
  `sudo usermod -aG dialout $USER`
- **Windows:** use the native conda install above first. Ports show up as `COMx`, and webcams
  work through OpenCV. Fall back to WSL2 + [usbipd-win](https://github.com/dorssel/usbipd-win)
  only if native LeRobot fails.
- **macOS:** nothing to do. Ports show up as `/dev/tty.usbmodem*`.
- **All:** install the CH34x/CH343 USB-serial driver only if the arm's port doesn't appear.

## 2. Set up the repo

- [ ] Clone it into your projects folder: `gh repo clone gonnzalofr/Benelux_Hack`
- [ ] Turn on the team commit guard, in the repo folder: `git config core.hooksPath .githooks`.
  It checks each commit for secrets, datasets/checkpoints, big files and ruff.
- [ ] Read [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md),
  [REVIEW.md](../REVIEW.md) and [RESOURCES.md](RESOURCES.md).
- [ ] Copy `.env.example` to `.env` in the repo root for machine-specific values (it's already
  gitignored). Leave values empty until hardware is plugged in (`DOBOT_PORT` / `DOBOT_TABLET_Z` for
  the tap bench, or `ROBOT_FOLLOWER_PORT` / `ROBOT_LEADER_PORT` for the SO-101).
- [ ] Smoke test, inside the env and the repo folder:

  ```bash
  python -c "import lerobot; print(lerobot.__version__)"  # only if LeRobot is installed
  ruff check .
  ruff format --check .
  pytest
  ```

  Run the commands one per line: Windows PowerShell 5.1 doesn't support `&&`. Skip the first line
  if you used the `.venv` option without LeRobot; all applicable checks must pass.

- [ ] When everything works, tick your name on
  [issue #3 (Dev environment for everyone)](https://github.com/gonnzalofr/Benelux_Hack/issues/3).

## 3. Rules for working in this repo

### Pull requests

- **Never push to `main`.** It's protected. Branch as `<your-github-name>/<topic>`, keep PRs
  small and focused on one area, and fill in the PR template.
- **Before opening a PR:** run `git pull --rebase origin main`, then `ruff check .`,
  `ruff format --check .` and `pytest`. All must pass. Self-review the
  diff against [REVIEW.md](../REVIEW.md) with your AI assistant (in Claude Code: `/code-review`).
- **After opening a PR:** comment `@coderabbitai review` if it didn't run automatically. Address
  its comments or reply with why not, and resolve the threads. Merge only when `lint` is green,
  and always squash-merge.
- **Never commit** secrets, `.env`, datasets, videos or model checkpoints. Push datasets and
  models to the Hugging Face Hub and link them.
- **No hard-coded serial ports or device paths.** Read them from env or config.

### Robot safety

- Before running any command that moves an arm, say what will move. Check that the workspace is
  clear and that a hand is near the power switch or e-stop.
- Start new policies at conservative speed and torque.
- Never leave a policy running unattended.
