# Prompt for the AI session on your laptop

Copy everything below the line into the AI coding session that runs in your local projects
folder (Claude Code, etc.). Replace `<your-github-name>` with your GitHub username first.

The human-readable version of the same steps is [LAPTOP_SETUP.md](LAPTOP_SETUP.md).

---

You are setting up my laptop for the Benelux Robotics Hackathon: Embodied track, 3–4 Dec 2026,
Eindhoven. We're a 4-person team, and our repo is https://github.com/gonnzalofr/Benelux_Hack.
My GitHub username is `<your-github-name>`. This laptop is the machine that plugs into the robot
arms by USB. Code may also be written on a shared team server. Training happens on a cloud GPU,
not on this laptop.

Before you install anything, check which OS and shell this is (Windows / macOS / Linux). Tell me
your plan in one short list. Then do it step by step, and ask me before each install that needs
admin rights. If something is already installed, check its version and move on. Don't reinstall
it.

## 1. Programs to install

1. **Git** and **GitHub CLI** (`gh`). Then run `gh auth login` (HTTPS, browser login).
2. **Miniforge** (conda). Create the env:
   `conda create -y -n lerobot python=3.12`, then `conda activate lerobot`, then
   `conda install -y ffmpeg -c conda-forge`.
   First check https://huggingface.co/docs/lerobot/en/installation. If it now recommends a
   different Python version or install command, follow the docs and tell me. (If this laptop only
   runs the tap bench, tablet app or Dobot without LeRobot, a standard Python 3.12 `.venv` works
   too.)
3. **LeRobot**, inside the env: `pip install "lerobot[feetech,core_scripts]"`. `feetech` is the
   motor driver for the SO-101 arms, and `core_scripts` adds the record / replay / calibrate
   tools. Keep the double quotes so it also works in Windows cmd.exe.
4. **Hugging Face login**: `hf auth login` (on older versions, `huggingface-cli login`). I paste
   my own token myself. Never write it to a file in the repo.
5. **Dev and app tools**, inside the env: `pip install ruff==0.17.6 pytest flask`. That's the same
   ruff version the repo's CI uses, and `flask` is needed for the tablet app and its tests. (On the
   Dobot laptop, also run `pip install "pyserial>=3.5"` and `pip install --no-deps pydobot`; see
   `docs/DOBOT.md`.)
6. **USB access to the arm**:
   - Linux: add me to the `dialout` group (`sudo usermod -aG dialout $USER`, then log out and
     back in).
   - Windows: use the native conda install first. Ports show up as `COMx`, and webcams work
     through OpenCV. Fall back to WSL2 + usbipd-win only if native LeRobot fails.
   - macOS: nothing to do. Ports are `/dev/tty.usbmodem*`.
   - Install the CH34x/CH343 USB-serial driver only if the arm's port doesn't appear.

## 2. Repo setup

1. Ask me which folder I keep projects in. Clone there: `gh repo clone gonnzalofr/Benelux_Hack`.
   Then, in the repo, turn on the team commit guard: `git config core.hooksPath .githooks`.
2. Read `README.md`, `CONTRIBUTING.md`, `REVIEW.md`, `docs/RESOURCES.md` and
   `docs/LAPTOP_SETUP.md`, and follow them.
3. Copy `.env.example` to `.env` (it's already gitignored) for machine-specific values
   (`DOBOT_PORT` / `DOBOT_TABLET_Z` for the tap bench, or `ROBOT_FOLLOWER_PORT` /
   `ROBOT_LEADER_PORT` for the SO-101). Leave values empty until hardware is plugged in.
4. Smoke test: if LeRobot was installed, run `python -c "import lerobot; print(lerobot.__version__)"`
   (skip that line on a `.venv` setup without LeRobot), then run `ruff check .`,
   `ruff format --check .` and `pytest` in the repo, as separate commands (Windows PowerShell 5.1
   doesn't support `&&`). Check that each applicable command succeeds.
5. When everything works, tick my name on issue #3 (Dev environment for everyone):
   `gh issue view 3 -R gonnzalofr/Benelux_Hack`, then edit the checkbox next to my username.

## 3. Rules for all your future work in this repo

- **Never push to `main`.** It's protected. Branch as `<your-github-name>/<topic>`, keep PRs
  small and focused on one area, and fill in the PR template.
- **Before opening a PR:** `git pull --rebase origin main`, then run `ruff check .`,
  `ruff format --check .` and `pytest` as separate commands, check that
  each one passes, and self-review
  the diff against `REVIEW.md` (in Claude Code: `/code-review`).
- **After opening a PR:** comment `@coderabbitai review`, address its comments or reply with why
  not, and resolve threads. Merge only when `lint` is green, and always squash-merge. Ask me
  before merging.
- **Never commit** secrets, `.env`, datasets, videos or model checkpoints. Push datasets and
  models to the Hugging Face Hub and link them.
- **No hard-coded serial ports or device paths.** Read them from env/config.
- **Robot safety:**
  - Before running any command that moves an arm, tell me what will move, and wait for me to
    confirm that the workspace is clear and my hand is near the power or e-stop.
  - Start new policies at conservative speed/torque.
  - Never leave a policy running unattended.
- **Where work runs:**
  - Hardware (calibration, teleop, recording, running policies) happens here.
  - Heavy training happens on a cloud GPU.
  - Pure code changes can go to the team server.
