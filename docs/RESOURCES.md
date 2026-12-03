# Benelux Robotics Hackathon: crash-course resources

Event: 3–4 Dec 2026, Holst Centre (HTC 31), Eindhoven. Day 1 09:00–16:00, day 2 08:30–15:00. No overnight hacking, so you get about 13 hours of build time.

Bring an ID card or passport for check-in at reception (per https://luma.com/hdg4ktrb).

Track: **Embodied, with northstar**. Build a physical AI demo on ElRobot arms (also available: Franka FR3, vacuum-gripper arms, SO-101, Dobot Magician, Reachy Mini, Unitree Go2, Jetson Orin Nano).

Sponsors to keep in mind: Hugging Face, NormaCore (the company behind ElRobot), ElevenLabs (voice), Avular.

Judging criteria and the track challenge are in the organisers' [brief](BRIEF.md), and starting points are in [PROPOSED_IDEAS.md](PROPOSED_IDEAS.md). The event page still has no detailed programme or submission rules. Ask the organisers on the Luma page.

## 1. The core stack: LeRobot (learn this first)

LeRobot is Hugging Face's Python library for real robots. It covers teleoperation, recording datasets, training policies and running them on the arm. Almost every arm in this track is either supported or is the reference arm.

- Docs: https://huggingface.co/docs/lerobot/en
- Repo and README: https://github.com/huggingface/lerobot
- SO-101 setup (assembly, motor IDs, calibration): https://wiki.seeedstudio.com/lerobot_so100m_new/
- NVIDIA course, *Sim-to-real with SO-101*: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/04-lerobot.html
- LeLab, a browser GUI for LeRobot (useful for teammates who avoid the CLI): https://www.hackster.io/news/lelab-is-hugging-face-s-new-browser-based-gui-for-the-lerobot-ecosystem-d73ff19088f6
- Warning: LeRobot's APIs change often, and older blog tutorials go stale. Trust the official docs over blogs.

**The standard workflow:** leader arm teleop → record about 50 demos (`lerobot-record`, pushed to the HF Hub) → train **ACT** (fast, one GPU, a few hours) or fine-tune **SmolVLA** (follows language instructions) → run the policy on the follower arm.

- SmolVLA fine-tune on SO-101, step by step: https://learn.arm.com/learning-paths/laptops-and-desktops/finetune-smolvla-lerobot/1-introduction/
- ACT vs SmolVLA explained (XLeRobot docs): https://xlerobot.readthedocs.io/en/latest/software/getting_started/VLA_smol.html

## 2. ElRobot (the track's main arm)

- An open-source, 3D-printed 7+1 DOF arm from NormaCore, built for teleoperation and AI data collection. It ships with URDF and MuJoCo models. Overview (secondary source): https://industrialmonitordirect.com/blogs/knowledgebase/elrobot-71-dof-3d-printed-robotic-arm-technical-overview
- **Unverified:** whether LeRobot supports it yet. On day 1, ask the NormaCore people for their SDK or LeRobot fork. NormaCore and Nebius have demoed a fine-tuned policy running live on it.

## 3. Other hardware (pick one at most, as a stretch goal)

- **Reachy Mini** (expressive desk robot, Python SDK, simulator available): https://huggingface.co/docs/reachy_mini/index. Run the daemon first, then your scripts.
- **Unitree** via LeRobot (G1 guide; there's no Go2 guide): https://huggingface.co/docs/lerobot/en/unitree_g1
- **Jetson Orin Nano**: use it for on-device inference (a small VLM or the policy). Expect to spend time setting it up.

## 4. What winning projects looked like

- HF LeRobot worldwide hackathon winners: https://www.huggingface.co/spaces/LeRobot-worldwide-hackathon/all-winners
- "Spice Terminator", an SO-101 that wipes plates (imitation learning plus a VLM): https://darthgera123.github.io/blogs/hackathon/robot
- Two-arm collaborative pick-and-place with VLAs (Embodied AI Hackathon winner): https://www.hackster.io/news/embodied-ai-hackathon-winners-announced-2dc69c76942e
- Seeed embodied AI hackathon recap: https://seeed.cc/post/2025-embodied-ai-hackathon-recap
- LeMonkey, a language-conditioned pick-and-place on SO-101: https://github.com/Ace3Z/LeMonkey

**Pattern:** one narrow, visual task, done reliably, plus a "wow" layer (voice instructions via ElevenLabs, or a VLM that decides what to pick). Perceive → decide → act, exactly as the track describes.

## 5. Prep before Thursday 3 Dec

1. Everyone: set up your laptop with the [laptop setup checklist](LAPTOP_SETUP.md) (or paste the [local agent prompt](LOCAL_AGENT_PROMPT.md) into your AI session). You need a Hugging Face account and token for it. Read the LeRobot imitation-learning tutorial.
2. Book GPU access for training (Colab or HF / Nebius credits). Training ACT takes hours, so start recording data early on day 1.
3. Choose the demo idea and assign roles: data/teleop, training, perception/LLM layer, integration and demo.
