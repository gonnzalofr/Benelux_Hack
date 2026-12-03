# Embodied · Give AI a Body: hackathon day brief

The organisers' brief for our track. For a crash course on the tooling see
[RESOURCES.md](RESOURCES.md), and for project starting points see [PROPOSED_IDEAS.md](PROPOSED_IDEAS.md).

## The challenge

Build a useful behaviour on a real robot with North Star.

This challenge explores physical AI: connecting demonstrations, data and software to a robot that
moves and interacts with objects. **Each team will have its own ElRobot set: one leader arm and one
follower arm, two arms per team.** You can use the leader to demonstrate movements, observe what
happens on the follower, and develop a behaviour through experimentation.

The aim is to move from an idea to something that works on the physical arm. This could involve
collecting demonstrations, exploring a learned policy, connecting an AI-assisted control workflow,
or improving how reliably the robot performs a task.

## Judging criteria

Choose your own physical AI task and show it working live at your team's table on Friday.

- **Creativity.** What's original or surprising about the idea or the way your team made it work?
- **Live demo.** Show your prototype performing its task and explain what the AI does during the demo.
- **Technical execution.** Explain what you tested, what you improved, and how the prototype handles
  a change relevant to its task.
- **Build in public.** Share at least one post on **X or LinkedIn** during the hackathon showing what
  your team built or learned. Tag **northstar**, and **imec NL and partners**, use
  **#beneluxroboticshackhton**, and include the post link in your submission.

## Meet the two arms

### Leader

![Leader arm drawing from NormaCore's ElRobot assembly manual](images/elrobot-leader.png)

*Leader arm drawing from NormaCore's official ElRobot assembly manual. The manual credits the
SO-ARM100 project by TheRobotStudio.*

The hand-operated arm used to demonstrate movements.
[Leader assembly manual](https://github.com/norma-core/norma-core/blob/main/hardware/elrobot/manual-leader.pdf)

### Follower

![ElRobot follower reference photo](images/elrobot-follower.png)

*ElRobot follower reference photo supplied by Oleksandr. The pictured task is an example of the
hardware in use; the hackathon task will be introduced at the event.*

The arm that carries out the movements and interacts with objects.
[Follower assembly manual](https://github.com/norma-core/norma-core/blob/main/hardware/elrobot/manual-follower.pdf)

## How the control and learning workflow fits together

The leader gives you a way to demonstrate movement. The follower performs it. **Teleoperation** is
the starting point for exploring that connection; recording demonstrations can then provide examples
for a learning workflow.

A demonstration-based approach needs a way to record observations and actions, inspect the data,
develop or adapt a policy, and run the resulting behaviour on the follower. An AI-assisted control
approach connects a model or agent to the tested robot interface and checks the result of each action.

NormaCore's Station documentation includes data collection, control and leader/follower
teleoperation references. LeRobot is a possible workflow for demonstration data and robot learning.

## Suggested build workflow

1. **Understand the setup:** identify the two arms and supported interface. Follow the event
   instructions for mounting, connections and calibration.
2. **Establish basic control:** start with a simple movement and check how the follower responds.
3. **Break down the task:** identify the movements, observations and decisions needed. Keep the first
   version small enough to try on the hardware.
4. **Collect demonstrations or connect your controller:** inspect recorded examples, or connect an
   AI-assisted controller through the tested interface.
5. **Develop the behaviour:** adapt the data, policy, planning or control logic. Change one part at a
   time so you can see what helps.
6. **Test and investigate failures:** note where the behaviour stops working and use those
   observations to guide the next improvement.
7. **Document the approach:** keep code, configuration and notes together. A short recording can help
   explain what works and where human input is still needed.

> This is a suggested development process.

## Materials and useful links

### Hardware and assembly references

- [NormaCore project repository](https://github.com/norma-core/norma-core): the main entry point for hardware, software and examples.
- [ElRobot hardware and design files](https://github.com/norma-core/norma-core/tree/main/hardware/elrobot): background on the arm and its components.
- [Leader assembly manual](https://github.com/norma-core/norma-core/blob/main/hardware/elrobot/manual-leader.pdf): visual instructions for understanding the leader's construction.
- [Follower assembly manual](https://github.com/norma-core/norma-core/blob/main/hardware/elrobot/manual-follower.pdf): the corresponding reference for the follower.

> These manuals help you understand the hardware that will be used.

### Control and teleoperation

- [NormaCore Station documentation](https://github.com/norma-core/norma-core/tree/main/software/station/bin/station): introduces data collection and control, with Python examples for reading motor state and sending commands.
- [Station leader/follower teleoperation example](https://github.com/norma-core/norma-core/tree/main/software/station/examples/st3215-remote-teleop-py): a Python example showing how leader motor positions can be mirrored to a follower through Station.

### Robot learning

- [LeRobot introduction](https://huggingface.co/docs/lerobot/index): an overview of the robotics-learning tools and documentation.
- [LeRobot imitation-learning tutorial](https://huggingface.co/docs/lerobot/il_robots): recording demonstrations, training a policy and running it on supported hardware.
- [Partner-recommended LeRobot Hackathon Guide](https://huggingface.co/spaces/nikodembartnik/LeRobot_Hackathon_Guide): an additional preparation resource linked from the existing challenge description.

> These resources are optional preparation.

See also: [Proposed ideas](PROPOSED_IDEAS.md).
