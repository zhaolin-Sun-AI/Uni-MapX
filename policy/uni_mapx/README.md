# Uni-MapX · RoboDojo adapter

The XPolicyLab policy identifier is `uni_mapx`. The adapter receives the
instruction, three RGB views and public robot state. It emits 14 joint
targets per step for the two arms and grippers of the ARX X5. The public
robot description lives under `ROBODOJO_ROOT/Assets/Robots/x5`.

Follow the [installation and evaluation guide](../../README.md#installation)
to set up the perception service and either planner gateway. Keep the gateway
on the policy host. It opens a Unix socket for the current episode.

## Planner tools

- `python` runs a cell in an isolated notebook. Variables and functions
  persist within the episode. `ctrl.show_image` returns an image to the
  planner. `skill` calls an exported controller method by name and saves
  its value in `_result`.
- During a decision the action bridge blocks physical steps. Movement
  methods that support previews run in dry mode. Only the final action
  program can advance the robot.
- `ctrl.help()` lists capabilities and their signatures. For example,
  `ctrl.plan(actions, show=True)` previews a sequence of poses, jaw states
  and rigid payload estimates against the observed map.

## Motion and contact

Check the approach, grasp, transfer, release and withdrawal. Sparse or
occluded surfaces leave uncertainty, especially for thin and flexible objects.
Inspect current views and measured motion after contact. A successful motor
command alone cannot establish that an object moved with the hand.

- `grasp` takes measured object vertices. Its check uses opposing contact
  rays and the swept finger volumes. It closes the gripper at the current
  pose, leaving the decision to lift until a later observation.
- For a handoff, verify that both hands touched the same rigid body. Carry
  signed directions through both rotations using a common reference time.
- A shifted load loses its motion envelope and live tip estimate. Measure
  it again, then call `bind_payload` with the current step before further
  guarded motion. Withdrawal and release on known support remain available.
- `fit_check` evaluates a measured section of a straight opening.
  `object_progress` compares matched 3D points against rigid wrist motion.
  Both depend on landmark selection, visibility and uncertainty estimates.

The runtime builds its episode state from live observations and optional
official demonstration summaries. The [evaluation records](../../evaluation/)
are for offline analysis.
