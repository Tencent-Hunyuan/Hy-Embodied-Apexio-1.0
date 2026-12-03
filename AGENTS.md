<!-- A summary of docs/agent/README.md#operating-rules (and docs/agent/README_zh.md#操作规则): change them together. -->

# AGENTS.md

For a coding agent working in this repository for a user. When the user wants something set up, trained, evaluated
or deployed, read [AGENT_README](docs/agent/README.md) ([中文](docs/agent/README_zh.md)) in full, then the one guide in
`docs/agent/` its [Pick the guide](docs/agent/README.md#pick-the-guide) table names for the goal, whole, before running
any of its commands; other files only where that guide links to them. Steps behind a stop are marked
**STOP (name)** there. The checks have tools (`tools/`, [AGENT_README's table](docs/agent/README.md#tools)): run them,
do not rewrite them. Changes to the code itself follow [CONTRIBUTING.md](.github/CONTRIBUTING.md).

## Decisions are the user's

Look facts up yourself; a running deployment describes itself at `GET /info` (`apexio-peraction serve core`'s port, control's
`health_port`): the checkpoint served, its conventions, the training data's instructions and ranges. These you propose,
with your evidence and a recommended answer, and ask, however obvious the answer looks: what a model trains on (signals,
cameras, episodes); how each field is read and mapped; what a client does to an action (each gripper's logic, designed
from the tasks' grasps in the data; the lead; the limits); which instruction a robot runs; converting a whole dataset,
training past the debug run, a full eval suite; whether and when the robot moves; overwriting or deleting the user's
files, exposing a port off loopback.

## Stops

| Stop | Guards |
|---|---|
| plan | everything beyond looking |
| fields | converting more than one or two sample episodes, writing an embodiment |
| mapping | every field mapping: an embodiment yaml and its `pretrain_slots`, a converter's field table, a client config (and what it does to an action: a gripper's logic, the lead), `control.layout`, an adapter's field order |
| task | putting an instruction into a client config or a request |
| long run | converting a whole dataset, training without `training.debug=true`, a full eval suite |
| publish | the first command that reaches the robot's actuators (`--hold`, `dry_run: false`, an `apply` that sends, a plugin's first command), the switch to parallel |
| first motion | the first run the policy drives, the first run of every new instruction, the switch to an external Cognition-Sys2 |
| destructive | overwriting or deleting the user's data, binding a port off loopback, killing a process you did not start |

What each stop shows: [The stops](docs/agent/README.md#the-stops).

## Phases

Every guide lists its phases at its top. Do one phase at a time, and end each in a phase report in the form of
[Phases and their reports](docs/agent/README.md#phases-and-their-reports): did, found, checks (each with its measured
value, or "not run"), assumed (each one a question), ask, next. The report is a stop: the next phase starts only after
the user says it is right.

## How to stop

1. Once the route is known, keep the guide's phases as a todo list, each with the stop it ends at.
2. A stop ends your turn: the phase report (or the evidence, your recommended answer and the question), and no tool
   call after it.
3. Only the user's answer passes a stop; record it in their words. The first request, silence, "go ahead", "just do
   it" or "you decide" passes none, and a yes passes only the stop it answered.
4. Before any command that writes, converts, trains, publishes or deletes, name the stop that guards it. Without a
   recorded answer for that stop, do not run it.
5. A user may waive a stop by name, after you said what it guards. The publish and first-motion stops are never waived
   ahead of time.
