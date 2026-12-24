# `packages/agent-factory/src/pool/pi-slot-host-runner.ts`

Background process that keeps one Pi agent program warm in a work folder and runs one agent assignment at a time in it.
Entry: Host process of one pi-slot: `bun pi-slot-host-runner.ts <slot dir> <host lock>`

Starting Pi with all extensions takes seconds, so a reusable work folder (a pi-slot or a reading folder) gets a host process that keeps Pi running between agents, unless its agents run as threads of the Pi engine. A launch connects over a local socket and hands over role, prompt, session and model; the host switches the running Pi to them, streams its events back and measures what the launch uses.

Consumes:
- Two arguments: the slot folder and the path of the host's lock, which the starter already took
- The caller protocol and file layout defined in pi-slot-host.ts
- Pi's rpc mode: JSON lines on stdin and stdout, with `agent_start` and `agent_settled` marking a run and `agent_end` each stretch of work within it

Provides:
- One assignment per socket connection; a second connection is answered `busy`
- `host.json` with pid and code stamp, written only once the socket listens: callers wait for it as the ready sign
- An `end` line carrying how many messages were handled, so the caller can ignore an end that predates its latest message
- Usage readings of each assignment: one at each `agent_end`, one whenever the agent goes idle, the last when the assignment closes or the host stops

Invariants:
- Steps of a connection run strictly one after another: the assignment is applied before its messages, the close comes last
- On an error the assignment is closed before the caller hears of it, so its next connection is not busy
- The last reading is written before the host takes the next assignment or exits
- On stop the host first removes `host.json` and stops listening, then ends Pi, then removes the socket and the assignment file, and releases the lock last

State:
- In memory: the current connection, pending requests, whether a run is active and the latest assignment's measurement
- On disk in the host folder: the socket, `host.json`, the assignment file and Pi's session directory

Facts:
- A round rejected by its checks goes on into the next without `agent_settled`: only the reading at `agent_end` separates the CPU time of the two
- The 30 s bound on settling after an abort starts only once Pi answered the abort command; the request itself has no timeout
- When an assignment closes, a Pi that answers the abort but does not settle within 30 s (`FACTORY_PI_SETTLE_MS`) ends the whole host, and the next launch starts a fresh one; an abort the caller sends without closing has no such bound
- Agent values are removed from Pi's environment and reach the extensions through the assignment file, since one Pi serves many agents
- A command's run can start after Pi answered the command, so a run may be active while the host does not count as busy; such prompts are sent as follow-ups
- The host ends after 30 minutes without a connection, on SIGTERM, or when its Pi exits
- A missing session file is created with only its header, and an existing one is pointed at this slot's folder, before Pi switches to it

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../pi/agent-values.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](agent-usage.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](pi-slot-host.ts.md)
