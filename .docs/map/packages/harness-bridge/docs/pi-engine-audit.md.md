# `packages/harness-bridge/docs/pi-engine-audit.md`

Audit of the Pi engine against Pi 1.11.0: why it runs Pi as child processes and which Pi behaviour it relies on.

Records why harness-bridge keeps its own service, event log, writer lock and session file reader instead of using Pi's libraries, with measurements and a verdict per file. Read it before replacing part of the engine with a Pi feature, or before moving to a newer Pi version.

Consumes:
- Pi's source at tag `v1.11.0`, cited by file and line
- The engine's files under `src/pi` as they were before and after the audited changes

Provides:
- The reasons against Pi's `SessionManager`, `RpcClient`, in-process SDK and a package dependency on Pi
- The list of undocumented Pi behaviours to check again at every Pi upgrade
- The findings where the external API is still shaped by one harness, and the questions left to the owner

Invariants:
- Nothing may wait on a turn's result inside a live session's event order: the turn's end runs there and would deadlock

Facts:
- It is a snapshot: line counts and cited line numbers hold for the audited state, and some engine line numbers are from before the changes
- Its table per file has no row for `moveSession`, which the README describes as part of the engine
- Its rule that the engine never rewrites a session file does not hold for `moveSession`, which the README says rewrites the header's `cwd`
- Changing the catalogue's index version makes an existing installation read all its session files again once
- The rule that extension commands run before a prompt is answered, and that a file's last entry is the active one, come from Pi's source only, not from its docs

## Directory

- [`packages/harness-bridge/docs/`](../docs.md)
