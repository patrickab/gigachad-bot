# `packages/harness-bridge/docs`

Background reading on harness-bridge's Pi engine: why it is built as it is and which Pi behaviour it depends on.

The engine runs the Pi coding agent as child processes and keeps its own service, event log and session file reader instead of using Pi's session manager, RPC client or SDK. The audit here gives the measurements and reasons for that, so nobody replaces a part with a Pi feature that was already ruled out. It also lists the undocumented Pi behaviours to check again at every Pi upgrade. It is a snapshot against Pi 1.11.0: cited line numbers and counts hold for the audited state only.

## Parent

- [`packages/harness-bridge/`](../harness-bridge.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`pi-engine-audit.md`](docs/pi-engine-audit.md.md) | Audit of the Pi engine against Pi 1.11.0: why it runs Pi as child processes and which Pi behaviour it relies on. |
