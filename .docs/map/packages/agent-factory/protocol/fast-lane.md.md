# `packages/agent-factory/protocol/fast-lane.md`

Factory instructions for a fast-lane edit, which the factory commits and merges without the agent testing it.

Consumes:
- The map's index and overviews in the agent's first message

Provides:
- That the agent only makes the requested edit: the factory commits, rebases and merges it once the gates pass

Facts:
- Map pages a fast-lane change makes stale stay marked stale

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
