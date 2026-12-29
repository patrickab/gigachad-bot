# `packages/agent-factory/protocol/asking.md`

Factory rules for agents on when and how to ask for a decision instead of settling it themselves.

Consumes:
- The `intercom` pool with a member marked `[above you]`

Provides:
- Which decisions are asked: those the owner would notice, that are hard to undo, that recorded decisions do not cover, or that touch security
- The structured form of a question in `data.ask` with options, one recommended, and a `default` the asker goes on with

Facts:
- A decision is asked of the member above only, never of the owner
- Everything else is decided within the brief and recorded in the hand-over with the rejected alternative

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
