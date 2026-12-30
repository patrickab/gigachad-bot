# `packages/agent-factory/protocol/map.md`

Tells factory agents how far to trust the repository map and that they load more of it as they need.

Consumes:
- The repository map and the `map_read` tool

Provides:
- That the code is read before it is changed, judged or a decision rests on it
- That current overviews and header comments serve to find the way and rule things out, while stale or unmarked ones and rules without a source are checked
- That the views an agent starts with are a beginning: it loads what else it judges it needs, and its role's advice on which views is no rule

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
