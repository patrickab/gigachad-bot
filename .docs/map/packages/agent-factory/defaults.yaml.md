# `packages/agent-factory/defaults.yaml`

Sets the default AI model of each tier, and the tier each factory agent role runs on.

The factory names models by tier (mini, small, big, huge) so that a role or a task asks for a strength instead of a product. These values hold wherever neither the overrides of a started task or wave, a repository's settings nor the machine's own agent configuration says otherwise. The comments also document the keys that only the per-machine file may set.

Consumes:
- Model ids in the form `<provider>/<model>`

Provides:
- The base values over which a repository's settings resolve
- The tiers a wave's task may name for its coder, the last of the list being the default, also for a task outside a wave, which may name mini, small or big whatever is listed
- The reference of the per-machine `agents.yaml`, including its engine and harness keys

Invariants:
- `engine` and `harnesses` are never set here, only in the per-machine file

Facts:
- Each key of the per-machine file replaces the value here whole; lists and maps are not merged
- A wave whose goal names no file or directory of the map runs its orchestrator on the huge tier, whatever tier is set here
- The mini tier belongs to no role: only a supervisor's scouts and directly started tasks can name it

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
