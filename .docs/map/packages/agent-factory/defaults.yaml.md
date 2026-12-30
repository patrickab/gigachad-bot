# `packages/agent-factory/defaults.yaml`

Sets the default AI model of each tier, and the tier each factory agent role runs on.

The factory names models by tier (mini, small, big, huge) so that a role or a task asks for a strength instead of a product; the extra `cheap` entry runs no agent and serves gigachad's small one-shot chores. These values hold where a started task or wave or a repository's settings say nothing else. The comments also document the agent keys of the per-machine file.

Consumes:
- Model ids in the form `<provider>/<model>`

Provides:
- The base values over which a repository's settings resolve
- The tiers a wave's task may name for its coder, the last of the list being the default, also for a task outside a wave, which may name mini, small or big whatever is listed
- The reference of the per-machine `agents.yaml`, including its `engine` key

Invariants:
- `engine` is never set here, only in the per-machine file

Facts:
- Each agent key of the per-machine file replaces the value here whole; lists and maps are not merged
- A wave whose goal names no file or directory of the map runs its orchestrator on the huge tier, whatever tier is set here
- No role runs on mini here, but any caller of a scout may pick mini, small or big; the file's comment that only supervisor scouts and `tasks.start` tasks name mini is narrower than the code (`src/agents/scouts.ts`)

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
