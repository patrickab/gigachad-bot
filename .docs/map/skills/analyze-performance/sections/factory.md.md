# `skills/analyze-performance/sections/factory.md`

Part of the performance skill on the factory's views, commands and waits.

Consumes:
- `child.factory` and factory request records, `perf.bench.factory_views` and the factory's `measure-looks.ts`

Provides:
- What to measure, the source files and dated baselines for the Plans view and task board

Facts:
- The measured factory is the installed release, not the worktree's code, unless the preview or script runs the latter
- The benchmark repeats what `factoryViews.ts` reads: change both
- The user rejected a long-running factory process in place of one process per call

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
