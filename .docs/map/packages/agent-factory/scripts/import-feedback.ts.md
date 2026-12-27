# `packages/agent-factory/scripts/import-feedback.ts`

One-time command that turns stored brainstorm feedback records into findings.

Consumes:
- Brainstorm feedback and plan records under the memory-store root
- Waves from the factory home, for the repository and plan a record belongs to

Provides:
- `--dry-run` and a real import that prints imported and skipped counts per repository

Invariants:
- No record is changed; `<brainstorm store>/<record id>` keeps a rerun from importing twice

Facts:
- It is run by hand: its name does not match the pattern a promotion runs

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/base/store.ts`](../src/base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../src/base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../src/plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../src/plan/feedback.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../src/plan/report-finding.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../src/wave/wave-store.ts.md)
