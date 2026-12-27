# `factory/preview_findings.ts`

Writes made-up findings into a running preview so that its Findings panel can be judged on realistic entries.

Run through factory/preview.sh, both on demand and when a review preview starts.

Consumes:
- The exploration library of packages/memory-store
- PREVIEW_PYTHON, and the private helpers `_preview_at` and `_environment_of` of src/lib/previews/preview_plans.py
- The git history of factory/gates.sh, which needs two commits, for the outdated sample

Provides:
- Sample findings in the preview's memory store and copies of the files they name in its throwaway repository

Invariants:
- It writes only below the data folder of the preview the URL names
- Running it again replaces the reported log and the sample exploration

## Directory

- [`factory/`](../factory.md)

## Imports

- [`packages/memory-store/ts/exploration/index.ts`](../packages/memory-store/ts/exploration/index.ts.md)
