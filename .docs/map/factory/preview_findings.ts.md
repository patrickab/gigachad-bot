# `factory/preview_findings.ts`

Writes made-up findings into a running preview so that its findings overview can be judged on realistic entries.
Entry: factory/preview.sh findings <preview url>

Findings are problems agents record about a repository. The script is run through `factory/preview.sh findings <preview url>`, on demand or when a review preview starts, and starts no agent: what an explainer would have said is made up here.

Consumes:
- The exploration library of packages/memory-store
- PREVIEW_PYTHON, and FedFolders, `_preview_at` and `_environment_of` of src/lib/previews/preview_plans.py to find the preview's memory store and throwaway repository
- The git history of factory/gates.sh, which needs two commits, for the outdated sample

Provides:
- Sample findings of every state (open, explained, failed, closed, resolved, outdated) in the preview's memory store
- Copies of the files the samples name in the throwaway repository of the preview's threads, so that they open

Invariants:
- It writes only below the data folder of the preview the URL names and refuses any other target before writing
- Running it again replaces the reported log and the sample exploration, changes made to them in the preview included

Facts:
- Every file a sample names as evidence is copied from this checkout: a renamed or removed one makes the copy fail after the findings were written
- The files are copied only when the throwaway repository exists, and feeding the preview with plans makes it anew: feed the findings after the plans

## Directory

- [`factory/`](../factory.md)

## Imports

- [`packages/memory-store/ts/exploration/index.ts`](../packages/memory-store/ts/exploration/index.ts.md)
