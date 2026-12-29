# `packages/memory-store/ts/plugin-kit.ts`

The only door through which the repository map, user memory, changelog and exploration may use the memory-store core.

These four plugins are built on the core but are kept apart from it. One import surface shows exactly what they depend on: the public library plus a few internal helpers that are not offered to other packages.

Provides:
- The library's public surface, for the plugins
- The store's path helpers and the core's checks for a plain object and a missing-file error
- The reading of an agent's answer by its contract, and the request lines that ask for it as a JSON block

Invariants:
- A plugin's source imports the core only through this file; `plugin-kit.test.ts` fails on a relative import that goes around it, but does not check the plugins' own test files
- A name is added only when a plugin needs it

Facts:
- It is not a package export, so other packages cannot import it

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imports

- [`packages/memory-store/ts/agent-answers.ts`](agent-answers.ts.md)
- [`packages/memory-store/ts/index.ts`](index.ts.md)
- [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md)
- [`packages/memory-store/ts/util.ts`](util.ts.md)

## Imported by

- [`packages/memory-store/ts/changelog/index.ts`](changelog/index.ts.md)
- [`packages/memory-store/ts/exploration/cli.ts`](exploration/cli.ts.md)
- [`packages/memory-store/ts/exploration/explainer.ts`](exploration/explainer.ts.md)
- [`packages/memory-store/ts/exploration/index.ts`](exploration/index.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](exploration/panel.ts.md)
- [`packages/memory-store/ts/exploration/records.ts`](exploration/records.ts.md)
- [`packages/memory-store/ts/exploration/report-tool.ts`](exploration/report-tool.ts.md)
- [`packages/memory-store/ts/exploration/reported.ts`](exploration/reported.ts.md)
- [`packages/memory-store/ts/repo_map/affected-tests.ts`](repo_map/affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](repo_map/analysis/cache.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](repo_map/analysis/grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`](repo_map/analysis/languages/typescript.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](repo_map/checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/checks/verdicts.ts`](repo_map/checks/verdicts.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](repo_map/explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](repo_map/explore/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](repo_map/explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](repo_map/explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/file-reads.ts`](repo_map/file-reads.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](repo_map/notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](repo_map/notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](repo_map/notes/versions.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](repo_map/pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](repo_map/render/render.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/job-log.ts`](repo_map/scouting/job-log.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](repo_map/store.ts.md)
- [`packages/memory-store/ts/repo_map/test-setups.ts`](repo_map/test-setups.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](repo_map/views/render.ts.md)
- [`packages/memory-store/ts/user_memory/edit.ts`](user_memory/edit.ts.md)
- [`packages/memory-store/ts/user_memory/lines.ts`](user_memory/lines.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](user_memory/tools.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](user_memory/topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isRecord`](util.ts.md#interface-isRecord) | re-export | ×12 | ×19 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/plugin-kit.ts:8` |
| [`MemoryStoreError`](util.ts.md#interface-MemoryStoreError) | re-export | ×11 | ×29 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`Log`](log/records.ts.md#interface-Log) | re-export | ×7 | ×18 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`record`](log/records.ts.md#interface-record) | re-export | ×7 | ×9 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`AgentAnswer`](agent-answers.ts.md#interface-AgentAnswer) | re-export | ×6 | ×5 | from packages/memory-store/ts/agent-answers.ts | `packages/memory-store/ts/plugin-kit.ts:6` |
| [`ifMissing`](util.ts.md#interface-ifMissing) | re-export | ×6 | ×9 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`line`](log/records.ts.md#interface-line) | re-export | ×6 | ×32 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`Action`](log/records.ts.md#interface-Action) | re-export | ×5 | ×7 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`Item`](log/records.ts.md#interface-Item) | re-export | ×5 | ×9 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`text`](log/records.ts.md#interface-text) | re-export | ×5 | ×13 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`createMemoryStore`](store/write.ts.md#interface-createMemoryStore) | re-export | ×4 | ×4 | from packages/memory-store/ts/store/write.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`json`](log/records.ts.md#interface-json) | re-export | ×4 | ×9 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`readAnswer`](agent-answers.ts.md#interface-readAnswer) | re-export | ×4 | ×4 | from packages/memory-store/ts/agent-answers.ts | `packages/memory-store/ts/plugin-kit.ts:6` |
| [`resolveRoot`](store/paths.ts.md#interface-resolveRoot) | re-export | ×4 | ×6 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:7` |
| [`splitPath`](store/paths.ts.md#interface-splitPath) | re-export | ×4 | ×4 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:7` |
| [`Change`](log/records.ts.md#interface-Change) | re-export | ×3 | ×4 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`Field`](log/records.ts.md#interface-Field) | re-export | ×3 | ×8 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`StoreOptions`](store/paths.ts.md#interface-StoreOptions) | re-export | ×3 | ×31 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`isMemoryStore`](store/paths.ts.md#interface-isMemoryStore) | re-export | ×3 | ×3 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:7` |
| [`TreeNode`](render/tree.ts.md#interface-TreeNode) | re-export | ×2 | ×3 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`insideRoot`](store/paths.ts.md#interface-insideRoot) | re-export | ×2 | ×2 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:7` |
| [`isMissingFileError`](util.ts.md#interface-isMissingFileError) | re-export | ×2 | ×2 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/plugin-kit.ts:8` |
| [`lines`](log/records.ts.md#interface-lines) | re-export | ×2 | ×6 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`renderTree`](render/tree.ts.md#interface-renderTree) | re-export | ×2 | ×2 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`writeAtomic`](util.ts.md#interface-writeAtomic) | re-export | ×2 | ×2 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`LOCKS_DIR`](store/paths.ts.md#interface-LOCKS_DIR) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:7` |
| [`LogView`](log/records.ts.md#interface-LogView) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`RecordType`](log/records.ts.md#interface-RecordType) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`RecordWrite`](log/records.ts.md#interface-RecordWrite) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`SyncResult`](render/sync.ts.md#interface-SyncResult) | re-export | ×1 | ×1 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`choice`](log/records.ts.md#interface-choice) | re-export | ×1 | ×6 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`defaultRoot`](store/paths.ts.md#interface-defaultRoot) | re-export | ×1 | ×2 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`isBusy`](util.ts.md#interface-isBusy) | re-export | ×1 | ×1 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`itemId`](log/records.ts.md#interface-itemId) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`jsonBlockRules`](agent-answers.ts.md#interface-jsonBlockRules) | re-export | ×1 | ×1 | from packages/memory-store/ts/agent-answers.ts | `packages/memory-store/ts/plugin-kit.ts:6` |
| [`nextIdNumber`](log/records.ts.md#interface-nextIdNumber) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`schema`](log/records.ts.md#interface-schema) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`shown`](store/paths.ts.md#interface-shown) | re-export | ×1 | ×10 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/plugin-kit.ts:7` |
| [`syncPages`](render/sync.ts.md#interface-syncPages) | re-export | ×1 | ×1 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/plugin-kit.ts:5` |
| [`withLock`](lock.ts.md#interface-withLock) | re-export | ×1 | ×1 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/plugin-kit.ts:5` |

<a id="interface-isRecord"></a>

**`isRecord`** · `packages/memory-store/ts/plugin-kit.ts:8` · re-export · ×12 files · ×19 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-isRecord)

<a id="interface-MemoryStoreError"></a>

**`MemoryStoreError`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×11 files · ×29 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-MemoryStoreError)

<a id="interface-Log"></a>

**`Log`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×7 files · ×18 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Log)

<a id="interface-record"></a>

**`record`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×7 files · ×9 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-record)

<a id="interface-AgentAnswer"></a>

**`AgentAnswer`** · `packages/memory-store/ts/plugin-kit.ts:6` · re-export · ×6 files · ×5 uses

Defined in [`packages/memory-store/ts/agent-answers.ts`](agent-answers.ts.md#interface-AgentAnswer)

<a id="interface-ifMissing"></a>

**`ifMissing`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×6 files · ×9 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-ifMissing)

<a id="interface-line"></a>

**`line`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×6 files · ×32 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-line)

<a id="interface-Action"></a>

**`Action`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×5 files · ×7 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Action)

<a id="interface-Item"></a>

**`Item`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×5 files · ×9 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Item)

<a id="interface-text"></a>

**`text`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×5 files · ×13 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-text)

<a id="interface-createMemoryStore"></a>

**`createMemoryStore`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×4 files · ×4 uses

Defined in [`packages/memory-store/ts/store/write.ts`](store/write.ts.md#interface-createMemoryStore)

<a id="interface-json"></a>

**`json`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×4 files · ×9 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-json)

<a id="interface-readAnswer"></a>

**`readAnswer`** · `packages/memory-store/ts/plugin-kit.ts:6` · re-export · ×4 files · ×4 uses

Defined in [`packages/memory-store/ts/agent-answers.ts`](agent-answers.ts.md#interface-readAnswer)

<a id="interface-resolveRoot"></a>

**`resolveRoot`** · `packages/memory-store/ts/plugin-kit.ts:7` · re-export · ×4 files · ×6 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-resolveRoot)

<a id="interface-splitPath"></a>

**`splitPath`** · `packages/memory-store/ts/plugin-kit.ts:7` · re-export · ×4 files · ×4 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-splitPath)

<a id="interface-Change"></a>

**`Change`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×3 files · ×4 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Change)

<a id="interface-Field"></a>

**`Field`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×3 files · ×8 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Field)

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×3 files · ×31 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-StoreOptions)

<a id="interface-isMemoryStore"></a>

**`isMemoryStore`** · `packages/memory-store/ts/plugin-kit.ts:7` · re-export · ×3 files · ×3 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-isMemoryStore)

<a id="interface-TreeNode"></a>

**`TreeNode`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-TreeNode)

<a id="interface-insideRoot"></a>

**`insideRoot`** · `packages/memory-store/ts/plugin-kit.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-insideRoot)

<a id="interface-isMissingFileError"></a>

**`isMissingFileError`** · `packages/memory-store/ts/plugin-kit.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-isMissingFileError)

<a id="interface-lines"></a>

**`lines`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×2 files · ×6 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-lines)

<a id="interface-renderTree"></a>

**`renderTree`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-renderTree)

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-writeAtomic)

<a id="interface-LOCKS_DIR"></a>

**`LOCKS_DIR`** · `packages/memory-store/ts/plugin-kit.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-LOCKS_DIR)

<a id="interface-LogView"></a>

**`LogView`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-LogView)

<a id="interface-RecordType"></a>

**`RecordType`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-RecordType)

<a id="interface-RecordWrite"></a>

**`RecordWrite`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-RecordWrite)

<a id="interface-SyncResult"></a>

**`SyncResult`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-SyncResult)

<a id="interface-choice"></a>

**`choice`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×6 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-choice)

<a id="interface-defaultRoot"></a>

**`defaultRoot`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-defaultRoot)

<a id="interface-isBusy"></a>

**`isBusy`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-isBusy)

<a id="interface-itemId"></a>

**`itemId`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-itemId)

<a id="interface-jsonBlockRules"></a>

**`jsonBlockRules`** · `packages/memory-store/ts/plugin-kit.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/agent-answers.ts`](agent-answers.ts.md#interface-jsonBlockRules)

<a id="interface-nextIdNumber"></a>

**`nextIdNumber`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-nextIdNumber)

<a id="interface-schema"></a>

**`schema`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-schema)

<a id="interface-shown"></a>

**`shown`** · `packages/memory-store/ts/plugin-kit.ts:7` · re-export · ×1 files · ×10 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-shown)

<a id="interface-syncPages"></a>

**`syncPages`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-syncPages)

<a id="interface-withLock"></a>

**`withLock`** · `packages/memory-store/ts/plugin-kit.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-withLock)
