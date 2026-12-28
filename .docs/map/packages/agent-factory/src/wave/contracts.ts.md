# `packages/agent-factory/src/wave/contracts.ts`

Reads and changes the contracts a wave's tasks work by, and tells the affected coders and orchestrators of each change.

A contract is a set of agreed facts (or one document) in a plan's memory store that overrides the task text of the coders who reference it. This file puts contracts into a coder's first message, applies the factory's writes to them, and works out what changed so that running work does not continue on outdated text. Writes come from the contracts action, a wave's orchestrator or a plan's architect; the task runner also checks before each coder turn for edits made directly in the store.

Consumes:
- The plan's memory store: a contract is the directory run/contract/<name>/ of facts or the single document run/contract/<name>.md
- Documents are read straight from their file under the memory-store root, not through the document read memory-store exports
- Task records: a stamp (sha256 per fact) of each contract the task was given, plus the change notes waiting for its next turn
- The open waves' logs, for which waves list a contract and whether a wave is orchestrated (it has a goal)

Provides:
- The contracts part of a coder's first message: referenced facts in full, the wave's other contracts as read commands
- One write path for all authors: one store operation on one fact or document, creating a contract the store lacks
- The text of a contract for its writers, with the fact ids and document versions a later write names
- A contract event on every open wave of the plan that lists the changed contract; this event is what reaches the wave's orchestrator
- The check before a coder turn: returns waiting notes and direct store edits as a follow-up text, or null
- Validation of the contracts a new wave declares; core is put first when the store holds it, but a wave declared without contracts gets none
- The names of every contract in a store, the one listing the briefs and the graph of goals share
- The text form of the decisions in a wave's own contract, each under a key, and the reading of the decisions in force

Invariants:
- Every apply and every check runs under the one contracts lock in the factory home, so a change is announced once; a direct edit no check saw before the next apply on that contract is not announced, because the apply stamps the whole contract
- A whole-document write on an existing document must name the version (a hash) of its current text, checked under the lock, else it is refused: documents are replaced whole, so an outdated copy would drop another writer's changes
- Tasks of an orchestrated wave only get the new stamp silently, except the task whose own check found a direct edit, which gets the note: their orchestrator passes the change on; started tasks of a wave declared with tasks are told directly unless they are done or cancelled
- An orchestrator's own write never comes back to it as news: the event carries its wave as author
- The fact text rendered without ids and versions must stay byte-stable, since stamps hash it: a changed rendering reads as a changed contract on every task
- Contracts are ordered plan contracts first, then wave contracts, each by name, so the same contracts give the same prompt bytes for the prompt cache
- The task runner loads this module, so it imports only Bun, node: and plain plugin modules

State:
- Contract stamps and undelivered change notes live on the task records; the contract texts live in the memory store
- The lock file contracts.lock in the factory home; a waiter gives up after 30 seconds

Facts:
- A direct edit of the store has no known old text, so its note shows whole new facts instead of a line diff
- A change that only adds text reports no done tasks; a direct edit never counts as an addition
- A contract a task references but the store lacks is named as missing in the message instead of failing the launch; a contract the wave itself lists must exist
- A task's reference to a fact of a one-document contract gives the whole document; one to a fact the contract lacks names the facts it holds
- A contract that is one document accepts only a whole-document write; a fact operation on it is refused
- A whole-document write on a name with the prefix of a wave's own contract is refused: the wave's closing adds a fact there, which a document would not take
- Update and retire may omit the fact id only when the path holds exactly one fact
- Decisions and reasons may hold several lines: further lines are indented deeper than the entry marks, so they are not read as marks
- Decisions an earlier release wrote have no key and get d<n> by their place when read; equal texts without a key hold once
- Key marks of a decisions fact are read only when every entry has one and all differ, so an older release's decision starting with a bracket keeps it; a fact whose entries all start with different brackets reads them as keys
- A note a running task could not be sent is kept on its record for its next turn
- An orchestrator writing a contract its wave does not list makes the wave list it from then on; an architect's write adds it to no wave

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](../actions/actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](../actions/actions-graph.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](../plan/graph.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`waveContractName`](#interface-waveContractName) | function | ×5 | ×5 | The contract of the wave's own decisions and file ownership: `wave-` + its tag in the contract alphabet. | `packages/agent-factory/src/wave/contracts.ts:569-571` |
| [`readContract`](#interface-readContract) | function | ×4 | ×4 | The facts of the contract `name` (path -> text); an empty map when it does not exist, an error when it cannot be read. | `packages/agent-factory/src/wave/contracts.ts:149-170` |
| [`ContractChange`](#interface-ContractChange) | type | ×3 | ×4 | One changed part of a contract: a whole fact or document, or the lines of it that differ. | `packages/agent-factory/src/wave/contracts.ts:237-246` |
| [`contractNames`](#interface-contractNames) | function | ×3 | ×3 | The names of every contract of `store`. | `packages/agent-factory/src/wave/contracts.ts:113-116` |
| [`contractsByStability`](#interface-contractsByStability) | function | ×3 | ×3 | The plan's contracts by name, then the wave contracts by name: a wave's own contract changes during the wave, and name… | `packages/agent-factory/src/wave/contracts.ts:190-196` |
| [`CONTRACT_DIR`](#interface-CONTRACT_DIR) | constant | ×2 | ×2 |  | `packages/agent-factory/src/wave/contracts.ts:38` |
| [`contractCheck`](#interface-contractCheck) | function | ×2 | ×2 | The task runner's look before a coder turn of the task `taskId`: the follow-ups left on its record and one per contract… | `packages/agent-factory/src/wave/contracts.ts:400-431` |
| [`contractKind`](#interface-contractKind) | function | ×2 | ×2 | Whether the contract `name` is a directory of facts, one document, or does not exist (null). | `packages/agent-factory/src/wave/contracts.ts:119-122` |
| [`readWaveDecisions`](#interface-readWaveDecisions) | function | ×2 | ×2 | The `decisions` facts of the wave's own contract and the decisions in force they hold. | `packages/agent-factory/src/wave/contracts.ts:91-98` |
| [`writePlanContract`](#interface-writePlanContract) | function | ×2 | ×2 | The architect's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; no wave lists it. | `packages/agent-factory/src/wave/contracts.ts:582-584` |
| [`writeWaveContract`](#interface-writeWaveContract) | function | ×2 | ×3 | The orchestrator's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; the wave lists it… | `packages/agent-factory/src/wave/contracts.ts:574-579` |
| [`AppliedContract`](#interface-AppliedContract) | type | ×1 | ×1 | What `contracts.apply` answers: the changed parts, the fact an op added or edited or the document's new version, and… | `packages/agent-factory/src/wave/contracts.ts:436-447` |
| [`ContractFacts`](#interface-ContractFacts) | type | ×1 | ×2 | A contract's facts: path in the store -> text. | `packages/agent-factory/src/wave/contracts.ts:46` |
| [`DECISION_KEY`](#interface-DECISION_KEY) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/contracts.ts:55` |
| [`KeyedDecision`](#interface-KeyedDecision) | type | ×1 | ×3 | A decision as the wave's own contract stores it, under the key its orchestrator keeps for it. | `packages/agent-factory/src/wave/contracts.ts:52` |
| [`WaveDecision`](#interface-WaveDecision) | type | ×1 | ×3 | One decision of a wave's contract fact `decisions`, with the reason a later reader needs not to undo it. | `packages/agent-factory/src/wave/contracts.ts:49` |
| [`applyContract`](#interface-applyContract) | function | ×1 | ×1 | `contracts.apply`: one memory-store op on one fact of the contract `name` of the store `plan`, under the contracts… | `packages/agent-factory/src/wave/contracts.ts:528-546` |
| [`changesNote`](#interface-changesNote) | function | ×1 | ×1 | The changed parts, each with its old and new text, under `firstLine`. | `packages/agent-factory/src/wave/contracts.ts:253-260` |
| [`contractChanges`](#interface-contractChanges) | function | ×1 | ×1 | The parts that differ between `before` and `after`: whole facts added or gone, else runs of a line diff. | `packages/agent-factory/src/wave/contracts.ts:269-278` |
| [`contractNote`](#interface-contractNote) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/contracts.ts:248-250` |
| [`contractsForLaunch`](#interface-contractsForLaunch) | function | ×1 | ×1 | What a task's launch needs of its contracts: the prefix of its first message and a stamp per contract read. | `packages/agent-factory/src/wave/contracts.ts:220-234` |
| [`decisionsFactText`](#interface-decisionsFactText) | function | ×1 | ×1 | The text of a wave contract's `decisions` fact: `- [&lt;key>] &lt;decision>` then `  Why: &lt;reason>` per entry. | `packages/agent-factory/src/wave/contracts.ts:65-67` |
| [`decisionsOfFact`](#interface-decisionsOfFact) | function | ×1 | ×1 | The decision texts of a `decisions` fact, without their keys and reasons. | `packages/agent-factory/src/wave/contracts.ts:86-88` |
| [`onlyAdds`](#interface-onlyAdds) | function | ×1 | ×1 | Whether every change only adds text (a change whose old text is not known is no addition). | `packages/agent-factory/src/wave/contracts.ts:330-332` |
| [`stampOf`](#interface-stampOf) | function | ×1 | ×2 |  | `packages/agent-factory/src/wave/contracts.ts:181-184` |
| [`waveContracts`](#interface-waveContracts) | function | ×1 | ×1 | The contracts of a wave declared with `contracts` (undefined: none, nothing is read). `core` comes first when the store… | `packages/agent-factory/src/wave/contracts.ts:453-466` |
| [`withContractsLock`](#interface-withContractsLock) | function | ×1 | ×1 | Runs `act` holding the contracts lock (waits for another holder up to `LOCK_WAIT_MS`). | `packages/agent-factory/src/wave/contracts.ts:335-337` |
| [`WAVE_CONTRACT_PREFIX`](#interface-WAVE_CONTRACT_PREFIX) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/contracts.ts:39` |
| [`contractsPrefix`](#interface-contractsPrefix) | function | ×0 | ×0 | The contracts part of a coder's first message: the referenced facts in full, the wave's other contracts with their read… | `packages/agent-factory/src/wave/contracts.ts:199-217` |
| [`isContractName`](#interface-isContractName) | function | ×0 | ×0 |  | `packages/agent-factory/src/wave/contracts.ts:100-102` |
| [`reportContractChange`](#interface-reportContractChange) | function | ×0 | ×0 | Logs a changed contract on every open wave of `store` listing it. | `packages/agent-factory/src/wave/contracts.ts:349-393` |

<a id="interface-waveContractName"></a>

**`waveContractName`** · `packages/agent-factory/src/wave/contracts.ts:569-571` · function · ×5 files · ×5 uses

```ts
export function waveContractName(tag: string): string
```

The contract of the wave's own decisions and file ownership: `wave-` + its tag in the contract alphabet.

<a id="interface-readContract"></a>

**`readContract`** · `packages/agent-factory/src/wave/contracts.ts:149-170` · function · ×4 files · ×4 uses

```ts
export async function readContract(store: string, name: string, withIds = false): Promise<ContractFacts>
```

The facts of the contract `name` (path -> text); an empty map when it does not exist, an error when it cannot be read.

<a id="interface-ContractChange"></a>

**`ContractChange`** · `packages/agent-factory/src/wave/contracts.ts:237-246` · type · ×3 files · ×4 uses

```ts
export type ContractChange
```

One changed part of a contract: a whole fact or document, or the lines of it that differ.

<a id="interface-contractNames"></a>

**`contractNames`** · `packages/agent-factory/src/wave/contracts.ts:113-116` · function · ×3 files · ×3 uses

```ts
export async function contractNames(store: string): Promise<string[]>
```

The names of every contract of `store`.

<a id="interface-contractsByStability"></a>

**`contractsByStability`** · `packages/agent-factory/src/wave/contracts.ts:190-196` · function · ×3 files · ×3 uses

```ts
export function contractsByStability(names: readonly string[]): string[]
```

The plan's contracts by name, then the wave contracts by name: a wave's own contract changes during the wave, and
name order renders the same bytes for the same contracts (the prompt cache).

<a id="interface-CONTRACT_DIR"></a>

**`CONTRACT_DIR`** · `packages/agent-factory/src/wave/contracts.ts:38` · constant · ×2 files · ×2 uses

```ts
export const CONTRACT_DIR
```

<a id="interface-contractCheck"></a>

**`contractCheck`** · `packages/agent-factory/src/wave/contracts.ts:400-431` · function · ×2 files · ×2 uses

```ts
export async function contractCheck(taskId: string): Promise<string | null>
```

The task runner's look before a coder turn of the task `taskId`: the follow-ups left on its record and
one per contract whose stamp differs from the store's now (the facts that differ, their old text not known). Stores
the new stamps and clears the notes. Null when nothing changed or the task has no contracts.

<a id="interface-contractKind"></a>

**`contractKind`** · `packages/agent-factory/src/wave/contracts.ts:119-122` · function · ×2 files · ×2 uses

```ts
export async function contractKind(store: string, name: string): Promise<"facts" | "document" | null>
```

Whether the contract `name` is a directory of facts, one document, or does not exist (null).

<a id="interface-readWaveDecisions"></a>

**`readWaveDecisions`** · `packages/agent-factory/src/wave/contracts.ts:91-98` · function · ×2 files · ×2 uses

```ts
export async function readWaveDecisions(plan: string, tag: string)
```

The `decisions` facts of the wave's own contract and the decisions in force they hold.

<a id="interface-writePlanContract"></a>

**`writePlanContract`** · `packages/agent-factory/src/wave/contracts.ts:582-584` · function · ×2 files · ×2 uses

```ts
export async function writePlanContract(plan: string, name: string, op: unknown): Promise<AppliedContract>
```

The architect's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; no wave lists it.

<a id="interface-writeWaveContract"></a>

**`writeWaveContract`** · `packages/agent-factory/src/wave/contracts.ts:574-579` · function · ×2 files · ×3 uses

```ts
export async function writeWaveContract(waveId: string, plan: string, name: string, op: unknown): Promise<AppliedContract>
```

The orchestrator's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; the wave lists it from then on.

<a id="interface-AppliedContract"></a>

**`AppliedContract`** · `packages/agent-factory/src/wave/contracts.ts:436-447` · type · ×1 files · ×1 uses

```ts
export type AppliedContract
```

What `contracts.apply` answers: the changed parts, the fact an op added or edited or the document's new version, and who was told.

<a id="interface-ContractFacts"></a>

**`ContractFacts`** · `packages/agent-factory/src/wave/contracts.ts:46` · type · ×1 files · ×2 uses

```ts
export type ContractFacts
```

A contract's facts: path in the store -> text.

<a id="interface-DECISION_KEY"></a>

**`DECISION_KEY`** · `packages/agent-factory/src/wave/contracts.ts:55` · constant · ×1 files · ×1 uses

```ts
export const DECISION_KEY
```

<a id="interface-KeyedDecision"></a>

**`KeyedDecision`** · `packages/agent-factory/src/wave/contracts.ts:52` · type · ×1 files · ×3 uses

```ts
export type KeyedDecision
```

A decision as the wave's own contract stores it, under the key its orchestrator keeps for it.

<a id="interface-WaveDecision"></a>

**`WaveDecision`** · `packages/agent-factory/src/wave/contracts.ts:49` · type · ×1 files · ×3 uses

```ts
export type WaveDecision
```

One decision of a wave's contract fact `decisions`, with the reason a later reader needs not to undo it.

<a id="interface-applyContract"></a>

**`applyContract`** · `packages/agent-factory/src/wave/contracts.ts:528-546` · function · ×1 files · ×1 uses

```ts
export async function applyContract(plan: string, name: string, op: unknown, author: { by?: string; orchestrator?: string }): Promise<AppliedContract>
```

`contracts.apply`: one memory-store op on one fact of the contract `name` of the store `plan`, under the contracts
lock; a contract the store lacks is created. The waves listing it are told (`reportContractChange`).

<a id="interface-changesNote"></a>

**`changesNote`** · `packages/agent-factory/src/wave/contracts.ts:253-260` · function · ×1 files · ×1 uses

```ts
export function changesNote(firstLine: string, changes: readonly ContractChange[]): string
```

The changed parts, each with its old and new text, under `firstLine`.

<a id="interface-contractChanges"></a>

**`contractChanges`** · `packages/agent-factory/src/wave/contracts.ts:269-278` · function · ×1 files · ×1 uses

```ts
export function contractChanges(before: ContractFacts, after: ContractFacts): ContractChange[]
```

The parts that differ between `before` and `after`: whole facts added or gone, else runs of a line diff.

<a id="interface-contractNote"></a>

**`contractNote`** · `packages/agent-factory/src/wave/contracts.ts:248-250` · function · ×1 files · ×1 uses

```ts
export function contractNote(name: string, changes: readonly ContractChange[]): string
```

<a id="interface-contractsForLaunch"></a>

**`contractsForLaunch`** · `packages/agent-factory/src/wave/contracts.ts:220-234` · function · ×1 files · ×1 uses

```ts
export async function contractsForLaunch(store: string, names: readonly string[], refs: readonly ContractRef[]): Promise<{ prefix: string; stamps: Record<string, ContractStamp> }>
```

What a task's launch needs of its contracts: the prefix of its first message and a stamp per contract read.

<a id="interface-decisionsFactText"></a>

**`decisionsFactText`** · `packages/agent-factory/src/wave/contracts.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function decisionsFactText(entries: readonly KeyedDecision[]): string
```

The text of a wave contract's `decisions` fact: `- [<key>] <decision>` then `  Why: <reason>` per entry.

<a id="interface-decisionsOfFact"></a>

**`decisionsOfFact`** · `packages/agent-factory/src/wave/contracts.ts:86-88` · function · ×1 files · ×1 uses

```ts
export function decisionsOfFact(text: string): string[]
```

The decision texts of a `decisions` fact, without their keys and reasons.

<a id="interface-onlyAdds"></a>

**`onlyAdds`** · `packages/agent-factory/src/wave/contracts.ts:330-332` · function · ×1 files · ×1 uses

```ts
export function onlyAdds(changes: readonly ContractChange[]): boolean
```

Whether every change only adds text (a change whose old text is not known is no addition).

<a id="interface-stampOf"></a>

**`stampOf`** · `packages/agent-factory/src/wave/contracts.ts:181-184` · function · ×1 files · ×2 uses

```ts
export function stampOf(facts: ContractFacts): ContractStamp
```

<a id="interface-waveContracts"></a>

**`waveContracts`** · `packages/agent-factory/src/wave/contracts.ts:453-466` · function · ×1 files · ×1 uses

```ts
export async function waveContracts(plan: string | undefined, raw: string[] | undefined): Promise<string[] | undefined>
```

The contracts of a wave declared with `contracts` (undefined: none, nothing is read). `core` comes first when the store
holds it. Throws `invalid` for a bad name or no `plan`, `refused` for an unknown contract.

<a id="interface-withContractsLock"></a>

**`withContractsLock`** · `packages/agent-factory/src/wave/contracts.ts:335-337` · function · ×1 files · ×1 uses

```ts
export async function withContractsLock<T>(act: () => Promise<T>): Promise<T>
```

Runs `act` holding the contracts lock (waits for another holder up to `LOCK_WAIT_MS`).

<a id="interface-WAVE_CONTRACT_PREFIX"></a>

**`WAVE_CONTRACT_PREFIX`** · `packages/agent-factory/src/wave/contracts.ts:39` · constant · ×0 files · ×0 uses

```ts
export const WAVE_CONTRACT_PREFIX
```

<a id="interface-contractsPrefix"></a>

**`contractsPrefix`** · `packages/agent-factory/src/wave/contracts.ts:199-217` · function · ×0 files · ×0 uses

```ts
export function contractsPrefix(store: string, contracts: ReadonlyMap<string, ContractFacts>, refs: readonly ContractRef[]): string
```

The contracts part of a coder's first message: the referenced facts in full, the wave's other contracts with their read command.

<a id="interface-isContractName"></a>

**`isContractName`** · `packages/agent-factory/src/wave/contracts.ts:100-102` · function · ×0 files · ×0 uses

```ts
export function isContractName(name: string): boolean
```

<a id="interface-reportContractChange"></a>

**`reportContractChange`** · `packages/agent-factory/src/wave/contracts.ts:349-393` · function · ×0 files · ×0 uses

```ts
export async function reportContractChange(
  store: string,
  name: string,
  changes: ContractChange[],
  stamp: ContractStamp,
  author: { by?: string; orchestrator?: string },
  tell: (record: TaskRecord, state: string) => Promise<boolean>,
): Promise<{ notified: Listed[]; kept: Listed[]; done: Listed[]; orchestrators: ToldOrchestrator[] }>
```

Logs a changed contract on every open wave of `store` listing it.
- An orchestrated wave: its tasks' records get `stamp` silently, its orchestrator reads the event at its next turn
  (listed in `orchestrators` and poked when building, unless it wrote the change)
- A wave declared with tasks: `done` tasks are reported unless the change only adds, another started one not
  cancelled goes to `tell` (true: notified, false: kept)
