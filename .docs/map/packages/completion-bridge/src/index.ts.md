# `packages/completion-bridge/src/index.ts`

Main entry of completion-bridge: the engine-neutral contract and the router between the adapters.
Entry: Package entry `completion-bridge`: contract and routing

The package is the seam between genai-host and whatever runs its chat completions. The adapters and their shared test suite live behind entries of their own, so importing this one loads no engine.

Provides:
- The contract's types, the error class and the function that combines the adapters into one bridge

Invariants:
- No code of Pi or OMP is imported here; the exported router knows only the names `pi` and `omp` and which model ids go to OMP

## Directory

- [`packages/completion-bridge/src/`](../src.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](contract.ts.md)
- [`packages/completion-bridge/src/route.ts`](route.ts.md)

## Imported by

- [`packages/completion-bridge/src/conformance/index.ts`](conformance/index.ts.md)
- [`packages/completion-bridge/src/conformance/subject.ts`](conformance/subject.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Completer`](contract.ts.md#interface-Completer) | re-export | ×1 | ×1 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`Completion`](contract.ts.md#interface-Completion) | re-export | ×1 | ×1 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`CompletionChunk`](contract.ts.md#interface-CompletionChunk) | re-export | ×1 | ×8 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`CompletionError`](contract.ts.md#interface-CompletionError) | re-export | ×1 | ×1 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`CompletionMessage`](contract.ts.md#interface-CompletionMessage) | re-export | ×1 | ×3 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`CompletionRequest`](contract.ts.md#interface-CompletionRequest) | re-export | ×1 | ×3 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`CompletionTool`](contract.ts.md#interface-CompletionTool) | re-export | ×1 | ×1 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`StreamFailure`](contract.ts.md#interface-StreamFailure) | re-export | ×1 | ×2 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`ThinkingLevel`](contract.ts.md#interface-ThinkingLevel) | re-export | ×1 | ×1 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`TokenUsage`](contract.ts.md#interface-TokenUsage) | re-export | ×1 | ×1 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`ToolCall`](contract.ts.md#interface-ToolCall) | re-export | ×1 | ×3 | from packages/completion-bridge/src/contract.ts | `packages/completion-bridge/src/index.ts:4` |
| [`routeCompletions`](route.ts.md#interface-routeCompletions) | re-export | ×0 | ×0 | from packages/completion-bridge/src/route.ts | `packages/completion-bridge/src/index.ts:5` |

<a id="interface-Completer"></a>

**`Completer`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-Completer)

<a id="interface-Completion"></a>

**`Completion`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-Completion)

<a id="interface-CompletionChunk"></a>

**`CompletionChunk`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×8 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-CompletionChunk)

<a id="interface-CompletionError"></a>

**`CompletionError`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-CompletionError)

<a id="interface-CompletionMessage"></a>

**`CompletionMessage`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×3 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-CompletionMessage)

<a id="interface-CompletionRequest"></a>

**`CompletionRequest`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×3 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-CompletionRequest)

<a id="interface-CompletionTool"></a>

**`CompletionTool`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-CompletionTool)

<a id="interface-StreamFailure"></a>

**`StreamFailure`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-StreamFailure)

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-ThinkingLevel)

<a id="interface-TokenUsage"></a>

**`TokenUsage`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-TokenUsage)

<a id="interface-ToolCall"></a>

**`ToolCall`** · `packages/completion-bridge/src/index.ts:4` · re-export · ×1 files · ×3 uses

Defined in [`packages/completion-bridge/src/contract.ts`](contract.ts.md#interface-ToolCall)

<a id="interface-routeCompletions"></a>

**`routeCompletions`** · `packages/completion-bridge/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/route.ts`](route.ts.md#interface-routeCompletions)
