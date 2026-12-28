# `packages/memory-store/ts/user_memory/index.ts`

Library entry of the user memory: the reads, edits, agent tools and prompt block other packages may import.
Entry: Library entry `memory-store/user-memory`

Published as `memory-store/user-memory`. User memory is the topic tree of lasting facts about the user that agents read and write.

Consumes:
- The modules beside it, whose public part it selects

Provides:
- The public API of the user memory, which genai-host imports

Invariants:
- package.json exports this file as TypeScript source; index.test.ts type-checks a consumer of it, so what that consumer uses must stay exported

Facts:
- The package's root entry does not reach user memory; it is available through this entry

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/user_memory/edit.ts`](edit.ts.md)
- [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditResult`](topics.ts.md#interface-EditResult) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:9` |
| [`Topic`](topics.ts.md#interface-Topic) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:10` |
| [`TopicEdit`](topics.ts.md#interface-TopicEdit) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:11` |
| [`TopicFact`](topics.ts.md#interface-TopicFact) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:12` |
| [`TopicNode`](topics.ts.md#interface-TopicNode) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:13` |
| [`USER_MEMORY_RULES`](prompt.ts.md#interface-USER_MEMORY_RULES) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/prompt.ts | `packages/memory-store/ts/user_memory/index.ts:3` |
| [`USER_MEMORY_TOOLS`](tools.ts.md#interface-USER_MEMORY_TOOLS) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:4` |
| [`UserMemoryError`](topics.ts.md#interface-UserMemoryError) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:8` |
| [`UserMemoryErrorCode`](topics.ts.md#interface-UserMemoryErrorCode) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:14` |
| [`UserMemoryOptions`](topics.ts.md#interface-UserMemoryOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:15` |
| [`UserMemoryToolContext`](tools.ts.md#interface-UserMemoryToolContext) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:4` |
| [`UserMemoryToolName`](tools.ts.md#interface-UserMemoryToolName) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:4` |
| [`callUserMemoryTool`](tools.ts.md#interface-callUserMemoryTool) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:4` |
| [`editTopics`](edit.ts.md#interface-editTopics) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/edit.ts | `packages/memory-store/ts/user_memory/index.ts:2` |
| [`readTopic`](topics.ts.md#interface-readTopic) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:6` |
| [`topicTree`](topics.ts.md#interface-topicTree) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:7` |
| [`userMemoryPromptBlock`](prompt.ts.md#interface-userMemoryPromptBlock) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/prompt.ts | `packages/memory-store/ts/user_memory/index.ts:3` |

<a id="interface-EditResult"></a>

**`EditResult`** · `packages/memory-store/ts/user_memory/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-EditResult)

<a id="interface-Topic"></a>

**`Topic`** · `packages/memory-store/ts/user_memory/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-Topic)

<a id="interface-TopicEdit"></a>

**`TopicEdit`** · `packages/memory-store/ts/user_memory/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-TopicEdit)

<a id="interface-TopicFact"></a>

**`TopicFact`** · `packages/memory-store/ts/user_memory/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-TopicFact)

<a id="interface-TopicNode"></a>

**`TopicNode`** · `packages/memory-store/ts/user_memory/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-TopicNode)

<a id="interface-USER_MEMORY_RULES"></a>

**`USER_MEMORY_RULES`** · `packages/memory-store/ts/user_memory/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md#interface-USER_MEMORY_RULES)

<a id="interface-USER_MEMORY_TOOLS"></a>

**`USER_MEMORY_TOOLS`** · `packages/memory-store/ts/user_memory/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-USER_MEMORY_TOOLS)

<a id="interface-UserMemoryError"></a>

**`UserMemoryError`** · `packages/memory-store/ts/user_memory/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryError)

<a id="interface-UserMemoryErrorCode"></a>

**`UserMemoryErrorCode`** · `packages/memory-store/ts/user_memory/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryErrorCode)

<a id="interface-UserMemoryOptions"></a>

**`UserMemoryOptions`** · `packages/memory-store/ts/user_memory/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryOptions)

<a id="interface-UserMemoryToolContext"></a>

**`UserMemoryToolContext`** · `packages/memory-store/ts/user_memory/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-UserMemoryToolContext)

<a id="interface-UserMemoryToolName"></a>

**`UserMemoryToolName`** · `packages/memory-store/ts/user_memory/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-UserMemoryToolName)

<a id="interface-callUserMemoryTool"></a>

**`callUserMemoryTool`** · `packages/memory-store/ts/user_memory/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-callUserMemoryTool)

<a id="interface-editTopics"></a>

**`editTopics`** · `packages/memory-store/ts/user_memory/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/edit.ts`](edit.ts.md#interface-editTopics)

<a id="interface-readTopic"></a>

**`readTopic`** · `packages/memory-store/ts/user_memory/index.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-readTopic)

<a id="interface-topicTree"></a>

**`topicTree`** · `packages/memory-store/ts/user_memory/index.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-topicTree)

<a id="interface-userMemoryPromptBlock"></a>

**`userMemoryPromptBlock`** · `packages/memory-store/ts/user_memory/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md#interface-userMemoryPromptBlock)
