# `genai-host/src/tools/secrets.ts`

The agent tools that ask the user for a secret and list the secret names a role may use, never showing values.

An agent that needs a credential gets a handle or a name instead of the value. It passes that to the terminal tool, which sets the value as an environment variable of the started process.

Consumes:
- The host's secret store, which opens the request in the thread and knows each role's allowed names

Provides:
- A handle for a secret the user answered, and the names available to the role

Invariants:
- Neither tool ever returns a secret value

Facts:
- Requests work only in a gigachad thread; elsewhere the agent gets an error result, not a protocol error
- The request call blocks until the user answers or declines, or it times out
- A request that timed out is reported to the agent as declined: the host's answer does not tell the two apart

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`secretTools`](#interface-secretTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/secrets.ts:11` |

<a id="interface-secretTools"></a>

**`secretTools`** · `genai-host/src/tools/secrets.ts:11` · constant · ×1 files · ×1 uses

```ts
export const secretTools: ToolFactory
```
