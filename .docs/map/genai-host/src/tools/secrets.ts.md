# `genai-host/src/tools/secrets.ts`

The agent tools that ask the user for a secret and list the secret names a role may use, never showing values.

An agent that needs a credential gets a handle or a name instead of the value. It passes that to the terminal tool, which gives the started process the value as an environment variable. Both tools are part of gigachad's MCP tool server, the set of tools the host offers to agents.

Consumes:
- The host's secrets dependency: it puts the request to the user of the calling session and knows which names a role is allowed
- The terminal tool's `start` accepting handles and names in `secrets` as {ENV_VAR: handle or name}: the texts shown to the agent promise this

Provides:
- A handle for a secret the user provided
- The allow-listed secret names of the calling role, or a plain message (not an error) when there are none

Invariants:
- Neither tool ever returns a secret value, only a handle or names

Facts:
- The uppercase environment-variable pattern declared at the top is used nowhere in the file: any non-empty string passes as a secret name
- Every exception from the secret request is reported as 'not available in this session', whatever its cause; only the appended reason tells them apart
- A failed or declined request is an error result the agent can read, not a protocol error
- A failure while listing the allowed names is not caught here, unlike one while requesting a secret
- The request call waits for the user's answer and hands the call's abort signal on to the secrets dependency

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`secretTools`](#interface-secretTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/secrets.ts:9` |

<a id="interface-secretTools"></a>

**`secretTools`** · `genai-host/src/tools/secrets.ts:9` · constant · ×1 files · ×1 uses

```ts
export const secretTools: ToolFactory
```
