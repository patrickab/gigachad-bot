# `genai-host/src/tools/childEnv.ts`

Decides which environment variables processes started by genai-host may inherit, keeping tokens and API keys out.

Agents can run arbitrary commands in terminals and browsers. Their environment is therefore built from a list of allowed names instead of a copy of genai-host's own, which holds provider keys and backend secrets.

Consumes:
- genai-host's own environment and extra names the caller allows

Provides:
- An environment with only allowed names, plus the LC_ and XDG_ families

Invariants:
- Provider keys and backend secrets are never on the list

Facts:
- GIGACHAD_* variables are not passed on: a child that needs one must get it as an argument or an extra name
- Pi's update check is always switched off for the child
- The proxy variables are passed on as they are, including any credentials in their URLs

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`childEnv`](#interface-childEnv) | function | ×3 | ×5 | The allowlisted environment a child gets. Pi's own update check is off. | `genai-host/src/tools/childEnv.ts:40-49` |

<a id="interface-childEnv"></a>

**`childEnv`** · `genai-host/src/tools/childEnv.ts:40-49` · function · ×3 files · ×5 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.
