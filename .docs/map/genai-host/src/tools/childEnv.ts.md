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
| [`childEnv`](#interface-childEnv) | function | ×3 | ×6 | The allowlisted environment a child gets. Pi's own update check is off. | `genai-host/src/tools/childEnv.ts:41-50` |
| [`inUserScope`](#interface-inUserScope) | function | ×2 | ×2 | `command` in a systemd user scope of its own, so that a restart of genai-host's service leaves it running. The command… | `genai-host/src/tools/childEnv.ts:62-65` |
| [`canUseUserScope`](#interface-canUseUserScope) | function | ×1 | ×1 | Whether a command can get a systemd user scope: a preview's genai-host has no XDG_RUNTIME_DIR to reach the user manager. | `genai-host/src/tools/childEnv.ts:53-55` |

<a id="interface-childEnv"></a>

**`childEnv`** · `genai-host/src/tools/childEnv.ts:41-50` · function · ×3 files · ×6 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.

<a id="interface-inUserScope"></a>

**`inUserScope`** · `genai-host/src/tools/childEnv.ts:62-65` · function · ×2 files · ×2 uses

```ts
export function inUserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[]
```

`command` in a systemd user scope of its own, so that a restart of genai-host's service leaves it running. The command
as it is where none can be had (`canUseUserScope`), as `systemd-run` would fail there instead of running it; genai-host
then ends what it started at its own shutdown (server.ts).

<a id="interface-canUseUserScope"></a>

**`canUseUserScope`** · `genai-host/src/tools/childEnv.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function canUseUserScope(env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): boolean
```

Whether a command can get a systemd user scope: a preview's genai-host has no XDG_RUNTIME_DIR to reach the user manager.
