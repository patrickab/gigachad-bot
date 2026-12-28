# `genai-host/src/tools/childEnv.ts`

Decides what processes started by genai-host inherit: an environment without secrets, and a systemd scope of their own.

Agents can run arbitrary commands in terminals and browsers, so their environment is built from a list of allowed names instead of a copy of genai-host's own. The scope lets such a process survive a restart of genai-host's service; a browser's scope also limits its CPU.

Consumes:
- genai-host's own environment and extra names the caller allows
- systemd-run on PATH and XDG_RUNTIME_DIR
- The browser scope options of machine-settings

Provides:
- An environment with only allowed names, plus the LC_ and XDG_ families
- A command wrapped in a systemd user scope, the browser one in the browsers' slice with a CPU quota

Invariants:
- Provider keys and backend secrets are never on the list, nor DBUS_SESSION_BUS_ADDRESS, with which Chrome leaves its limited scope

Facts:
- Without XDG_RUNTIME_DIR, as in a preview, systemd-run would fail instead of running the command, so the command stays without a scope and genai-host ends what it started at shutdown
- GIGACHAD_* variables are not passed on: a child that needs one must get it as an argument or an extra name
- The scope of a process other than a browser sets no memory, CPU or task limit
- Pi's update check is switched off for the child
- The proxy variables are passed on as they are, including any credentials in their URLs

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`childEnv`](#interface-childEnv) | function | ×3 | ×8 |  | `genai-host/src/tools/childEnv.ts:35-44` |
| [`canUseUserScope`](#interface-canUseUserScope) | function | ×2 | ×2 |  | `genai-host/src/tools/childEnv.ts:46-48` |
| [`inBrowserScope`](#interface-inBrowserScope) | function | ×1 | ×1 | As `inUserScope`, in the slice of all agents' browsers and with the CPU limit of one browser. | `genai-host/src/tools/childEnv.ts:57-60` |
| [`inUserScope`](#interface-inUserScope) | function | ×1 | ×1 | `command` in a systemd user scope, so that it survives a restart of genai-host; unchanged where no scope can be had. | `genai-host/src/tools/childEnv.ts:51-54` |

<a id="interface-childEnv"></a>

**`childEnv`** · `genai-host/src/tools/childEnv.ts:35-44` · function · ×3 files · ×8 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

<a id="interface-canUseUserScope"></a>

**`canUseUserScope`** · `genai-host/src/tools/childEnv.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function canUseUserScope(env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): boolean
```

<a id="interface-inBrowserScope"></a>

**`inBrowserScope`** · `genai-host/src/tools/childEnv.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function inBrowserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[]
```

As `inUserScope`, in the slice of all agents' browsers and with the CPU limit of one browser.

<a id="interface-inUserScope"></a>

**`inUserScope`** · `genai-host/src/tools/childEnv.ts:51-54` · function · ×1 files · ×1 uses

```ts
export function inUserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[]
```

`command` in a systemd user scope, so that it survives a restart of genai-host; unchanged where no scope can be had.
