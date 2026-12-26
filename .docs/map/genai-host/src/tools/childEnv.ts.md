# `genai-host/src/tools/childEnv.ts`

Decides what processes started by genai-host inherit: an environment without secrets, and a systemd scope of their own.

Agents can run arbitrary commands in terminals and browsers. Their environment is therefore built from a list of allowed names instead of a copy of genai-host's own, which holds provider keys and backend secrets. The scope lets such a process survive a restart of genai-host's service; a browser's scope also limits its CPU and lets the agent factory count it against the machine's cores.

Consumes:
- genai-host's own environment and extra names the caller allows
- systemd-run on PATH and XDG_RUNTIME_DIR, to give a command a user scope

Provides:
- An environment with only allowed names, plus the LC_ and XDG_ families
- A command wrapped in a systemd user scope, or unchanged where no user manager can be reached
- The same for an agent-browser command, in the slice factory-browsers.slice with a CPU quota of 2 cores and its arguments passed on unchanged

Invariants:
- Provider keys and backend secrets are never on the list
- The browser scope's options match those the agent factory uses: genai-host imports no factory code, so they are written out here

Facts:
- Without --expand-environment=no systemd-run expands ${NAME} and $$ in a command's arguments; only the browser scope sets it, the scope of other processes does not
- GIGACHAD_* variables are not passed on: a child that needs one must get it as an argument or an extra name
- Without a scope, genai-host ends what it started at its own shutdown, and a browser is neither limited nor counted
- The scope of any process other than a browser sets no memory, CPU or task limit and lies outside the browser slice
- Pi's update check is always switched off for the child
- The proxy variables are passed on as they are, including any credentials in their URLs

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`childEnv`](#interface-childEnv) | function | ×3 | ×8 | The allowlisted environment a child gets. Pi's own update check is off. | `genai-host/src/tools/childEnv.ts:41-50` |
| [`canUseUserScope`](#interface-canUseUserScope) | function | ×1 | ×1 | Whether a command can get a systemd user scope: a preview's genai-host has no XDG_RUNTIME_DIR to reach the user manager. | `genai-host/src/tools/childEnv.ts:53-55` |
| [`inBrowserScope`](#interface-inBrowserScope) | function | ×1 | ×1 | An agent-browser `command` in a user scope as `inUserScope`, limited to 2 cores in the browser slice. | `genai-host/src/tools/childEnv.ts:75-78` |
| [`inUserScope`](#interface-inUserScope) | function | ×1 | ×1 | `command` in a systemd user scope of its own, so that a restart of genai-host's service leaves it running. The command… | `genai-host/src/tools/childEnv.ts:62-65` |

<a id="interface-childEnv"></a>

**`childEnv`** · `genai-host/src/tools/childEnv.ts:41-50` · function · ×3 files · ×8 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.

<a id="interface-canUseUserScope"></a>

**`canUseUserScope`** · `genai-host/src/tools/childEnv.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function canUseUserScope(env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): boolean
```

Whether a command can get a systemd user scope: a preview's genai-host has no XDG_RUNTIME_DIR to reach the user manager.

<a id="interface-inBrowserScope"></a>

**`inBrowserScope`** · `genai-host/src/tools/childEnv.ts:75-78` · function · ×1 files · ×1 uses

```ts
export function inBrowserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[]
```

An agent-browser `command` in a user scope as `inUserScope`, limited to 2 cores in the browser slice.

<a id="interface-inUserScope"></a>

**`inUserScope`** · `genai-host/src/tools/childEnv.ts:62-65` · function · ×1 files · ×1 uses

```ts
export function inUserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[]
```

`command` in a systemd user scope of its own, so that a restart of genai-host's service leaves it running. The command
as it is where none can be had (`canUseUserScope`), as `systemd-run` would fail there instead of running it; genai-host
then ends what it started at its own shutdown (host.ts).
