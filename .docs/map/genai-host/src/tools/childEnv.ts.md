# `genai-host/src/tools/childEnv.ts`

Decides what processes started by genai-host inherit: an environment without secrets, and a systemd scope of their own.

Agents can run arbitrary commands in terminals and browsers, so their environment is filtered by allow-lists instead of copied from genai-host's own: a terminal command finds what an agent's shell finds, a browser finds less. The scope lets such a process survive a restart of genai-host's service; a browser's scope also limits its CPU.

Consumes:
- harness-bridge's allow-list of variables handed on to agents' shells, for commands
- genai-host's own environment
- systemd-run on PATH and XDG_RUNTIME_DIR
- The browser scope options of machine-settings

Provides:
- A command environment: the handed-on variables without genai-host's own settings, plus PI_SKIP_VERSION_CHECK=1
- A narrower browser environment: a fixed list of names plus the LC_ and XDG_ families
- A command wrapped in a systemd user scope, the browser one in the browsers' slice with a CPU quota

Invariants:
- Neither environment names a provider key, and from a handed-on family such as GIGACHAD_ a secret-like name is withheld from commands
- The browser list never holds DBUS_SESSION_BUS_ADDRESS, with which Chrome leaves its limited scope
- genai-host's address, backend and state settings stay out of the command environment, else a dev server started in a terminal takes them for its own

Facts:
- The two environments differ: commands get DBUS_SESSION_BUS_ADDRESS, DISPLAY, build-tool variables and GIGACHAD_* ones without a secret-like name, browsers none of these
- A new genai-host setting of its own has to be added to the excluded names, since the allow-list passes the GENAI_HOST_ and GIGACHAD_ families
- Without XDG_RUNTIME_DIR, as in a preview, systemd-run would fail instead of running the command, so the command stays without a scope and genai-host ends what it started at shutdown
- The scope of a process other than a browser sets no memory, CPU or task limit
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
| [`canUseUserScope`](#interface-canUseUserScope) | function | ×2 | ×2 |  | `genai-host/src/tools/childEnv.ts:64-66` |
| [`commandEnvironment`](#interface-commandEnvironment) | function | ×2 | ×7 | What a terminal process finds: the variables handed on to agents' shells, without genai-host's own settings. | `genai-host/src/tools/childEnv.ts:53-56` |
| [`browserEnvironment`](#interface-browserEnvironment) | function | ×1 | ×1 |  | `genai-host/src/tools/childEnv.ts:58-62` |
| [`inBrowserScope`](#interface-inBrowserScope) | function | ×1 | ×1 | As `inUserScope`, in the slice of all agents' browsers and with the CPU limit of one browser. | `genai-host/src/tools/childEnv.ts:75-78` |
| [`inUserScope`](#interface-inUserScope) | function | ×1 | ×1 | `command` in a systemd user scope, so that it survives a restart of genai-host; unchanged where no scope can be had. | `genai-host/src/tools/childEnv.ts:69-72` |

<a id="interface-canUseUserScope"></a>

**`canUseUserScope`** · `genai-host/src/tools/childEnv.ts:64-66` · function · ×2 files · ×2 uses

```ts
export function canUseUserScope(env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): boolean
```

<a id="interface-commandEnvironment"></a>

**`commandEnvironment`** · `genai-host/src/tools/childEnv.ts:53-56` · function · ×2 files · ×7 uses

```ts
export function commandEnvironment(env: Environment = process.env): Environment
```

What a terminal process finds: the variables handed on to agents' shells, without genai-host's own settings.

<a id="interface-browserEnvironment"></a>

**`browserEnvironment`** · `genai-host/src/tools/childEnv.ts:58-62` · function · ×1 files · ×1 uses

```ts
export function browserEnvironment(env: Environment = process.env): Environment
```

<a id="interface-inBrowserScope"></a>

**`inBrowserScope`** · `genai-host/src/tools/childEnv.ts:75-78` · function · ×1 files · ×1 uses

```ts
export function inBrowserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[]
```

As `inUserScope`, in the slice of all agents' browsers and with the CPU limit of one browser.

<a id="interface-inUserScope"></a>

**`inUserScope`** · `genai-host/src/tools/childEnv.ts:69-72` · function · ×1 files · ×1 uses

```ts
export function inUserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[]
```

`command` in a systemd user scope, so that it survives a restart of genai-host; unchanged where no scope can be had.
