# `packages/harness-bridge/src/pi/launch.ts`

Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources.

A session with an agent definition must run with exactly that definition and nothing from the user's own Pi setup but the login, model files and managed binaries, while a session started in a terminal must keep loading what a terminal Pi loads. This file decides the arguments for both cases and prepares the session's launch files; the caller spawns the process. For a read-only session it wraps the launch in bubblewrap (`bwrap`, a sandbox tool), so Pi and all its children see the workspace as a read-only mount.

Consumes:
- The session's stored agent definition, resolved again at every launch
- Pi's command line flags and its built-in MCP and codemode extensions
- For a read-only session: `bwrap` and GNU `env` on the launch environment's `PATH`, and unprivileged user namespaces

Provides:
- A launch description the process wrapper spawns, with the definition's `PiExtras.slice` for the wrapper to place the process in
- The paths of a session's launch files below `<stateDir>/launch/<sessionId>/`
- A read-only launch that never runs writable: without a working bubblewrap it rejects `unavailable`, naming it

Invariants:
- With a definition, call it only while no Pi process of the session runs: the launch files are rebuilt
- `--session-dir` is never passed: Pi would write session files flat into it
- The tool approval extension loads only for sessions created with a `beforeTool` hook
- A session id must be a safe path segment before it names a launch directory

Facts:
- The process of a read-only session is bwrap, with Pi as its child in the same process group; it ignores SIGTERM so it outlives Pi's own shutdown and its exit still means Pi's exit
- The workspace is mounted at its real path, since bwrap cannot mount onto a path through a symlink
- Each read-only launch first runs `true` in the same mount, so a failure has a readable reason instead of an exited process
- The definition is resolved anew, so changed context files, extensions and settings reach old sessions at their next start
- The system prompt goes in as a file, since Pi would read prompt text that happens to name an existing file
- An empty system prompt is sent as one space, because Pi puts its default prompt in place of an empty one
- The empty `--append-system-prompt` keeps the agent dir's `APPEND_SYSTEM.md` out
- `--no-extensions` also drops Pi's MCP support, so it is added back when servers are defined
- Without `toolLimit.only` the `+` before each tool picks built-ins without dropping extension or MCP tools
- `toolLimit.except` is passed as `--exclude-tools`; `only` as a plain `--tools` allowlist, which must hold an `mcp__` entry or Pi keeps unlisted MCP tools callable from codemode
- A built-in the definition leaves out is dropped from `only`, since naming it in the allowlist would turn it on
- Names holding `*` or `,` or starting with `+` or `-` are dropped from a limit: Pi would read them as a pattern, a separator or a modifier

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/agentDir.ts`](agentDir.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)
- [`packages/harness-bridge/src/pi/toolHookExtension.ts`](toolHookExtension.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/piProcess.ts`](piProcess.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolGate`](#interface-ToolGate) | type | ×4 | ×6 | How a session created with `beforeTool` is gated: `alsoTools` as `RunHooks.beforeTool` gave it. | `packages/harness-bridge/src/pi/launch.ts:104` |
| [`PiLaunch`](#interface-PiLaunch) | type | ×1 | ×10 |  | `packages/harness-bridge/src/pi/launch.ts:106-113` |
| [`buildPiLaunch`](#interface-buildPiLaunch) | function | ×1 | ×1 | The launch of the session's Pi process; with a setup it first rebuilds the session's launch files. | `packages/harness-bridge/src/pi/launch.ts:148-169` |
| [`copyEngineExtensions`](#interface-copyEngineExtensions) | function | ×1 | ×1 | Copies the engine's extensions into `stateDir`; only the service holding its socket may, once, as it starts. | `packages/harness-bridge/src/pi/launch.ts:126-132` |
| [`definedValues`](#interface-definedValues) | function | ×1 | ×1 | The environment without its unset variables, as a Pi process takes it. | `packages/harness-bridge/src/pi/launch.ts:265-268` |
| [`engineExtensionPaths`](#interface-engineExtensionPaths) | function | ×1 | ×1 | The running service's own copies of the engine's extensions. | `packages/harness-bridge/src/pi/launch.ts:116-123` |
| [`sessionLaunchPaths`](#interface-sessionLaunchPaths) | function | ×1 | ×1 | Where a session with a setup keeps its launch files below `stateDir`. | `packages/harness-bridge/src/pi/launch.ts:139-145` |
| [`PiLaunchInput`](#interface-PiLaunchInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/launch.ts:77-101` |

<a id="interface-ToolGate"></a>

**`ToolGate`** · `packages/harness-bridge/src/pi/launch.ts:104` · type · ×4 files · ×6 uses

```ts
export type ToolGate
```

How a session created with `beforeTool` is gated: `alsoTools` as `RunHooks.beforeTool` gave it.

<a id="interface-PiLaunch"></a>

**`PiLaunch`** · `packages/harness-bridge/src/pi/launch.ts:106-113` · type · ×1 files · ×10 uses

```ts
export type PiLaunch
```

<a id="interface-buildPiLaunch"></a>

**`buildPiLaunch`** · `packages/harness-bridge/src/pi/launch.ts:148-169` · function · ×1 files · ×1 uses

```ts
export async function buildPiLaunch(input: PiLaunchInput): Promise<PiLaunch>
```

The launch of the session's Pi process; with a setup it first rebuilds the session's launch files.

<a id="interface-copyEngineExtensions"></a>

**`copyEngineExtensions`** · `packages/harness-bridge/src/pi/launch.ts:126-132` · function · ×1 files · ×1 uses

```ts
export async function copyEngineExtensions(stateDir: string): Promise<void>
```

Copies the engine's extensions into `stateDir`; only the service holding its socket may, once, as it starts.

<a id="interface-definedValues"></a>

**`definedValues`** · `packages/harness-bridge/src/pi/launch.ts:265-268` · function · ×1 files · ×1 uses

```ts
export function definedValues(environment: Record<string, string | undefined>): Record<string, string>
```

The environment without its unset variables, as a Pi process takes it.

<a id="interface-engineExtensionPaths"></a>

**`engineExtensionPaths`** · `packages/harness-bridge/src/pi/launch.ts:116-123` · function · ×1 files · ×1 uses

```ts
export function engineExtensionPaths(stateDir: string): Record<keyof typeof ENGINE_EXTENSION_FILES, string>
```

The running service's own copies of the engine's extensions.

<a id="interface-sessionLaunchPaths"></a>

**`sessionLaunchPaths`** · `packages/harness-bridge/src/pi/launch.ts:139-145` · function · ×1 files · ×1 uses

```ts
export function sessionLaunchPaths(stateDir: string, sessionId: SessionId): { agentDir: string; systemPromptFile: string }
```

Where a session with a setup keeps its launch files below `stateDir`.

<a id="interface-PiLaunchInput"></a>

**`PiLaunchInput`** · `packages/harness-bridge/src/pi/launch.ts:77-101` · type · ×0 files · ×0 uses

```ts
export type PiLaunchInput
```
