# `packages/harness-bridge/src/pi/launch.ts`

Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources.

A session with an agent definition must run with exactly that definition and nothing from the user's own Pi setup but the login, model files and managed binaries, while a session started in a terminal must keep loading what a terminal Pi loads. This file decides the arguments for both cases and prepares the session's launch files; the caller spawns the process. For both it asks, unless the definition switches that off, that shell commands get no secret-like or unlisted environment variable. For a read-only session it wraps the launch in bubblewrap (`bwrap`, a sandbox tool), so Pi and all its children see the workspace as a read-only mount.

Consumes:
- The session's stored agent definition, resolved again at every launch
- Pi's command line flags and its built-in MCP, tool search and codemode extensions
- For a read-only session: `bwrap` and GNU `env` on the launch environment's `PATH`, and unprivileged user namespaces
- From the caller, a function answering each server with a sign-in as the session reaches it with its login
- The allow-list of environment variables, for a session that withholds secrets

Provides:
- A launch description the process wrapper spawns, with the definition's `PiExtras.slice` for the wrapper to place the process in
- The paths of a session's launch files below `<stateDir>/launch/<sessionId>/`
- A read-only launch that never runs writable: without a working bubblewrap it rejects `unavailable`, naming it
- Unless the definition sets `withholdsSecrets` to false, also for a session without a definition: a variable in the Pi process's environment that names the variables its shell commands must not find; the process itself keeps them all
- The split of a `<provider>/<id>` model id into its two parts

Invariants:
- With a definition, call it only while no Pi process of the session runs: the launch files are rebuilt
- `--session-dir` is never passed: Pi would write session files flat into it
- The tool approval extension loads only for sessions created with a `beforeTool` hook
- A session id must be a safe path segment before it names a launch directory
- Each engine extension must stay a single file: only that file is copied, so it may import packages but no file of this project
- The caller's leading extensions stay ahead of the definition's on the command line, so that their tools win over those of the same name: the shell tool extension is passed this way

Facts:
- An inherited list of withheld names is dropped, so it cannot withhold from a session that switched withholding off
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
- With an on-demand MCP server Pi's tool search is loaded and activated, also under a `toolLimit.only` that does not name it, else the tools the limit allows could not be found; `toolLimit.except` can still take it away
- The engine's own extensions load from copies in `<stateDir>/extensions/`, made as the service starts: a deploy changes the sources under a running service, and a session loading newer ones may wait forever for an answer that service does not know

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/handedOnEnvironment.ts`](../handedOnEnvironment.ts.md)
- [`packages/harness-bridge/src/pi/agentDir.ts`](agentDir.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)
- [`packages/harness-bridge/src/pi/shellDescriptionExtension.ts`](shellDescriptionExtension.ts.md)
- [`packages/harness-bridge/src/pi/toolHookExtension.ts`](toolHookExtension.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](wire/operations.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/piProcess.ts`](piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](service/setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`providerAndModelId`](#interface-providerAndModelId) | function | ×2 | ×3 | The two parts of a `&lt;provider>/&lt;id>` model id; rejects `invalid_input` without a provider. | `packages/harness-bridge/src/pi/launch.ts:212-216` |
| [`PiLaunch`](#interface-PiLaunch) | type | ×1 | ×10 |  | `packages/harness-bridge/src/pi/launch.ts:87-94` |
| [`buildPiLaunch`](#interface-buildPiLaunch) | function | ×1 | ×1 | With a setup it rebuilds the session's launch files, so no Pi process of the session may be running. | `packages/harness-bridge/src/pi/launch.ts:139-169` |
| [`copyEngineExtensions`](#interface-copyEngineExtensions) | function | ×1 | ×1 | Copies, because a deploy changes the sources under a running service, which newer extensions may not match. | `packages/harness-bridge/src/pi/launch.ts:108-114` |
| [`definedValues`](#interface-definedValues) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/launch.ts:301-304` |
| [`engineExtensionPaths`](#interface-engineExtensionPaths) | function | ×1 | ×1 | Where the running service keeps its copies of the engine's extensions. | `packages/harness-bridge/src/pi/launch.ts:97-104` |
| [`isLaunchedSystemPrompt`](#interface-isLaunchedSystemPrompt) | function | ×1 | ×1 | Whether the session's last launch with a setup passed Pi exactly `systemPrompt`, context file texts included. | `packages/harness-bridge/src/pi/launch.ts:129-132` |
| [`sessionLaunchPaths`](#interface-sessionLaunchPaths) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/launch.ts:120-126` |
| [`PiLaunchInput`](#interface-PiLaunchInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/launch.ts:60-85` |

<a id="interface-providerAndModelId"></a>

**`providerAndModelId`** · `packages/harness-bridge/src/pi/launch.ts:212-216` · function · ×2 files · ×3 uses

```ts
export function providerAndModelId(model: ModelId): { provider: string; modelId: string }
```

The two parts of a `<provider>/<id>` model id; rejects `invalid_input` without a provider.

<a id="interface-PiLaunch"></a>

**`PiLaunch`** · `packages/harness-bridge/src/pi/launch.ts:87-94` · type · ×1 files · ×10 uses

```ts
export type PiLaunch
```

<a id="interface-buildPiLaunch"></a>

**`buildPiLaunch`** · `packages/harness-bridge/src/pi/launch.ts:139-169` · function · ×1 files · ×1 uses

```ts
export async function buildPiLaunch(input: PiLaunchInput): Promise<PiLaunch>
```

With a setup it rebuilds the session's launch files, so no Pi process of the session may be running.

<a id="interface-copyEngineExtensions"></a>

**`copyEngineExtensions`** · `packages/harness-bridge/src/pi/launch.ts:108-114` · function · ×1 files · ×1 uses

```ts
export async function copyEngineExtensions(stateDir: string): Promise<void>
```

Copies, because a deploy changes the sources under a running service, which newer extensions may not match.

<a id="interface-definedValues"></a>

**`definedValues`** · `packages/harness-bridge/src/pi/launch.ts:301-304` · function · ×1 files · ×1 uses

```ts
export function definedValues(environment: Record<string, string | undefined>): Record<string, string>
```

<a id="interface-engineExtensionPaths"></a>

**`engineExtensionPaths`** · `packages/harness-bridge/src/pi/launch.ts:97-104` · function · ×1 files · ×1 uses

```ts
export function engineExtensionPaths(stateDir: string): Record<keyof typeof ENGINE_EXTENSION_FILES, string>
```

Where the running service keeps its copies of the engine's extensions.

<a id="interface-isLaunchedSystemPrompt"></a>

**`isLaunchedSystemPrompt`** · `packages/harness-bridge/src/pi/launch.ts:129-132` · function · ×1 files · ×1 uses

```ts
export async function isLaunchedSystemPrompt(stateDir: string, sessionId: SessionId, systemPrompt: string): Promise<boolean>
```

Whether the session's last launch with a setup passed Pi exactly `systemPrompt`, context file texts included.

<a id="interface-sessionLaunchPaths"></a>

**`sessionLaunchPaths`** · `packages/harness-bridge/src/pi/launch.ts:120-126` · function · ×1 files · ×1 uses

```ts
export function sessionLaunchPaths(stateDir: string, sessionId: SessionId): { agentDir: string; systemPromptFile: string }
```

<a id="interface-PiLaunchInput"></a>

**`PiLaunchInput`** · `packages/harness-bridge/src/pi/launch.ts:60-85` · type · ×0 files · ×0 uses

```ts
export type PiLaunchInput
```
