# harness-bridge

The only seam between gigachad-bot / agent-factory and an agent engine (today the private t3code fork).

- `harness-bridge`: the engine contract (`Engine`, its types, `EngineError`), the role API (`loadRole`, `runRole`), whose role files are documented under "Role files" below, and the places API (`resolvePlace`, `piAgentDir`, `roleAgentDefinition`, `PlaceError`), which layers global, role, project and thread config into one definition, documented under "Places" below
- `harness-bridge/t3`: the adapter answering that contract on the t3 fork (`connectT3`)
- `harness-bridge/tools`: the tool server kit, documented below
- Consumers never import engine types: everything they need is in this package's contract

Gates: `bun run types` and `bun test`.

## Principle: a versatile adapter

**In one sentence:** harness-bridge says what a consumer can do with an agent; each adapter decides how its harness does it.

**The layers**

| Layer | Owns | Must not know |
|---|---|---|
| Consumer (gigachad-bot, agent-factory) | Why and when it calls | Which harness runs, or how |
| External API (the contract) | What an operation means and guarantees | How any harness does it |
| Adapter (`src/pi`, `src/t3`, ...) | How its harness fulfils the contract | Which consumer calls |
| Harness (Pi, Claude, Codex, ...) | Its own mechanisms | harness-bridge |

**Example: `injectContext`**
- The contract says what: the agent gets the context in its current session, not posing as the user and without interrupting work; an idle agent starts a turn only when a reaction is needed.
- The Pi adapter says how: through Pi's own extension functions. Another adapter may do it in a completely different way.
- Wrong: a parameter, result, error or guarantee of `injectContext` that only makes sense to someone who knows Pi.

**Rules**
1. Define an operation by what the consumer needs, then implement it. Never derive it from a function a harness happens to have.
2. Inside an adapter, use what the harness offers as fully as possible (for Pi: its RPC, SDK and extensions) instead of rebuilding it. The rule limits what leaves the adapter, not what it uses.
3. Harness types, names, ids, file formats and process details stay inside the adapter.
4. What not every harness can do is a capability with a neutral name. Consumers ask for the capability, never for the harness's name.
5. Settings only one harness understands travel as opaque `extras`; the external API does not interpret them.

**Check before you change the external API**
- Could an adapter for a different harness implement this, or decline it through a capability, without imitating the first one?
- Does the description still make sense with every harness name removed?

**Accepted exception:** `PiExtras` with its path validators, and `piAgentDir` which it relies on, stay in the main entry. They describe what a role hands to Pi as `extras`; no operation of the contract may depend on them.

## Role files: context files and Pi extras per harness

A role file (`*.role.md`, read by `loadRole`) can give each harness its own context files, and link or copy entries of the user's Pi agent dir (`~/.pi/agent`) into a Pi thread.

```markdown
---
name: coder
defaults: { harness: pi-bare, model: some-model }
contextFiles:                     # every harness
  - workspace:AGENTS.md
harness:
  claude-bare:
    contextFiles:                 # claude-bare only; no extras left, so none are sent
      - role:~/.claude/CLAUDE.md
  pi-bare:
    contextFiles:                 # pi-bare only
      - role:~/.pi/agent/AGENTS.md
    extensions: [/abs/path/ext.ts]  # remaining keys: pi-bare's extras
    agentDirEntries: [prompts, themes/dark.json]
    agentDirCopies: [context-prune]   # copied, not linked; see below
    settingsKeys: [theme, compaction]
---
You are the coder.
```

**Context files**
- Entry syntax, same in the global and per-harness lists:
  - `role:<path>`: relative to the role file's directory, a leading `~` to the home directory
  - `workspace:<path>`: relative to the run's workspace; left out when absent from it
- A run on harness `h` gets the global list, then `harness.h.contextFiles`, in file order; other harnesses' lists never reach it
- Every file reaches the model labelled, in definition order, after the system prompt, blocks separated by one blank line:

  ```
  <project_instructions path="<absolute path>">
  <file content, verbatim>
  </project_instructions>
  ```

  - In the path `&`, `"`, `<` become `&amp;`, `&quot;`, `&lt;`
  - A listed file that cannot be read fails the session's start

**Harness blocks**
- `harness.<id>.contextFiles` is reserved: never part of the harness's extras
- A block that is a mapping: its remaining keys are that harness's extras, passed on unchanged; none remaining: no `extras` at all
- A block that is not a mapping stays opaque extras

**Pi extras (`PiExtras`, exported by `harness-bridge`)**
- `agentDirEntries`: entries of the user's Pi agent dir linked into the thread's agent dir at the same relative path; a missing one is skipped
- `agentDirFiles`: path relative to the agent dir -> the file's full UTF-8 content
  - The fork writes each as a regular file (parent dirs created) into the thread's own agent dir at every open, replacing whatever is there
  - Contents are given by the caller; harness-bridge never reads the user's agent dir for them
  - Snapshot guarantee: copies are snapshots taken at session start; a thread's writes to them never reach the user's Pi agent dir
- Links or copies:
  - `agentDirEntries`: large or live directories that must be shared (e.g. `factory`)
  - `agentDirFiles`: config an extension must own as regular files; symlinked config breaks extensions that refuse symlinked paths or replace files atomically
- `settingsKeys`: keys copied from the user's Pi `settings.json` into the thread's settings; a missing one is skipped
- `agentDirEntries` and `settingsKeys` are validated in every `harness.<id>` block that holds them; files need not exist at load time
- `agentDirFiles` is not validated by `loadRole`; the adapter validates it at `createSession`

**Copies in a role file (`harness.<id>.agentDirCopies`)**
- A list of paths under the user's Pi agent dir, files or directories
- Kept unchanged (order kept) in the harness's extras (`Role.harnessExtras[<id>].agentDirCopies`); not a `PiExtras` field, and `runRole` does not resolve it
- The caller's job, not harness-bridge's:
  - Read each path from the user's agent dir; a directory gives every regular file under it, keyed by its path relative to the agent dir
  - Put the contents into `agentDirFiles` and drop `agentDirCopies` from the extras it sends

**Validation** (`RoleError` `invalid`, one issue per problem, starting with the field path)
- `harness.<id>.contextFiles[<i>]`: same rules as the global `contextFiles`
- `harness.<id>.agentDirEntries`: a list of strings; each entry must be:
  - non-empty, relative (no leading `/` or `~`)
  - free of `..` segments
  - not `settings.json` (nor `./settings.json`): settings go through `settingsKeys`
- `harness.<id>.settingsKeys`: a list of non-empty strings
- `harness.<id>.agentDirCopies`: a list of strings (else one issue starting `harness.<id>.agentDirCopies:`); each entry, issue starting `harness.<id>.agentDirCopies[<i>]:`, must be:
  - non-empty (not only `.`), relative (no leading `/` or `~`), free of `..` segments
  - not one of the reserved top-level names `auth.json`, `models.json`, `models-store.json`, `mcp.json`, `settings.json` (only the top level: `context-prune/settings.json` is fine)
  - free of overlap with the block's `agentDirEntries`: not equal to an entry, under one, or containing one, by whole segments (`context-prune` vs `context-prune/settings.json` overlap; vs `context-prune-extra/a.json` not)
  - Why: a file under a linked entry would be written through the symlink into the user's agent dir
- `agentDirFiles` keys follow the same path and overlap rules
- Exported validators (`harness-bridge`): `agentDirFileIssue(path)` (reason or `null`) and `overlappingAgentDirEntry(path, entries)` (the overlapping entry as given, or `null`)
- An adapter given an invalid `agentDirEntries` entry directly rejects `EngineError` `invalid_input` naming it
- An adapter given invalid `agentDirFiles` (not an object of strings to strings, a bad key, or an overlap with `agentDirEntries`) rejects `EngineError` `invalid_input` naming the path; no session exists afterwards

A role file without these fields loads and runs as before.

A role file can also build on a base role (`include`) and hide what it inherits (`hide`): see "Role templates" under "Places".

## Places: layered agent config

A thread's agent config (harness, model, thinking, system prompt, tools, MCP servers, skills, context files, harness extras) is merged from up to four places. `resolvePlace` reads them and answers one definition, the place every value came from, and a version for the snapshot rule.

### The four places

Lowest to highest precedence: `global` < `role` < `project` < `thread`.

| Place | File | Read as |
| --- | --- | --- |
| `global` | `~/.config/agents/place.md` (fixed path; a symlink is fine) | the bytes on disk, symlink followed; missing file: no global layer |
| `role` | the role file a layer picks with `role:`, plus its `include:` chain, base first | on disk; a role file inside the project's repo picked by the project file (and every file of its chain inside that repo): from the default branch commit |
| `project` | `.agents/place.md` in the nearest folder from the thread's cwd upward, at most up to the repo root | as committed on the repo's default branch (`git show`), never the working tree; only that one nearest file |
| `thread` | the `ThreadDeviations` the caller passes | as given |

**Project file**
- Default branch: the branch `refs/remotes/origin/HEAD` names, else `main`, else `master`
  - None of them, or the cwd is in no git repo: no project layer
- The commit read: the local branch of that name (`refs/heads/<name>`); only when there is none, `refs/remotes/origin/<name>`
- "Nearest folder" is decided on the default branch's tree: an uncommitted or other-branch `.agents/place.md` never counts
- A worktree resolves like its main checkout
- So an edit to a project file takes effect once it is committed to the default branch, not before

**Role pick**
- The highest layer that sets `role:` wins (thread > project > global)
- No layer picks one: no role layer

### Place file format

A place file (`place.md`) has the role-file format (YAML frontmatter, body = system prompt) with these differences:
- Every role-file field except `name` and `handoff`, plus `role` and `hide`
- `defaults` optional and partial (e.g. only `model`)
- An empty body sets no system prompt

```markdown
---
role: roles/coder.role.md            # role file this place picks; relative to this file's folder, ~ allowed
worktree: true                       # the caller should start the thread in a workspace of its own
defaults: { model: some-model, thinking: high }   # partial: harness comes from another layer
tools: [read, edit, bash, grep]
mcpServers:
  - { name: docs, url: "http://127.0.0.1:4000/mcp" }
serverTools:
  factory: [await_review]
skills: [skills/release]             # skill folders, relative to this file's folder
contextFiles:
  - workspace:AGENTS.md
  - role:notes/style.md              # relative to this file's folder
harness:
  pi-bare:
    contextFiles: [role:notes/pi.md]
    extensions: [~/.pi/agent/extensions/lint.ts]
    settingsKeys: [theme]
hide:
  tools: [write]
  mcpServers: [search]
---
Work in small commits and run the tests before you hand off.
```

**`worktree`**
- Optional top-level key, a YAML boolean, in every layer: the global place file, a role file (any file of an `include` chain) and the project `.agents/place.md`
- `true`: the caller should start the thread in a workspace of its own; how and where is the caller's decision
- `false` or unset: the thread works in the cwd the caller passes
- harness-bridge only resolves the value: it never creates, picks or cleans up a worktree and never changes the cwd a caller passes
- Not under `defaults` (it is not part of the chain's required `defaults.harness` / `defaults.model`) and not hideable
- A value that is not `true` or `false`: an `invalid` error with an issue starting `worktree:` (see "Errors")

**Paths**
- Resolve in every layer as in role files: relative to that file's folder, a leading `~` to home, `workspace:` against the thread's cwd (left out when absent there)
- `harness.<id>` extras stay as written: no path in them is rewritten

### Merge rules

**Nearest wins** (the highest layer that sets it)
- `defaults.harness`, `defaults.model`, `defaults.thinking`
- `worktree`: no layer sets it: `false`
  - It is not under `defaults` and not hideable (`hide` has no key for it): a higher layer overrides a lower `worktree: true` with `worktree: false`
- The system prompt (a non-empty body)
- Every key of `harness.<id>` extras whose value is not a list (e.g. `idleCommand`)

**Additive** (lower layers first, each layer in file order)
- `tools`, `mcpServers`, `serverTools` (per server), `skills`, `contextFiles`, `harness.<id>.contextFiles`
- Every key of `harness.<id>` extras whose value is a list in every layer that sets it (Pi `extensions`, `agentDirEntries`, `agentDirCopies`, `settingsKeys`)
- A repeated item (same identity, see below) keeps its first position and takes the highest layer's value, e.g. an MCP server redefined under the same name

**Harness blocks**
- A `harness.<id>` block that is not a mapping is one opaque value: when any layer's block for that harness is not a mapping, the highest layer's block wins whole
- Only the resolved harness's extras reach the definition

### Hide

A layer removes items it inherits from lower layers by identity:

```yaml
hide:
  tools: [bash]
  mcpServers: [search]
  serverTools: { factory: [await_review] }
  skills: [release]
  contextFiles: [role:~/.claude/CLAUDE.md]
  harness: { pi-bare: { extensions: [~/.pi/agent/extensions/x.ts], agentDirEntries: [prompts] } }
```

- Hides only what lower layers added; a hidden name nothing inherited is not an error
- An item a layer hides and a higher layer lists again is in the definition, from that higher layer
- `hide.contextFiles` removes the file from the global list and from every `harness.<id>.contextFiles` list; entries use the `role:` / `workspace:` syntax of files
- `hide.harness.<id>.<key>` removes items of that harness's extras list `<key>`
- A tool server none of whose tools is left is not in `serverTools`

**What identifies an item**

| Kind | Identity |
| --- | --- |
| tool | its name |
| MCP server | its `name` |
| server tool | server + tool name |
| skill | its name (the folder's base name) |
| context file | its absolute path after resolution (`workspace:` against the thread's cwd) |
| extras list item | its string value with a leading `~` expanded to home (an extension compares by its absolute path); a non-string item: its JSON |

### Role templates

A role file can build on a base role and hide what it inherits:

```markdown
---
name: reviewer
include: coder.role.md               # the base role, relative to this file, ~ allowed
defaults: { thinking: high }         # partial: harness and model come from the base
hide:
  tools: [edit, write]
---
You review the change; you do not edit it.
```

- `include: <path>`: the base role; a chain of any length is read base first, each file one layer of the role place
  - A missing base: `RoleError` `not_found` with the missing file's path
  - A cycle: `RoleError` `invalid` with an issue starting `include:` that names the chain
- `defaults`: a role file with `include` may leave it out or give it partially; the chain as a whole must set `defaults.harness` and `defaults.model`, else `RoleError` `invalid` (also when a place would set them). A role file without `include` sets both, as before
- `name`: each file's own, matching its file stem as before; `handoff`: the nearest along the chain wins
- `worktree`: a role file at any position of the chain can carry it (see "Place file format"); `loadRole` answers `Role.worktree` as the chain's nearest value, absent when no file of the chain sets it
  - `loadRole` only reports it: the caller decides about a workspace; a place or the thread can override it (see "Merge rules")
- `hide`: removes items of the base (and of lower places, i.e. the global file), by the rules above
- The body: nearest non-empty wins, so the reviewer's body replaces the coder's
- `loadRole` returns the merged chain, so existing `loadRole` / `runRole` callers get templates without change
  - Its lists are the chain's merged lists (`contextFiles` the chain's global ones, `harnessContextFiles` the per-harness ones)
  - `Role.hide`: what the chain hides of lower places; a `Role` written as a literal needs none
  - `loadRole` knows no workspace: it compares `workspace:` context files by their relative path
- A place picks a role with `role: <path>` (relative to the place file's folder, `~` allowed); `ThreadDeviations.role` takes an absolute path

### Context file order

- Per place in precedence order (global, role, project, thread; the role chain is one place, its files base first):
  1. that place's global `contextFiles`
  2. then its `harness.<h>.contextFiles` for the resolved harness `h`
- Nothing is added implicitly: no automatic `<cwd>/AGENTS.md`; a layer that wants it lists `workspace:AGENTS.md`

### `resolvePlace`

```ts
import { resolvePlace, PlaceError, type ResolvedPlace } from "harness-bridge";

const place = await resolvePlace("/work/repo/pkg", {
  model: "some-model",                // thread deviations: paths absolute, same merge rules as a file layer
  hide: { tools: ["bash"] },
});

// Grants: the caller issues them from place.serverTools (servers: its running tool servers by name)
// and appends them after the layers' own MCP servers
const grants = Object.entries(place.serverTools).map(([name, tools]) => servers[name].issue({ role: "coder", tools }));
const session = await engine.createSession({
  agent: { ...place.definition, mcpServers: [...place.definition.mcpServers, ...grants.map((g) => g.mcpServer)] },
  harness: place.harness, model: place.model, thinking: place.thinking, workspace: "/work/repo/pkg",
});
for (const grant of grants) await grant.bind(session.id);
// store place.version with the thread: see "Snapshot rule"
```

`resolvePlace(cwd, deviations?, options?)` answers a `ResolvedPlace`:

| Field | Meaning |
| --- | --- |
| `harness`, `model` | always set |
| `thinking` | set when a layer sets it |
| `worktree` | always set: the merged value, `false` when no layer sets it; whether the caller should start the thread in a workspace of its own |
| `definition` | the `AgentDefinition` without tool server grants: `mcpServers` holds the layers' own only |
| `serverTools` | tool names per tool server, merged; the caller issues grants and appends each `grant.mcpServer` after `definition.mcpServers` |
| `provenance` | every value of `definition`, harness, model, thinking, worktree and every hidden item, with its place |
| `layers` | the layers read (`PlaceSource`), in precedence order |
| `version` | the `ConfigVersion`; compare with `===` only |

**`PlaceSource`** (where a layer came from)
- `{ place: "global", path }`
- `{ place: "role", path, name }`: one per role file of the chain
- `{ place: "project", path, commit }`: `path` the file's absolute path in the checkout, `commit` the default branch commit read
- `{ place: "thread" }`

**`ThreadDeviations`** (the thread layer; every field optional)
- `role` (role file path), `harness`, `model`, `thinking`, `systemPrompt`, `worktree` (boolean; the highest layer)
- `tools`, `mcpServers`, `serverTools`, `skills`, `contextFiles`
- `harnessBlocks: { [harnessId]: { contextFiles?, extras? } }`: a harness block's context files and extras
- `hide`: a `PlaceHide`, the `hide` mapping above; its `contextFiles` are absolute paths (the `item` of a provenance entry) or `workspace:<path>`

**Options** (`ResolveOptions`)
- `globalFile`: the global place file; default `~/.config/agents/place.md`; `null`: no global layer
- `project`: look for a project file; default `true`

**Provenance** (`ProvenanceEntry`: `field`, `item?`, `from`, `hiddenBy?`)
- Nearest-wins values (`harness`, `model`, `thinking`, `worktree`, `systemPrompt`, `extras.<key>`): one entry per value set, no `item`, `from` the winning layer
  - `worktree`: no entry when no layer sets it (the value is then `false`)
- Additive values: one entry per item in the definition (`from`: the layer whose value is used), and one per hidden item (`from`: the layer that added it, `hiddenBy`: the layer that hid it; not in the definition)
- `item` per field:
  - `tools`: the tool name; `mcpServers`: the server name; `skills`: the skill name
  - `serverTools`: `<server>/<tool>`
  - `contextFiles`: the absolute path
  - `extras.<key>`: the item's identity
- A hidden item's `item` is what a caller passes in `ThreadDeviations.hide` to hide it (a `serverTools` item split at its first `/`)
- An opaque (non-mapping) extras value has no entry

**Errors**

| Case | Error |
| --- | --- |
| No layer sets harness or model | `PlaceError` `invalid`, `path` the cwd |
| A place file with problems | `PlaceError` `invalid`, `path` the place file, every problem in `issues`, each starting with its field path; a non-boolean `worktree` is an issue starting `worktree:` (e.g. `worktree: must be true or false`) |
| A role file a layer picks (`role:`) is missing | `PlaceError` `not_found`, `path` the role file |
| git fails for another reason than "not a repo" / "no such path" | `PlaceError` `unreadable` |
| Problems in a role file or its chain | `RoleError`, as for `loadRole` (see "Role templates"); a non-boolean `worktree` is an `invalid` issue starting `worktree:` |

- `PlaceError` carries `code` (`not_found`, `invalid` or `unreadable`), `path` and `issues`
- `resolvePlace` never writes anything and never runs the engine

### Config version

- A deterministic hash over:
  - the global file's bytes as on disk
  - each role file's bytes as read (committed for repo roles the project file picks)
  - the project file's bytes from the default branch
  - the deviations in a canonical form
- Changes when any of these change (so a changed `worktree` in any layer changes it): a new commit of the project file on the default branch bumps it
- Never changes for uncommitted edits, other branches, other worktrees, or the content of referenced files (context files, skills, extensions)
- `deviations` given as `{}` count as a (empty) thread layer, `undefined` as none: the two give different `layers` and `version`, so pass one consistently per thread

### Snapshot rule (the consumer's obligations)

1. At thread start: call `resolvePlace`, create the session from it, store `version` with the thread
2. Before each next turn, never during one: resolve again; only when `version !==` the stored one, apply the new definition and model and store the new version
3. Never re-resolve a running turn: harness-bridge does no live re-resolution

### `runRole` with places

```ts
const run = await runRole(engine, role, {
  workspace: "/work/repo", task: "build it", toolServers: [server],
  places: { globalFile: null, deviations: { hide: { tools: ["bash"] } } },   // ResolveOptions & { deviations? }
});
```

- Without `places`: only the role layer; session, definition, harness, model and thinking as before; no global or project file is read
  - One difference: an item a role lists twice (a context file in both its global and harness lists, a repeated tool or extras list item) is sent once, as items are deduplicated by identity
- With `places`:
  - The role passed is the role layer; a `role:` pick of another layer is ignored
  - Global and project layers apply as above
  - `harness`, `model` and `thinking` of the run input act as thread deviations and win over `places.deviations`
- Tool server grants are issued from the resolved `serverTools`
- `worktree` is ignored: the run works in `workspace`; a caller that wants a workspace of its own reads `resolvePlace(...).worktree` (or `Role.worktree`) and passes that workspace

### `piAgentDir` and `roleAgentDefinition`

- `piAgentDir(env?)`: the user's Pi agent dir: `PI_CODING_AGENT_DIR` when set and non-empty, else `~/.pi/agent`
- `roleAgentDefinition(role, harness, workspace)`: the `AgentDefinition` `runRole` builds from a loaded role, without grants, in the context file order above; for callers that hold a `Role` and call `createSession` themselves

## Tool server kit (`harness-bridge/tools`)

A consumer hands its tools to one server. It serves them as one MCP server over loopback HTTP (`127.0.0.1`) to every thread of every harness (Pi, Claude Code, Codex). Each thread gets its own bearer token, which decides the tools it sees.

- Built on the engine contract only: the kit imports nothing of the t3 adapter
- `@modelcontextprotocol/sdk` is loaded only by this entry. `harness-bridge`, `harness-bridge/t3` and `harness-bridge/conformance` reach the kit with `import type` only, so a consumer of the adapter alone never loads the SDK

### Define tools and create the server

```ts
import type { Engine } from "harness-bridge";
import { createToolServer, type Tool } from "harness-bridge/tools";

const awaitReview: Tool = {
  name: "await_review", // unique in the server
  description: "Waits for the review and wakes the session when it lands.",
  // A JSON Schema of type object; listed to the harness, not checked by the kit
  inputSchema: { type: "object", properties: { task: { type: "string" } }, required: ["task"] },
  async call(input, context) {
    // context: { session, role, signal, wake }
    return { text: `review of ${String(input.task)} requested` };
  },
};

const server = await createToolServer({
  name: "factory",                  // MCP entry name; the name a role file's serverTools uses
  engine,                           // wakes the sessions this server holds bound tokens for
  tools: [awaitReview],
  statePath: "/var/lib/consumer/tool-tokens.json", // optional, see "Tokens across restarts"
  // port: 4711,                    // optional; left out: a free one
  // fixedTokens: [...],            // optional, see "Terminal client"
  // onUiOnly(part) {...},          // optional, see "UI-only output"
});
server.url; // "http://127.0.0.1:<port>"
```

What a tool gets and returns:

| Part | Meaning |
| --- | --- |
| `context.session` | Issued token: the engine session it is bound to. Fixed token: the id the caller named |
| `context.role` | The role the token was issued or configured for |
| `context.signal` | Aborts when the caller's HTTP request ends before the result, and on `server.close()` |
| `context.wake(line)` | `server.wake(context.session, line)`; usable after `call` returned |
| `ToolResult.text` | All the model gets |
| `ToolResult.isError` | Marks the result as failed; `false` when left out |
| `ToolResult.uiOnly` | Long output for the consumer's UI only; never reaches the model |

- A `call` that throws answers `isError: true` with the error's message as text
- The server sets no idle or request timeout: a call may block as long as its tool waits
- `createToolServer` rejects with `EngineError` `invalid_input` for two tools of one name, a fixed token naming a tool not in `tools`, two equal fixed tokens, or an unreadable or malformed `statePath` file

### Name a role's tools and run it

A role file names the tools it may list and call per server in the frontmatter field `serverTools` (default `{}`). A value other than a mapping of non-empty string lists is a `RoleError` `invalid` naming the field.

```markdown
---
name: coder
defaults: { harness: pi, model: some-model }
serverTools:
  factory: [await_review]
---
You are the coder.
```

Pass the running servers to `runRole`:

```ts
import { loadRole, runRole } from "harness-bridge";

const role = await loadRole("/roles/coder.role.md");
const run = await runRole(engine, role, { workspace: "/work", task: "build it", toolServers: [server] });
```

What `runRole` does with them, before the first `send`:

1. Every server name in `serverTools` must be the `name` of one of `toolServers`; otherwise `EngineError` `invalid_input` naming the server, and no session is created
2. One `server.issue({ role: role.name, tools })` per server; an unknown tool rejects `runRole` with that `invalid_input` unchanged
3. The definition's `mcpServers`: the role's own, then one `grant.mcpServer` per server in the order of the file
4. After `createSession`: `grant.bind(session.id)` on every grant. When `createSession` rejects, every grant is revoked and the rejection passes unchanged

The definition stays identical per role and harness except for the token in the entries' headers, which never reaches the model: the prompt prefix stays cacheable.

#### A consumer that calls `createSession` itself

Three steps, in this order:

```ts
const grant = server.issue({ role: "coder", tools: ["await_review"] }); // throws invalid_input for an unknown tool
const session = await engine.createSession({
  agent: { ...definition, mcpServers: [...definition.mcpServers, grant.mcpServer] },
  harness, model, workspace,
});
await grant.bind(session.id); // before the first send: an unbound token is refused (401)
```

- `grant.mcpServer` is `{ name: <server.name>, url: "<server.url>/mcp", headers: { Authorization: "Bearer <token>" } }`
- A token is 32 random bytes as lowercase hex
- `grant.revoke()` drops the token, bound or not; call it when `createSession` rejects

### End a session

- `await server.revoke(session.id)` drops every token bound to that session; a session without one is a no-op
- Call it when the consumer ends the session (a finished factory run, a deleted thread). The kit follows no engine events: the engine contract has no session end yet
- `server.close()` stops listening, ends open event streams and aborts running calls' `signal`; idempotent. Bound tokens stay in `statePath`

### Tokens across restarts (`statePath`)

- The fork keeps a thread's definition, token included, across restarts. Without `statePath` tokens live in memory only, so every existing thread loses its tools when the consumer restarts
- With `statePath` the bound issued tokens (`token`, `session`, `role`, `tools`) are written to that JSON file (mode 0600) on every `bind` and revoke, and read back by `createToolServer`
- A missing file is an empty state; an unreadable or malformed one rejects `createToolServer` with `invalid_input`
- The MCP side is stateless (no `Mcp-Session-Id`), so a thread's client goes on calling with its token after the restart

### Wake a session from a tool

```ts
async call(input, context) {
  void waitForReview(input).then(() => context.wake("review landed: call await_review again"));
  return { text: "waiting for the review" };
}
```

- `line` is one line (no line break) of 1 to 500 characters; otherwise `wake` rejects `EngineError` `invalid_input` and nothing is sent
- A session with a bound issued token: `engine.send(session, { message: [{ type: "text", text: line }], delivery: "steer" })`. A steer joins the running turn; on an idle session it starts one. An `EngineError` of that call rejects `wake` unchanged
- Any other session id (a terminal client's): the line goes to that session's event stream, the engine is not called

### UI-only output (`uiOnly`, `onUiOnly`)

A tool returns long output meant for people as `ToolResult.uiOnly` (any JSON). The model, `engine.transcript` and `engine.events` never hold it: the MCP result carries `text` only.

```ts
const server = await createToolServer({
  name: "factory", engine, tools,
  onUiOnly(part) {
    // { session, role, tool, callId, toolCallId?, at, content }
    store.saveUiOnly(part); // the consumer persists it itself
  },
});

// in a tool:
return { text: "12 tests failed, see the log", isError: true, uiOnly: { log: fullTestLog } };
```

- For every result with `uiOnly`, after the tool returned, `onUiOnly` is called once, for sessions of issued and fixed tokens alike. A result without `uiOnly` calls nothing
- For a session without a bound issued token (a terminal client's) the part also goes to that session's event stream as `ui-only`
- What the consumer does: persist the part and show it after its tool call in its own thread view
- Matching the part to its tool call:
  - `toolCallId` is the harness's id of the call, set only where its MCP client sends one (MCP itself has none). Known today: Claude Code's `params._meta["claudecode/toolUseId"]`, not verified against a real client
  - Without it, match by `session`, `tool` (the tool's name) and `at` (when the tool returned, ISO 8601)
  - `callId` is the kit's own id, unique in the server's lifetime; it does not appear in the transcript

### Terminal client (a Pi not started by harness-bridge)

A client harness-bridge did not start has no issued token. It uses a fixed token from the consumer's configuration and wakes its session itself from the event stream.

**1. Fixed token in the consumer's configuration**

```ts
const server = await createToolServer({
  name: "factory", engine, tools,
  fixedTokens: [{ token: process.env.FACTORY_TERMINAL_TOKEN!, role: "terminal", tools: ["await_review"] }],
});
```

- Valid for the server's lifetime and bound to no session
- Use only lowercase hex (as issued tokens do): no character a harness expands or escapes (`$`, `!`, `~`)

**2. The MCP entry in the client's MCP configuration**

```json
{
  "name": "factory",
  "url": "http://127.0.0.1:4711/mcp",
  "headers": {
    "Authorization": "Bearer <fixed token>",
    "Harness-Bridge-Session": "<session id>"
  }
}
```

- Give the server a fixed `port` so the URL stays stable
- `Harness-Bridge-Session` names the session for every call of this connection

**3. Naming the session per call**

- A call may name its session in `params._meta["harness-bridge/session"]`; it wins over the header
- Neither set: JSON-RPC error `-32602`, no tool runs
- The session id is whatever the client chooses; `context.session` gets it, and so does `context.wake`

**4. Reading the event stream**

```
GET /sessions/<sessionId>/events
Authorization: Bearer <fixed token>
Last-Event-ID: <cursor>          (optional)
```

- Fixed tokens only: an issued token answers 401
- `200`, `Content-Type: text/event-stream`, one event per entry with `id: <cursor>`:

```
id: <cursor>
event: wake
data: {"line":"review landed: call await_review again"}

id: <cursor>
event: ui-only
data: {"session":"...","role":"terminal","tool":"await_review","callId":"call-1","at":"...","content":{...}}

id: <cursor>
event: thread-item
data: <a status line or notice from a tool's context or the server>
```

- Without a cursor the stream starts at the moment of the request
- With `Last-Event-ID` it first yields every later entry of that session once, in order, then goes on live
- The server keeps the last 1000 entries per session in memory. A cursor of another run of the server, or one older than the kept entries, answers `410`: connect again without a cursor (entries in between are lost)
- Several clients may read one session's stream; each gets every entry
- On a `wake` event the client starts or steers its own turn with the line

### HTTP surface

Every request authenticates with `Authorization: Bearer <token>` before anything else; a missing, unknown, unbound or revoked token answers 401.

| Route | Answer |
| --- | --- |
| `POST /mcp` | MCP over Streamable HTTP (the SDK's transport), stateless; `GET`/`DELETE` answer 405 |
| `GET /sessions/<sessionId>/events` | The session's wake lines, UI-only parts, status lines and notices, fixed tokens only |

On `/mcp`:

- A client sends `Accept: application/json, text/event-stream` and `Content-Type: application/json`, one JSON-RPC message per request: `initialize`, then `notifications/initialized`, then requests. An answer arrives as `application/json` or as a `message` event of `text/event-stream`: read both
- `initialize` answers `capabilities: { tools: {} }` and `serverInfo.name` = the server's `name`
- `tools/list` lists exactly the token's tools, in the order of `options.tools`
- `tools/call` of a tool outside the token's tools: JSON-RPC error `-32602`, no tool runs
- An issued token's session is always its bound one: `_meta` and the session header are ignored

### Known limits

- `engine.fork` copies the source's definition: a fork calls with its source's token and resolves to the source's session
- No session end in the engine contract yet: the consumer must call `server.revoke(session)` itself
- `toolCallId` is set only for clients that send their own id; Claude Code's key is unverified
- Event stream entries live in memory only: after a restart of the consumer every cursor answers 410
