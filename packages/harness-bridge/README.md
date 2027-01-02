# harness-bridge

The only seam between gigachad-bot / agent-factory and an agent engine (the Pi engine).

- `harness-bridge`: the engine contract (`Engine`, its types, `EngineError`), the role API (`loadRole`, `runRole`), whose role files are documented under "Role files" below, and the places API (`resolvePlace`, `completedDefinition`, `copiedAgentDirFiles`, `piAgentDir`, `PlaceError`), which layers global, role, project and thread config into one definition, documented under "Places" below
- The skill library (`listSkills`, `readSkill`): the skills a user calls by name, read from their folder (`src/skills/skills.ts`); no session loads them, so they cost no context until one is called
- The agents (`src/agents/`): `ownAgentSource` reads the owner's agent files, `loadAgentFile` and `agentRole` read one such file and run its agent as a role, `createAgentRegistry` turns an agent of any source into layers for a thread; a further source, layer kind or harness is passed in to the registry. Documented under "Agents" below
- The library (`openLibrary`, `src/library/`): the agents, skills and connectors the owner installed, itself a source of agents and connectors. Documented under "Library" below
- The login kinds (`LoginKind`, `loginId`, `SignInRefused`): documented under "Login kinds" below
- The engine contract's `setAgent` and `injectContext`: documented under "Session setup and injected context" below
- `harness-bridge/pi`: the Pi engine on Pi's own session files (`connectPi`): documented under "Pi engine" below; also the logins of Pi's model providers (`providerLogins`), of a further Claude subscription (`claudeAccountLogin`) and of connectors (`piConnectorLogins`, kept in Pi's `mcp-auth.json`)
- `harness-bridge/tools`: the tool server kit, documented below
- `harness-bridge/message-pools`: agents that share a pool message each other (`openMessagePools`), documented in [.docs/message-pools.md](.docs/message-pools.md)
- `harness-bridge/subagents`: a session starts hidden sessions for one task each and is woken once after the last (`openSubagents`), see [Subagents](#subagents-harness-bridgesubagents)
- `harness-bridge/failed-browser-command`: what an agent reads after a browser command failed on the page
- `harness-bridge/schema`: the schema builders, types and `compile` of Pi's schema library, so that a consumer's own code names no Pi package
- `harness-bridge/handed-on-environment`: the allow-list of environment variables that reach agents' shell commands and the factory's runners (`isHandedOn`, `handedOnEnvironment`); a variable that is not listed is withheld
- `harness-bridge/conformance`: the suites every engine implementation runs (`runConformance`), documented under "Conformance suite" below
- Consumers never import engine types: everything they need is in this package's contract

Gates: `bun run types` and `bun test`.

## Principle: a versatile adapter

**In one sentence:** harness-bridge says what a consumer can do with an agent; each adapter decides how its harness does it.

**The layers**

| Layer | Owns | Must not know |
|---|---|---|
| Consumer (gigachad-bot, agent-factory) | Why and when it calls | Which harness runs, or how |
| External API (the contract) | What an operation means and guarantees | How any harness does it |
| Adapter (`src/pi`, ...) | How its harness fulfils the contract | Which consumer calls |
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

## End of a turn

Once `awaitTurn` resolved, and from the turn's `turn.ended` on:
- `transcript` holds every item of the turn with its outputs
- The usage figures include the turn
- The session takes the next `send`

Only what is added after a turn (a wake, an injection into an idle session) arrives later.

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
  - The Pi engine writes each as a regular file (parent dirs created) into the thread's own agent dir at every open, replacing whatever is there
  - Contents are given with the definition; the engine never reads the user's agent dir for them. `completedDefinition` fills them from `agentDirCopies` (see "Completing the Pi extras" under "Places")
  - Snapshot guarantee: copies are snapshots taken at session start; a thread's writes to them never reach the user's Pi agent dir
- Links or copies:
  - `agentDirEntries`: large or live directories that must be shared (e.g. `factory`)
  - `agentDirFiles`: config an extension must own as regular files; symlinked config breaks extensions that refuse symlinked paths or replace files atomically
- `settingsKeys`: keys copied from the user's Pi `settings.json` into the thread's settings; a missing one is skipped
- `codemode` (role file key `harness.pi-bare.codemode: true`): turns Pi's built-in codemode tool on for the session; off when absent, `invalid_input` when not a boolean (see "Codemode" under the Pi engine's "Limits")
- `withholdsSecrets`: the session's `bash` commands find no variable of the Pi process's launch environment that is not on the allow-list of `src/handedOnEnvironment.json`; on when absent, so it holds for all agent threads, also those without `extras` or an agent definition, from the next start of the engine service on; `invalid_input` when not a boolean. The Pi process keeps them for models and extensions, so this is no sandbox: a command can still read secret files or `/proc`. While it is on, the engine's `bash` replaces another extension's `bash` tool, also one that runs commands elsewhere, such as in a sandbox; shell tools of other names are not covered
- `slice`: systemd user slice (`a-b.slice`) the session's Pi process runs in, with all it starts; default the engine service's, ignored where the engine starts no scope, `invalid_input` for another name
- `agentDirEntries` and `settingsKeys` are validated in every `harness.<id>` block that holds them; files need not exist at load time
- `agentDirFiles` is not validated by `loadRole`; the adapter validates it at `createSession`

**Copies in a role file (`harness.<id>.agentDirCopies`)**
- A list of paths under the user's Pi agent dir, files or directories
- Kept unchanged (order kept) in the harness's extras (`Role.harnessExtras[<id>].agentDirCopies`); not a `PiExtras` field
- `completedDefinition` turns it into `agentDirFiles` (see "Completing the Pi extras" under "Places"); `runRole` does not resolve it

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

A thread's agent config (harness, model, thinking, system prompt, tools, MCP servers, skills, context files, harness extras) is merged from up to five places. `resolvePlace` reads them and answers one definition, the place every value came from, and a version for the snapshot rule.

### The five places

Lowest to highest precedence: `global` < `role` < `project` < `agent` < `thread`. The agent is no place file: a caller of `resolvePlace` gives it (see "Agents").

| Place | File | Read as |
| --- | --- | --- |
| `global` | `~/.config/agents/place.md` (fixed path; a symlink is fine) | the bytes on disk, symlink followed; missing file: no global layer |
| `role` | the role file a layer picks with `role:`, plus its `include:` chain, base first | on disk; a role file inside the project's repo picked by the project file (and every file of its chain inside that repo): from the default branch commit |
| `project` | `.agents/place.md` in the nearest folder from the thread's cwd upward, at most up to the repo root | as committed on the repo's default branch (`git show`), never the working tree; only that one nearest file |
| `agent` | the agent `options.agent` names, asked of its registry (see "Agents") | anew at each call |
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
- Every role-file field except `name`, `include` and `categories_findings_additional`, plus `role`
- `defaults` optional and partial (e.g. only `model`)
- An empty body sets no system prompt

The frontmatter stands between two `---` lines, which may end in blanks. Role, place and agent files and skills are split by this one rule.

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
- `harness.<id>` extras stay as written in a `ResolvedPlace`: no path in them is rewritten until they are completed for the engine (see "Completing the Pi extras")

### Merge rules

**Nearest wins** (the highest layer that sets it)
- `defaults.harness`, `defaults.model`, `defaults.thinking`
- `worktree`: no layer sets it: `false`
  - It is not under `defaults` and not hideable (`hide` has no key for it): a higher layer overrides a lower `worktree: true` with `worktree: false`
- The system prompt (a non-empty body)
- Every key of `harness.<id>` extras whose value is not a list (e.g. `slice`)

**Additive** (lower layers first, each layer in file order)
- `tools`, `mcpServers`, `serverTools` (per server), `skills`, `contextFiles`, `harness.<id>.contextFiles`
- Every key of `harness.<id>` extras whose value is a list in every layer that sets it (Pi `extensions`, `agentDirEntries`, `agentDirCopies`, `settingsKeys`)
- A repeated item (same identity, see below) keeps its first position and takes the highest layer's value, e.g. an MCP server redefined under the same name

**Harness blocks**
- A `harness.<id>` block that is not a mapping is one opaque value: when any layer's block for that harness is not a mapping, the highest layer's block wins whole
- Only the resolved harness's extras reach the definition

**An MCP server's tools**
- `McpServer.tools`: only these of the server's tools reach the agent, by the tool's own MCP name; absent: all, `[]`: none
- A server of thread deviations can carry `tools`; a place or role file cannot write it on a server (`unknown field`)
- `mcpTools: { <server>: [...] }` (deviations and agent layers only) limits the merged server of that name, whichever layer brought it, also a server written in a place or role file
  - The highest layer naming the server wins, and its list replaces the server's own `tools`, also one of a higher layer's server
  - A server the thread does not have: no effect; for an agent's entry it is an `unapplied` issue
- On Pi a listed name holding `*` is left out, as Pi would read it as a pattern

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
- `"*"` in `tools`, `mcpServers`, `skills` or a server's list of `serverTools` hides every item inherited there; what the hiding layer lists itself stays
  - It works in place files and role files for `tools`, `mcpServers`, `skills` and `serverTools`
  - In `contextFiles` only an agent or thread deviations can use it (a file takes only `role:` and `workspace:` entries); in `harness` it is an ordinary item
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
- `defaults`: a role file with `include` may leave it out or give it partially; the chain as a whole must set `defaults.harness` and `defaults.model`, else `RoleError` `invalid` (also when a place would set them). A role file without `include` sets both
- `name`: each file's own, matching its file stem
- `categories_findings_additional`: a map of finding category to one sentence, a key of role files only (a place file refuses it)
  - The chain's maps add up; `loadRole` answers `Role.categoriesFindingsAdditional`, absent when no file sets the key
  - `RoleError` `invalid`: the same name in two files of the chain, a blank name or sentence, an empty map, a value that is no map
  - The bridge only reads and checks it: its meaning is the caller's
- `worktree`: a role file at any position of the chain can carry it (see "Place file format"); `loadRole` answers `Role.worktree` as the chain's nearest value, absent when no file of the chain sets it
  - `loadRole` only reports it: the caller decides about a workspace; a higher place can override it (see "Merge rules")
- `hide`: removes items of the base (and of lower places, i.e. the global file), by the rules above
- The body: nearest non-empty wins, so the reviewer's body replaces the coder's
- `loadRole` returns the merged chain, so existing `loadRole` / `runRole` callers get templates without change
  - Its lists are the chain's merged lists (`contextFiles` the chain's global ones, `harnessContextFiles` the per-harness ones)
  - `Role.hide`: what the chain hides of lower places; a `Role` written as a literal needs none
  - `loadRole` knows no workspace: it compares `workspace:` context files by their relative path
- A place picks a role with `role: <path>` (relative to the place file's folder, `~` allowed); `ThreadDeviations.role` takes an absolute path

### Context file order

- Per place in precedence order (global, role, project, agent, thread; the role chain is one place, its files base first):
  1. that place's global `contextFiles`
  2. then its `harness.<h>.contextFiles` for the resolved harness `h`
- Nothing is added implicitly: no automatic `<cwd>/AGENTS.md`; a layer that wants it lists `workspace:AGENTS.md`

### `resolvePlace`

```ts
import { completedDefinition, resolvePlace, PlaceError, type ResolvedPlace } from "harness-bridge";

const place = await resolvePlace("/work/repo/pkg", {
  model: "some-model",                // thread deviations: paths absolute, same merge rules as a file layer
  hide: { tools: ["bash"] },
});

// Grants: the caller issues them from place.serverTools (servers: its running tool servers by name)
// and appends them after the layers' own MCP servers
const grants = Object.entries(place.serverTools).map(([name, tools]) => servers[name].issue({ role: "coder", tools }));
const definition = await completedDefinition(place);
const session = await engine.createSession({
  agent: { ...definition, mcpServers: [...definition.mcpServers, ...grants.map((g) => g.mcpServer)] },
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
| `definition` | the `AgentDefinition` without tool server grants: `mcpServers` holds the layers' own only, `extras` are as written |
| `serverTools` | tool names per tool server, merged; the caller issues grants and appends each `grant.mcpServer` after `definition.mcpServers` |
| `provenance` | every value of `definition`, harness, model, thinking, worktree and every hidden item, with its place |
| `layers` | the layers read (`PlaceSource`), in precedence order |
| `version` | the `ConfigVersion`; compare with `===` only |
| `agentName`, `issues` | the agent's name and what a person must know about it (`AgentIssue`); set only when `options.agent` was given |

**`PlaceSource`** (where a layer came from)
- `{ place: "global", path }`
- `{ place: "role", path, name }`: one per role file of the chain
- `{ place: "project", path, commit }`: `path` the file's absolute path in the checkout, `commit` the default branch commit read
- `{ place: "agent", id, version }`: once per agent, however many layers it has
- `{ place: "thread" }`

**`ThreadDeviations`** (the thread layer; every field optional)
- `role` (role file path), `harness`, `model`, `thinking`, `systemPrompt`
- `tools`, `mcpServers`, `serverTools`, `skills`, `contextFiles`
- `mcpTools: { [mcpServer]: string[] }`: only these tools of the merged MCP server of that name; the highest layer naming a server wins
- `hide`: a `PlaceHide`, the `hide` mapping above; its `contextFiles` are absolute paths (the `item` of a provenance entry) or `workspace:<path>`

**Options** (`ResolveOptions`)
- `globalFile`: the global place file; default `~/.config/agents/place.md`; `null`: no global layer
- `project`: look for a project file; default `true`
- `agent`: `{ ref, registry }`, merged above the project and below the thread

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
| The agent is unknown | `PlaceError` `not_found`, `path` the agent's id |
| The agent is invalid, or a prompt it names is missing or unreadable | `PlaceError` `invalid`, `path` the agent's id |
| git fails for another reason than "not a repo" / "no such path" | `PlaceError` `unreadable` |
| Problems in a role file or its chain | `RoleError`, as for `loadRole` (see "Role templates"); a non-boolean `worktree` is an `invalid` issue starting `worktree:` |

- `PlaceError` carries `code` (`not_found`, `invalid` or `unreadable`), `path` and `issues`
- `resolvePlace` never writes anything and never runs the engine

### Completing the Pi extras

`completedDefinition(place)` answers a `ResolvedPlace`'s definition with its extras as the Pi engine takes them. A caller of `resolvePlace` does it before `createSession` and `setAgent`.

- `extensions`: absolute paths; a leading `~` expanded, a relative path against the folder of the layer that listed it
  - A relative path no file listed rejects `EngineError` `invalid_input`
- `agentDirCopies`: replaced by `agentDirFiles`, the files read from `piAgentDir()` at the call
  - A directory gives every regular file under it, keyed by its path relative to the agent dir
  - A missing path is skipped; any other read failure rejects `invalid_input`
  - A copy that overlaps an `agentDirEntries` link is refused before any file is copied: by `resolvePlace` when one layer (thread deviations too) holds both; when only the merge of two layers brings them together, `resolvePlace` passes and `completedDefinition` or `copiedAgentDirFiles` rejects `invalid_input`
- Left to the caller: tool server grants, and a version that covers the copied files (`copiedAgentDirFiles(extras)` answers them; the config version does not)

### Config version

- A deterministic hash over:
  - the global file's bytes as on disk
  - each role file's bytes as read (committed for repo roles the project file picks)
  - the project file's bytes from the default branch
  - the agent, when one is given: its ref, content and layers in a canonical form, and the text of its context files (the prompts it names)
  - the deviations in a canonical form
- Changes when any of these change (so a changed `worktree` in any layer changes it): a new commit of the project file on the default branch bumps it
- Never changes for uncommitted edits, other branches, other worktrees, or the content of referenced files (context files other than an agent's, skills, extensions)
- `deviations` given as `{}` count as a (empty) thread layer, `undefined` as none: the two give different `layers` and `version`, so pass one consistently per thread

### Snapshot rule (the consumer's obligations)

1. At thread start: call `resolvePlace`, create the session from it, store `version` with the thread
2. Before each next turn, never during one: resolve again; only when `version !==` the stored one, apply the new definition (`setAgent`, see "Session setup and injected context") and model (`setModel`) and store the new version
3. Never re-resolve a running turn: harness-bridge does no live re-resolution

### `runRole` and places

- Only the role layer applies; no global or project file is read
  - An item a role lists twice (a context file in both its global and harness lists, a repeated tool or extras list item) is sent once, as items are deduplicated by identity
- `harness`, `model` and `thinking` of the run input win over the role's defaults
- The Pi extras are not completed: `agentDirCopies` are not copied, and the Pi engine refuses an `extensions` path that is not absolute (`~` is not expanded)
- Tool server grants are issued from the role's `serverTools`
- `worktree` is ignored: the run works in `workspace`; a caller that wants a workspace of its own reads `resolvePlace(...).worktree` (or `Role.worktree`) and passes that workspace

### `piAgentDir`

- `piAgentDir(env?)`: the user's Pi agent dir: `PI_CODING_AGENT_DIR` (a leading `~` expanded) when set and non-empty, else `~/.pi/agent`

## Library

`openLibrary({ directory? })` keeps installed agents, skills and connectors, by default in `~/.local/share/gigachad/library`. It takes content that already lies on disk; finding and downloading it is the caller's work. Types and what each operation promises: `src/library/types.ts`.

- **An item** is identified by its kind and the `catalogue` and `entry` of its origin; another `origin.version` updates it
- **A bundle** (an agent with skills and connectors) is one item; removing it takes along what no other item holds
- **Versions stay**: an update or a removal changes the lists only. A ref with a version keeps reading its agent, skill folder and connector, so old content is never cleaned up
- **Names**: a taken one gets a number (`checks-2`), and the bundle's agent names that one. Connectors of the same name (`-` and `_` count as equal) and connection are one connector
- **Formats** (`AgentFormat`) translate an outside agent file or folder into an agent. `openLibrary` reads Claude's plugin bundle and agent file. Skill folders and connectors need none

| On disk | Holds |
| --- | --- |
| `index.json` | what is and was installed, with the agents as translated at their install; replaced whole. Broken: every operation rejects `unavailable` (`readAgent`: `PlaceError` `unreadable`) |
| `content/<uuid>/` | one install's copy; never changed once the index names it |
| `library.lock` | the lock installs and removals of all processes take turns on; freed when its holder dies |

### Claude's agent file and bundle

**Agent file** (`*.md` with frontmatter)
- `name`, `description` and the body are required; the body is the prompt
- `model`, `effort` and `tools` become the agent's model, thinking and tools, with Claude's tool names translated. A field left out keeps the base's

**Bundle** (folder with `.claude-plugin/plugin.json`): one agent, with the bundle's skills and MCP servers

| Agent files in it | The agent's prompt | Model, thinking, tools |
| --- | --- | --- |
| one | that file's body; the bundle's description when the body is empty | that file's |
| several | the bundle's description, then each file's path and description, to be read when a task fits | the base's |
| none | the bundle's description | the base's |

- Commands are listed in the prompt in the same way
- A bundle without a description gets a sentence naming what it holds

**Refused** (`invalid_input`, the message is fit to show)
- An agent file without `name`, `description` or body; a `.md` file without frontmatter is of no known format
- A bundle without a readable `plugin.json` and a `name` in it, or with no agent, command, skill or connector usable here
- A bundle whose only agent file has unreadable frontmatter: the agent would run without its limits
- Unreadable frontmatter of a standalone agent file, or `tools` that are not names

**Unapplied** (installed anyway, each with a sentence for the owner)
- A field without effect here, a tool without a counterpart, a limit on a tool (`Bash(git:*)`: all of `bash` is given)
- An MCP server that cannot be a connector (e.g. `sse`, or more than one secret), and a server setting without effect
- What else a bundle holds (hooks, language servers, output styles, ...), once per kind
- Not facts about the bundle, such as its author or version: they have no effect in Claude either

**Model names**
- `inherit` or no `model`: the base's model
- Any other name is stored as an alias. The library does not know which models exist: the consumer resolves it through the registry's `modelOf` (see "Layers")
- Without `modelOf`, or for an alias it does not know, the base's model applies, with a `missing` issue

### Adding a format

An `AgentFormat` (`src/library/types.ts`) is a `read(path)`. A format is added in the package, for every consumer: a module in `src/library/`, listed in `claudeFormats.ts`. The formats are asked in order, and the first answer that is not null wins.

What the library expects of `read`:
- null for a path of another format; `EngineError` `invalid_input` for one of this format that cannot be used
- It only reads: no writes, nothing run, no network
- Every path it answers or writes into a prompt, skill or connector is absolute, resolved against the folder it is given, and lies inside it. At an install that folder is the library's own copy, which stays
- Skill names are unique, and so are connector names
- The agent's layers name only skills and connectors the format brings, under the names it brings them; the library renames and fixes their versions. Anything else named keeps no version
- `unapplied` holds everything of the source that has no effect here

## Agents

An agent is **who** a thread is: a name, a description, a prompt and optional layers. A role is **how** a thread runs.

| | Role | Agent |
| --- | --- | --- |
| Says | harness, model, worktree, harness extras, tools and so on | who the agent is: prompt, and optionally model, thinking, prompts, tools, skills, connectors |
| Sets harness and worktree | yes | no |
| Run by | `runRole`, or picked by a place (`role:`) | `resolvePlace` with `options.agent`; `runRole` takes it only as a role (`agentRole`) |

The agent is one more place, between project and thread: it needs a global file, role or project file (or the thread) that sets harness and model.

```ts
import { createAgentRegistry, ownAgentSource, resolvePlace, type AgentId } from "harness-bridge";
import { piAgentHarness } from "harness-bridge/pi";

const registry = createAgentRegistry({
  sources: [ownAgentSource()],
  harnesses: [piAgentHarness],
  serverTools: () => ({ docs: ["search"] }),   // every tool of the tool servers a tool list governs
});
const ref = await registry.current("own:reviewer" as AgentId);   // null: unknown
if (ref !== null) {
  const place = await resolvePlace(cwd, {}, { agent: { ref, registry } });
  // place.issues: what to tell the person
}
```

- `AgentId` is `<source id>:<name in that source>`; compare with `===`, only the registry splits it
- `AgentRef` is `{ id, version }`: `version: null` is read live (the owner's files), a fixed version always reads the same agent
- `registry.list()`: every agent of every source, in source order, then by name, with its issues
- `registry.current(id)`: the ref to start `id` with now
- `registry.resolve(ref, harness)`: what `resolvePlace` calls

### The owner's files

`ownAgentSource()` reads one `<name>.md` per agent from `~/.os/chezmoi/dot_agents/agents/` (option `directory`). It never writes, and reads anew at every call.

- `<name>` matches `[a-z0-9][a-z0-9-]*` and is the name part of the id (`own:<name>`); other files are ignored, a missing folder means no agents
- YAML frontmatter, the body is the agent's prompt
- `name` and `description` are required; every other key is a layer kind; a key without a value counts as absent
- In the file `model` is a string (with a `/`: a model id, else an alias), `skills` and `connectors` are lists of names
- The body may be empty only when `prompts` names at least one prompt

```markdown
---
name: Reviewer
description: Reads a change and says what is wrong with it
prompts: [core, code-quality]
tools: [read, grep, linear/list_issues]
connectors: [linear, notion]
skills: [de-slop]
---
Look at the diff first.
```

### One file, run alone

An application that ships its own agents reads each from a path and runs it with no role file:

```ts
import { agentRole, loadAgentFile, runRole } from "harness-bridge";

const agent = loadAgentFile(path);
const role = agentRole(agent, { path, defaults: { harness, model } });   // optional: serverTools
await runRole(engine, role, { workspace, task });
```

- `loadAgentFile` is synchronous; it parses and checks as `ownAgentSource` does
  - A missing, unreadable or invalid file throws `PlaceError` (`not_found`, `unreadable`, `invalid`): `path` is the file's absolute path, `issues` name every wrong field
- `agentRole` gives a role with the agent's name, prompt and `tools`, and nothing else
  - Refused with `PlaceError` `invalid`: no `tools` (there is no base to take them from), a tool that is not built in, and any layer beside `tools`

### Layers

A key left out means: what the places below (the base) have. `[]` is a value, not absence.

| Key | Set | Left out |
| --- | --- | --- |
| body (prompt) | becomes the system prompt, replacing the base's | an empty body keeps the base's |
| `model` | a model id, or an alias looked up with the registry's `modelOf` | the base's model |
| `thinking` | `off`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` | the base's |
| `prompts` | files of `~/.os/chezmoi/dot_agents/prompts/` (names without `.md`, option `promptsDirectory`), as context files in the order named. They replace the harness's global instructions file (Pi: `AGENTS.md` of `piAgentDir()`); the workspace's `AGENTS.md` stays. `[]` changes nothing | the base's context files, the global instructions file included |
| `tools` | exactly the listed built-in and tool server tools, also ones the base lacks; see below | the base's tools |
| `skills` | exactly the named skills, `[]` is none; from the first source that has the name | the base's skills |
| `connectors` | names connectors. Not built in: pass the `layerKind` of `connectorKinds` (see "Login kinds") as one of `kinds`, a registry without it reports `unapplied`. A connector brings all its tools unless `tools` names some of them | no connectors added |

**The tool list** is one flat list of names, matched exactly:
- `read`: a built-in tool of the harness, else a tool of a tool server (the registry's `serverTools`); the built-in one goes first
- `<connector>/<tool>`: one tool of an MCP server, by its own MCP name, split at the first `/` (see "An MCP server's tools")
- A connector without such an entry keeps all its tools, also with a `tools` list
- Tools of harness extras (Pi extensions) are not governed
- A thread's own `hide.tools` still applies on top

### Issues and errors

An issue (`AgentIssue`) does not stop the agent. `text` is one sentence ready to show; they are in `list()` and in `ResolvedPlace.issues`.

| `kind` | When |
| --- | --- |
| `missing` | a named skill or model alias is not available (also every alias when the registry has no `modelOf`): the agent runs without it, the base's model applies |
| `unapplied` | a field or name with no effect here: an unregistered layer kind (its value is kept), a tool nothing provides, tools named of a server the thread lacks (only from `resolvePlace`) |
| `sign_in` | a login is needed; no built-in kind reports it |

| Case | `PlaceError` (`path`: the agent's id) |
| --- | --- |
| Unknown ref | `not_found` |
| Invalid agent, or a prompt that does not exist or cannot be read | `invalid`, naming every problem |
| The agent's file exists but cannot be read | `unreadable` |

- `list()` logs and leaves out a broken file, agent or source; the others stay
- `current()` rejects for a broken owner's file instead of answering null

### How it merges

- The layers of all kinds are one place: what one hides, by name or `"*"`, never removes what another lists, whatever their order
- A kind never sees the base: to replace what the base has, it hides `"*"` and lists its own values
- The config version changes with the agent, the text of the prompts it names, its skills' paths and its connectors
- Without `options.agent`, `resolvePlace`, `runRole` and role files answer the same, the config version included

### Extending

All three are passed to `createAgentRegistry`; nothing else changes. Types and their exact contracts: `src/agents/types.ts`.

| Add | What to give | Rules |
| --- | --- | --- |
| a source (`sources`) | `AgentSource`: `id` (`[a-z]+`), `listAgents`, `readAgent`, `findSkill` | order is the lookup order for skills; leave broken agents out of `listAgents`; a source with versions answers null for `version: null`, one without answers null for a skill asked with a `version`; a fixed version stays readable after update or removal |
| a kind of layer (`kinds`) | `LayerKind`: `kind`, `parse`, `apply` | `parse` is pure and reports every problem; `apply` is read-only, needs no network and is fast (it runs to list agents), and answers `ThreadDeviations` plus issues. A repeated kind throws |
| a harness (`harnesses`) | `AgentHarness`: `id`, `builtinTools`, `globalInstructionFiles` | at least one; `list()` works out issues for the first; a harness not listed has no built-in tools and no global instructions |

For a kind:
- Do not set `harness` or `role` in its layer: the harness is settled before the registry is asked, so they have no effect
- Put prompts into `contextFiles`: an edited prompt then changes the config version

## Login kinds

A login kind makes one sort of thing that needs a login (a model provider, a connector) reachable for a sign-in flow that knows none of them: `src/logins/logins.ts`.

- A kind lists its logins, signs in and signs out; while it signs in it asks questions and shows a page or a device code through the `SignInInteraction` it is given
- It keeps the login where the harness keeps it, so one made in the harness's own terminal is listed too
- Its duties:
  - `list` uses no network and never starts a sign-in
  - The stored login is replaced only once the new one is complete; after a failure or the signal's abort the old one stays and nothing keeps listening
  - `SignInRefused` and `note` are shown as they are: never an answer, a key, a token or a service's raw reply
- `connectorKinds({ source, logins })` makes the kind `connector` and the agent layer kind `connectors` over a connector source and the harness's `ConnectorLogins`. Call it once per process: both kinds share what it learns
  - Exception to "no network": a `browser` connector without a login is asked once whether its server needs one. Callers wait 2 seconds at most; a failure counts as signed out and is asked again after a minute
  - A connector signed out or expired is left out of the thread and reported as the issue `sign_in`
- `connectorAt({ url, name? })` asks an address how it signs in and answers a connector ready to install, within 15 seconds
  - A server that refuses without announcing a browser sign-in gets a key as `Authorization: Bearer <key>`: a refusal does not name another header
  - `unavailable`: no MCP server answers there, or its sign-in service cannot be read
- `providerLogins()` of `harness-bridge/pi` is the kind `provider`, `claudeAccountLogin(store)` the kind `claude`, which hands a further Claude subscription's login to `store`; the flow over the kinds is the consumer's (gigachad-bot: `genai-host/src/logins.ts`)

## Session setup and injected context

Two operations of the engine contract (`Engine`, from `harness-bridge`): `setAgent` replaces what an existing session runs with, `injectContext` gives its agent a text the user did not send and shows the user one line about it.

### Replace a session's setup (`setAgent`)

`engine.setAgent(session, agent)` replaces the session's `AgentDefinition`, the one `createSession`'s `agent` set. Harness, model, thinking, workspace, title and history stay. gigachad's genai-host calls it when a thread's place changed.

```ts
// Before the next turn (see "Snapshot rule"):
const place = await resolvePlace(cwd, deviations);
if (place.version !== thread.placeVersion) {
  const definition = await completedDefinition(place);
  await engine.setAgent(session.id, {
    ...definition,
    mcpServers: [...definition.mcpServers, ...grants.map((g) => g.mcpServer)], // as at createSession
  });
  await engine.setModel(session.id, { model: place.model, thinking: place.thinking });
  thread.placeVersion = place.version;
}
```

- Input: an `AgentDefinition` exactly as `createSession` takes it: the place's `completedDefinition` with the tool server grants appended
- Validated as `createSession` validates it for the session's harness, before anything changes; on any rejection the session keeps its previous definition

  | Error | Case |
  | --- | --- |
  | `not_found` | no such session |
  | `unsupported`, with `field` and `harness` | a field the harness cannot apply |
  | `invalid_input` | a relative or unreadable context file, invalid Pi `extras` (`agentDirEntries`, `agentDirFiles`), anything else `createSession` refuses |

- When it takes effect:
  - Every start of the session's harness process after `setAgent` resolves loads the new definition
  - A process running at the call (an idle one not yet closed too) keeps its setup, MCP tokens included, until it ends: never interrupted or restarted
  - The Pi engine closes an idle process only when the new definition differs from the previous one in more than `extras.agentDirFiles`, or a context file's text changed since the process started
    - So changed copied files reach the session with its next process start and never cause one; a change of prompt, tools, skills, extensions or servers closes the idle process at once
  - `contextBreakdown` and `fork`'s copy read the new definition at once
  - Context files are read at the call, as at `createSession`
- An equal definition with unchanged context file texts changes nothing observable: no event, no restart, the harness's prompt unchanged
- No capability: every engine answers it. No read-back: the consumer owns the definition it sets

### Inject context (`injectContext`)

For a text the agent must get that the user did not write: a background process finished, a tool's background work has a result.

```ts
const result = await engine.injectContext(session.id, {
  text: "The build finished: 3 tests failed.\n<the failing tests>",
  summary: "Build finished with 3 failures",
  outcome: "warning",
  source: { kind: "process", name: "build" },
  react: true,
});
// result: { into: "running", turn } | { into: "started", turn } | { into: "idle" } | { into: "held" }
```

**Input (`InjectedContext`)**

| Field | Meaning |
| --- | --- |
| `text` | What the agent gets, verbatim; non-empty. An engine may wrap it with the source and the summary, in its own format |
| `summary` | One line for the user: non-empty, no `\n` or `\r` |
| `outcome` (`InjectionOutcome`) | How the user reads the summary: `info`, `success`, `warning` or `error` |
| `source` (`InjectionSource`) | `{ kind: "process", name }` a background process of the consumer, `{ kind: "toolServer", server }` a tool of a tool server, `{ kind: "consumer", name }` the consumer itself |
| `react` | Whether the agent has to react: on an idle session `true` starts a turn, `false` never does |
| `key` (optional) | The consumer's own id of this injection, non-empty, unique in the session: makes the call repeatable, see "Exactly once" |

**Where it goes (`InjectResult`)**

| Session | `react` | Answer | What happens |
| --- | --- | --- | --- |
| running (a turn is active) | either | `{ into: "running", turn }` | Added between the agent's steps of that turn; the turn is neither ended nor restarted; the item's `turn` is that turn |
| idle or failed | `true` | `{ into: "started", turn }` | Starts a turn whose first item is the injection (no `user` item); a turn like any other: `turn.started` / `turn.ended`, `awaitTurn`, run hooks, `removeTurn` |
| idle or failed | `false`, harness declares `idleContext` | `{ into: "idle" }` | Added to the conversation without a turn; the agent gets it at its next turn, before that turn's message; the item's `turn` names no started turn |
| idle or failed | `false`, no `idleContext` | rejects `unsupported`, capability `idleContext` | Nothing added; retry with `react: true` |

**A running turn that ends before the agent read it**
- Ended by the user (`interrupt`): kept in the conversation without a turn, whatever `react` says; the agent reads it with the next turn. Never a turn right after a stop
- Ended any other way (by itself, by an error, by a harness exit): handled as on an idle session at that moment, so `react: true` starts a turn; without `idleContext`, `react: false` starts one too rather than being dropped
- An engine honours the interrupt case exactly when the harness declares `idleContext`. Without it an injection an interrupt or a harness exit overtakes may never reach the agent; its `context_injected` item stays in the transcript

**Exactly once (`key`)**: for a text that must neither get lost nor arrive twice, whichever process dies
- The call resolves only once the session's own stored conversation holds the injection. Into a running turn that takes until the harness took it, as long as a tool call runs
- Held already, also in a part that was rewound, folded or compacted: `{ into: "held" }`, nothing added
- A call with the `key` of an injection under way joins it and gets its answer
- After a rejection, whatever its code, the injection may or may not have been added: repeat the call with the same `key`, from any process
- Where an ended turn left it unread, the answer names where it ended up, e.g. `{ into: "idle" }` after an interrupt
- Rejects `outdated` while an engine service too old to know `key` runs

**Failures**, checked before anything is added
- `not_found`: no such session
- `unsupported`, capability `injectContext`: the session's harness does not declare it
- `invalid_input`: empty `text`, empty `summary`, a `summary` with a line break, or an empty `key`
- `unsupported`, capability `idleContext`: see the table

**The `context_injected` item**
- Exactly one per accepted call, with a `key` one per key: `{ type: "context_injected", text, summary, outcome, source, react, key? }`, the input's fields verbatim
- Live as `item.added` (and `item.updated` where an engine updates items) in the session scope, `events({ session })`; in `transcript` at its place in the conversation
- The all scope (`events({ all: true })`) carries no item: it shows an injection only through the `session.updated` of a turn it starts
- Never a user message: no `user` item, no `PendingMessage`, no `pending.updated` change for it
- A consumer's exhaustive switches over `TranscriptItem["type"]` and `InjectResult["into"]` need the new cases

**Capabilities** (per harness, from `harnesses()`)
- `injectContext`: `injectContext` works on the harness's sessions
- `idleContext`: `react: false` adds context to an idle session without a turn; it also keeps an injection an interrupt overtakes

### Send a message at most once (`sendOnce`)

For a sender that cannot know whether a send without an answer arrived: it repeats the call with the same `key` and compares nothing.

- `engine.sendOnce(session.id, { message, key })` answers `{ turn, isRepeat }`: a repeat adds nothing and answers the turn the first call started, whatever its message says and whether that turn still runs
- `engine.sentTurn(session.id, key)` answers that turn, or `null` while the conversation holds no message with the key; it changes nothing
- The key is held as long as the message is in the session's conversation, also across a restart of the engine; a rewind past the message frees it. A fork that holds the message holds its key and answers its own turn
- A rejected call may be repeated with the same key. A turn that ends before its message is stored, e.g. by an interrupt right at its start, rejects `unavailable` where `send` would answer an interrupted turn
- Needs no capability; a running engine service from before it rejects `outdated`
- On Pi the key lies in the turn marker of the session file (`data.messageKey`), so neither the conversation nor the model sees it

### Ask on the side (`btw`)

`btw` reuses the agent's entire context to create output on cached input, without adding to its conversation.

```ts
const result = await engine.btw(session.id, { message: [{ type: "text", text: "Write the commit message of your changes." }] });
// result: { status: "completed", text, output?, usage } | { status: "failed", reason, message, usage }
```

- For output the agent needs not remember: a commit message, a changelog entry, a title, a status summary. A decision or a finding it must act on goes through `send` or `injectContext`
- No tool runs, by design: an agent whose tools acted without a trace in its history would be surprised by its own changes. A model that calls one gives `failed` / `tool_call`
- `outputSchema` as in `send`, the value in `output`
- `usage` is in no turn's or session's usage: the caller counts it
- Cheap only while the provider's prompt cache is warm: a session at rest for long pays for its whole context again
- On Pi the request repeats the session's last one. In a process that sent none yet it is built from the session file, so what extensions edit in each request (a pruned context) is not applied

### Hand off (`handoff`)

`engine.handoff(session.id, { schema, message? })` gives the session's work as a value of `schema`; each harness decides how it asks its agent.

- `runRole` asks for no handoff: `RoleRun.handoff` is what `engine.awaitTurn` answers for the first turn
- On Pi it is a `btw`: the same limits apply
- `usage` is in no turn's usage: the caller counts it

### On Pi (`harness-bridge/pi`)

- `pi-bare` declares `injectContext` and `idleContext`: `react: false` on an idle session answers `{ into: "idle" }`, and an injection an interrupt overtakes is kept without a turn and read with the next one
- The agent gets `text` verbatim, unwrapped, as a Pi custom message (`harness-bridge.injected-context`) in the session file; a terminal Pi continuing the session shows it too
- An injection added to an idle session (either `react`) writes the session file, so it is refused `conflict` / `open_elsewhere` while a terminal Pi holds the session (see "Pi engine"); one into a running turn is not
- Which injections a running turn has not read yet is kept in the service's memory: a restart of the service forgets them. A call with a `key` then rejects `unavailable`; repeating it gives the injection once
- With a `key` the session file is the record: the key lies in the stored message's details, and every entry of the file counts
- With a `key`, a turn it started that ends without having stored it rejects `unavailable`; it is not started again by itself
- `setAgent` stores the definition in the service's state dir, never in the session file; it takes no lock, never waits for a running turn and is never refused `open_elsewhere`

## Pi engine (`harness-bridge/pi`)

The implementation of the engine contract. It runs Pi itself on Pi's own session files; a consumer connects with `connectPi` and does everything else through `Engine`.

Why the engine runs Pi as RPC child processes under its own service instead of using Pi's `SessionManager`, `RpcClient` or SDK, file by file, with the Pi behaviour it relies on: [`docs/pi-engine-audit.md`](docs/pi-engine-audit.md).

### Connect

```ts
import { connectPi } from "harness-bridge/pi";

const engine = await connectPi({
  agentDir: "/home/me/.pi/agent",                 // default: piAgentDir()
  stateDir: "/home/me/.pi/agent/harness-bridge",  // default: <agentDir>/harness-bridge
  piCommand: ["pi"],                              // default; tests pass the fake Pi
});
```

| Option | Default | Meaning |
| --- | --- | --- |
| `agentDir` | `piAgentDir()` | Pi's agent dir: its logins, models and settings |
| `sessionsDir` | `<agentDir>/sessions` | The session files below it are the engine's sessions, and new ones are created there. Another one needs a `stateDir` of its own: a service serves one sessions dir. Session files put there before the service starts are listed like its own |
| `stateDir` | `<agentDir>/harness-bridge` | The service's own state: event log, session setups, catalogue index, running turns, `service.log`. Never inside the sessions dir |
| `piCommand` | `["pi"]` | The argv that runs Pi, without Pi's own arguments |
| `runningServiceOnly` | none: start and replace | `{ waitMs }`: this client never starts or replaces the service, neither now nor at a reconnect. While none runs, connecting, calls and event subscriptions wait up to `waitMs` for one another process starts |
| `replaceOutdatedSources` | `false` | Replaces an idle service started from other sources than this process, as long as this process's sources are still those on disk (see "Replacement" below). Set it in one client per state dir only: clients of different checkouts would replace each other's service in turns. Connect with it right at the process's start, when its own sources are recorded. Without effect beside `runningServiceOnly` |
| `ownService` | none: the service outlives this process | `{ environment }`: a service this client starts is its own: it runs in this process's group, so whoever ends the group ends it too, and gets `environment` on top of this process's. gigachad-bot's genai-host uses it with `GIGACHAD_ENGINE_DIR` |

- Rejects `invalid_input` for an agent dir that is no directory, a state dir inside the sessions dir, an empty `piCommand`, or a running service of that state dir that serves another agent dir or sessions dir
- Rejects `unavailable` when the service cannot be reached or started, or with `runningServiceOnly` when none came up within `waitMs`

**The service**
- One long-lived process per state dir: it owns the Pi processes, one writer lock per session and the durable event log; clients talk to it over a unix socket (`<stateDir>/service.sock`, or `/tmp/harness-bridge-pi-<hash of the state dir>.sock` when that path is too long for a socket)
- It delivers an event at once and stores it in the background, so a slow disk delays no client. A failed write is only reported in `service.log`: its events are missing from later replays
- At its start it removes a session's event log not written to for 7 days, and then answers a session cursor from before that with `cursor_expired`. The all-scope log stays
- `connectPi` connects to the running service, or starts it detached with the client's own runtime (`process.execPath`); its output goes to `<stateDir>/service.log`
- Exactly one serves a state dir, however many start at once: it holds a lock the kernel frees when its process dies (an abstract unix socket, so Linux only, and seen only within one network namespace), from its start until its shutdown is complete, every event stored included. The others exit at once
- A client that needs a service while the previous one shuts down starts one again until it serves, for up to 15 s. A shutdown that hangs, also on a disk that does not answer, therefore blocks the state dir until its process is ended
- Who starts it: it lives in the cgroup of the process that started it, and a systemd unit with `KillMode=control-group` ends it with that process. A consumer that restarts this way connects with `runningServiceOnly` and leaves the start to a long-lived process. In gigachad-bot that is the keeper `genai-host/src/engine/piService.ts`; genai-host itself only uses a running service
- It outlives the client, unless it is the client's own (`ownService`) and their process group ends: `close()` closes this connection only; the service, its Pi processes and their turns keep running
- It keeps the environment and `piCommand` of the client that started it: a later client's `piCommand` does not change a running service
- Two consumers on one state dir see the same sessions and events
- Replacement: a client that meets an older service (a lower protocol version, or a method missing that the client serves) asks it to stop and starts its own. A service with a running turn refuses and stays in use until it is idle (see "Limits"). A client with `runningServiceOnly` uses the older service as it is; the methods that service lacks reject `outdated`
- A client older than the service uses it as it is and never replaces it. A method the service no longer has rejects `client_outdated`: only a restart of the client on the current version helps. This rests on `PROTOCOL_VERSION`, which every removal of a method raises
- Replacement after a code change: neither the protocol version nor the methods show a change inside the service, so without `replaceOutdatedSources` it keeps running the old code
  - The service reports a fingerprint of the sources it was started from: the `.ts` and `.json` files of this package's `src` and its extra service modules, not the installed packages
  - A client with the option compares it, instead of version and methods, with the fingerprint of its own process; a differing or missing one counts as older
  - A client whose own sources changed on disk replaces nothing and uses the running service on: during an update the tree may be incomplete or lack packages. So restart that client once the update is complete, packages included; it still starts a service when none runs
  - It compares when it connects, so a busy service is replaced by a later connect, once idle
- Pi processes: one per session while it works; an idle one is closed 30 minutes after it started or its last turn ended (Pi's cache warming window: Pi warms an idle session's prompt cache only in its living process), and at once by a `setAgent` that changes more than the copied files (`extras.agentDirFiles`) or finds a context file's text changed. The next turn starts a new one from the session file, with the session's current setup, extensions, settings and context files

**Durability**
- Restarting a consumer never ends a running turn; `events(scope, from)` with an earlier cursor continues with the next event, without gap or duplicate, as long as the service lives or is stopped in order
- A killed service may lose the events of its last moments, but never the end of a turn: when that was not stored yet, the next service ends the turn again, so a client may see `turn.ended` twice
- A crash of a Pi process or of the service ends the running turn `failed` / `error` with an `error` notice (at the latest when the service is up again); the session reads `failed`, and the next `send` continues it
  - After a crash of the service, a turn whose session file already holds its result ends with that result: without a notice when it is `completed` or `interrupted`, with the notice when it is `failed`
  - Messages still waiting are lost with either, unread injected context only with the service: `pending.updated` announces the empty list, and the notice, where there is one, says so
- Cursors stay valid across service restarts, or reject `cursor_expired`
- `events({ session })` without a cursor first gets each item of the message still being written, whole as `item.updated`: `transcript` leaves these items out
- `events({ session })` without a cursor also gets the session's still open dialogs after the live values, so another device or a reloaded page can answer them
- `events({ all: true })` carries `session.updated`, `session.deleted`, `dialog.requested` and `dialog.ended` of every session, so one stream tells which sessions wait for a dialog. A service of protocol version 3 or lower sends no dialog event there
- `events()` called without a cursor holds a subscription on the service from the call ("from now" is the call's now) until the stream is iterated and ended or the connection closes: a stream never iterated is held until `close()`

### Sessions are Pi's session files

- Every `*.jsonl` below the sessions dir (default `<agentDir>/sessions`) whose first line is a Pi session header is a session, also one a terminal Pi wrote. It is listed and continued in place, without import
- `SessionId` is the header's `id`, `harnessSessionId` the same; `workspace` is the header's `cwd`
- `createSession` writes a new file where Pi would: a folder per workspace below the sessions dir
- A file is only appended to, as Pi does, and never moved; only `moveSession` rewrites its header line. Only `deleteSession` removes one
- A session the engine ran continues in the terminal with `pi --session <file>` or Pi's resume picker (see "Limits" for a session open in both)
- What the engine adds to a file: a turn marker before each turn it starts (custom entry `harness-bridge.turn`, with the key of a `sendOnce`), a steer mark per steer Pi read (`harness-bridge.steer`), an end record per turn whose message Pi handled without a run, e.g. an extension command (`harness-bridge.turn-handled`; the turn reads completed), each injected context as a custom message (`harness-bridge.injected-context`), and a rewind record per `rewind` / `removeTurn` (`harness-bridge.rewind`)
- The engine's own Pi extensions are copied to `<stateDir>/extensions/` when the service starts, and every session loads those copies: changing the source files under a running service (a deploy) never mixes versions. They reach sessions with the next service start
- A session's setup (the `AgentDefinition` of `createSession` or `setAgent`) is stored in `<stateDir>/setups/<id>.json`, never in the session file. A session without one (started in a terminal) runs with what a terminal Pi would load for it
- Listing keeps an index in `<stateDir>/catalogue-index.json` and reads only files changed since its last look
- `archive` / `pin` marks and a session's visibility live in `<stateDir>/marks.json`, never in a session file: `list` shows them, also for a session open in a terminal Pi

### Hidden sessions

A program that runs agents for itself, e.g. subagents, creates them with `visibility: "hidden"` (`createSession`, `fork`, `runRole`), so a consumer that shows the user's sessions can leave them out: `list({ visibility: "listed" })`, or every summary whose `visibility` is `hidden` (one written by an older service has none and is listed).

- Hidden from its creation on: no event and no overlapping `list` shows the new session as listed
- `setVisibility(id, "listed")` turns it into a session like any other
- `list()` without `visibility` answers both kinds
- `search` finds both kinds, and hidden hits count towards its `limit`: a consumer narrows it with `sessions`, the ids it lists
- No access control: whoever knows the id reads, sends to and deletes a hidden session. Which user owns a session is the consumer's to record, and so is why it is hidden
- A running service too old to know visibility rejects `setVisibility` `outdated`; `createSession`, `fork` and `list` ignore the field there, so the session shows as listed

### Read-only sessions

`moveSession(id, folder, { readOnly: true })` lets a session read a folder it must not change; a move without `readOnly` makes it writable again. `SessionSummary.isReadOnly` tells which it is.

- Requires bubblewrap (`bwrap`) and GNU coreutils' `env` on the `PATH` of the service, and a kernel that allows unprivileged user namespaces. Without them no Pi process of the session starts and the turn fails `unavailable`, naming bubblewrap
- Every Pi process of the session runs under `bwrap` with the folder, its `.git` included, mounted read-only: tools, extensions and subagents fail with the system's read-only error. Every other path, the tools and the system prompt stay as they are
- Not covered: what a process outside Pi's process tree does on the agent's behalf, e.g. an MCP server or a systemd unit
- `bwrap` sets `no_new_privs`, so `sudo` does not work in such a session
- The mark is `readOnly: true` in the session file's header, beside `cwd`; a fork copies it. A terminal Pi ignores it
- A running service from before this option rejects the move `outdated`

### Capabilities

One harness, `pi-bare` (label `Pi`). Its models are those Pi's `get_available_models` lists, as `<provider>/<id>`.

Declared by `pi-bare` in `src/pi/wire/operations.ts`, one operation group each; a group with operations of its own has its handlers under `src/pi/service/`. Each passes the conformance suite on the fake Pi (`test/pi/conformance.test.ts`):

| Capability | Group | Operations |
| --- | --- | --- |
| `steer`, `queue` | `turnControl.ts` | `send` with `delivery: "steer"` / `"queue"`, `pendingMessages`, `takeBackPending`, `steerPending` (and the ungated `send`, `interrupt`, `awaitTurn`, `sessionUsage`) |
| `liveProgress` | `liveProgress.ts` | The live events `activity` and `tool.output` of `events`: never stored, a subscription starts with the current values |
| none | `sendOnce.ts` | `sendOnce`, `sentTurn` (see "Send a message at most once") |
| `images` | `images.ts` | images in `send`, `image` |
| `dialogs`, `statusItems` | `dialogs.ts` | `pendingDialogs`, `answerDialog`; extensions' status lines and notices as `status` / `notice` items |
| `commands` | `commands.ts` | `commands`, `runCommand`: Pi's extension commands, prompt templates and skills |
| `modelSwitch` | `modelSwitch.ts` | `setModel` |
| `modelRequests` | `modelRequests.ts` (requests read in `src/pi/transcriptItems.ts`) | `modelRequests`, `model.request` events: one per assistant message of a turn, also of sessions that ran before |
| `rename` | `rename.ts` | `rename`: Pi's own session name, also shown by a terminal Pi |
| `contextUsage` | `contextUsage.ts` | `contextUsage`, `contextBreakdown` |
| `contextFold`, `contextPrune` | no operation (records read in `src/pi/contextEdits.ts`) | `context_folded` / `context_pruned` items, live and stored |
| `injectContext`, `idleContext` | `injectedContext.ts` | `injectContext` (see "On Pi" under "Session setup and injected context") |
| `toolHooks` | `toolHooks.ts` (client side in `src/pi/runHooks.ts`) | `createSession` / `attachHooks` with `beforeTool`: the session's Pi processes load `src/pi/toolHookExtension.ts` for its whole life (also after `setAgent` and restarts); a call waits unrun while no connection holds the hook, and any failure leaves the tool unrun |
| `stepHooks` | `stepHooks.ts` (client side in `src/pi/runHooks.ts`) | `createSession` / `attachHooks` with `afterStep` (see "Step hook") |
| `archive`, `pin` | `marks.ts` (storage in `src/pi/marks.ts`) | `archive`, `pin`, and the marks in `list` |
| `visibility` | `visibility.ts` (storage in `src/pi/marks.ts`) | `setVisibility`, and hidden sessions in `createSession`, `fork` and `list` (see "Hidden sessions") |
| `search` | `search.ts` | `search` over the conversations of every session file |
| `checkpoints` | `checkpoints.ts` | `checkpoints`, `rewind`, `removeTurn`: the conversation only (see "Limits") |
| `fork` | `fork.ts` | `fork` |
| `delete` | `sessionDeletion.ts` | `deleteSession`, `requireDeletable` |
| `btw` | `btw.ts` (asked in Pi by `src/pi/piExtension.ts`) | `btw`, `handoff` (see "Ask on the side", "Hand off") |
| `structuredOutput` | no operation (request written by `turnControl.ts`; request and result in `src/pi/structuredOutput.ts`) | `send` with `outputSchema` |
| `toolLimit` | no operation (applied at launch by `src/pi/launch.ts`) | `createSession` / `setAgent` with `AgentDefinition.toolLimit` (tools outside it are neither declared nor callable) or a server listing `McpServer.tools`; an older service ignores both |
| `resourceUsage` | `resourceUsage.ts` (measured in `src/pi/piProcess.ts`) | `resourceUsage`: each Pi process runs in a systemd scope of its own (in the slice `PiExtras.slice` names, else the service's), which ends with the service's unit only where that unit ends its whole group (`KillMode`); figures are null where the service cannot start one |

Gated by no capability and built: `setAgent` (`setAgent.ts`), `moveSession` (`moveSession.ts`: an idle session's next turns run in another folder, with `{ readOnly: true }` without being able to change it, see "Read-only sessions"; rewrites the header line of its file), idle close and crash recovery (`lifecycle.ts`), and the run hook `onRunEnd` and `attachHooks` (client-side, `src/pi/runHooks.ts`).

Not declared: each operation rejects `EngineError` `unsupported` with the capability.

| Capability | Rejected | Why | Instead |
| --- | --- | --- | --- |
| `fileRestore` | `rewind` and a `removeTurn` that is no dry run, with `restoreFiles` true or omitted | not planned so far: Pi rewinds the conversation only | `restoreFiles: false`: the call changes the conversation only |

### Limits

**A session open in a terminal Pi**
- Pi leaves no lock on a session file, so the service estimates from the process list (Linux `/proc`, read anew at every write) which Pi process outside its own holds a session
- While one does, every operation that writes the session file rejects `conflict` with `conflict: "open_elsewhere"`; reading (`getSession`, `transcript`, `events`, `list`) works
- The refusal names the process id and working directory of that Pi, so the user can find and quit it; the next call after it ended is accepted, without a restart
- Missed: a terminal Pi that opened the session through its picker (`--resume`, `/resume`, `--continue`) and has not written to it yet
- Refused although the terminal is idle: a session last written by a terminal Pi still open in the session's directory
- When another writer appends during a running turn, the session gets a `warning` notice; no entry of either writer is lost. Before each turn the service reloads a file another writer changed

**Held in the service's memory; a service restart forgets them**
- Queued follow-up messages (`pendingMessages`)
- Open dialogs, status lines and notices (also the `error` notice of a crashed turn)
- Injected context a running turn has not read yet
- The latest context-usage report of Pi's context-usage extension: `contextBreakdown` is estimated until it reports again
- A gated session's tool calls waiting for a `beforeTool` decision

**Tool hooks (`beforeTool`)**
- The gate is stored with the session before the session is announced and holds for its life: also after `setAgent`, an idle close, a crash or a service restart
- A gated call waits, its tool not run, until some connection decides it, also one that attaches after the first was closed or lost. It ends undecided, its tool not run, when its turn ends or its Pi process exits
- A throwing `decide` denies the call
- A call's `writes`: the resolved `path` for `write` and `edit`, nothing for Pi's read-only built-ins, "unknown" for every other tool (bash, MCP, extension tools)
- `attachHooks` takes `AttachedRunHooks`: of `beforeTool` only `decide`, as which calls ask it was fixed at `createSession`. It requires `beforeTool` exactly on a gated session, else `invalid_input`
- A `createSession` whose run hooks cannot be registered deletes the session it just created and rejects with the registration error, so no session is left behind. If that `deleteSession` itself fails, the session stays and the caller sees only the registration error
- Deleting a session removes its tool gate and its waiting tool calls
- An allowance with `input` runs the tool with that input instead

**Step hook (`afterStep`)**
- Pi stops at its `turn_end` until the step is decided; a session without the hook is not held
- While a connection holds the hook, deciding has no time limit. A step no connection holds waits 5 minutes for one, then its turn ends `interrupted` as by `interrupt` (pending messages are dropped); `interrupt`, the Pi process exiting and `deleteSession` end it too
- `stop`: Pi 1.11 lets a handler at `turn_end` ask for more turns but not for an end, so the engine's extension records `harness-bridge.step-stop` and aborts the run without a model request. That record makes the turn read `completed`, and the empty aborted answer Pi writes counts nowhere (no item, model request or usage); any other abort reads `interrupted`
- Not seen: a tool result that ends the run by itself (an extension's `terminate`) still gets an `afterStep` call

**Rewind and removeTurn**
- They move the leaf of the session's tree with Pi's own tree navigation, inside the session's Pi process (one is started when none runs), then append the rewind record (one `custom` entry `harness-bridge.rewind`, data `{ request }`) so the move survives a reload. The transcript, the session list and the checkpoints ignore the record
- No line is removed: the abandoned turns stay in the session file on a branch off the active one, which Pi's `/tree` shows in the terminal. Everything the engine reads (`transcript`, `checkpoints`, `list`, `search`, ...) follows the active branch only
- Checkpoints are read from the active branch, one per ended turn, nothing stored: a terminal Pi's turns have them too
- A running turn rejects `conflict`; a session open in a terminal Pi rejects `open_elsewhere` as every write

**Fork**
- The service writes the fork as Pi's own fork writes one: a new session file beside the source's, its header naming the source (`parentSession`), then the source's active branch up to the end of a turn, entries unchanged. Pi opens it as a fork of the source
- Cut at the end of the checkpoint's turn, else of the last ended turn: forking while a turn runs is allowed and never copies a part of it. A source without an ended turn forks into an empty conversation with the source's setup
- The fork has a new id, the source's stored setup and the model and thinking level at the cut: a model the source switched to after the cut is not the fork's
- Not copied: the source's marks and its `beforeTool` gate. A fork of a gated session is not gated: its tool calls run without a decision
- The source is unchanged; a source held by a terminal Pi rejects `conflict` / `open_elsewhere`. Deleting the source leaves the fork usable

**Marks, deletion, search**
- Marks are kept in `<stateDir>/marks.json`: another state dir sees none, and a session continued in the terminal keeps them
- `deleteSession` interrupts a running turn, then removes the session file, its setup, marks, tool gate and what the service keeps of it; the workspace and its forks stay. A session held by a terminal Pi is refused `open_elsewhere` with its running turn and pending messages untouched; only a Pi that opens it while the turn is being interrupted finds the turn ended and the file kept
- `requireDeletable` answers whether `deleteSession` would be refused now, without interrupting or changing anything; it is no reservation, `deleteSession` checks again
- `search` keeps no index: each call has ripgrep (`rg`, needed on the service's `PATH`, else the search rejects `unavailable`) name the session files whose raw text holds the query, then parses only those, newest first. `rg` 16.0.0 folds no case for 56 letters of Unicode 16 and 17. Its memory peaks with the largest matching file, not with the number of files or matches. Sessions a terminal Pi wrote are found too
- `search` answers newest session first, at most one match per session (the first matching text of its conversation). Case-insensitive and literal, over the user and assistant text of the active branch only (a message sent with an output schema by what the user sent, not by the schema instructions). The query is trimmed and must be 2 to 200 characters, at most 50 matches, else `invalid_input`. `workspace` and `sessions` narrow the sessions before that limit applies; an empty `sessions` matches nothing

**Structured output**
- `send` with an `outputSchema` asks the agent to end the turn with the JSON value as its final message; that text is validated against the schema once, with no retry. Invalid or missing JSON ends the turn `failed` (`output_invalid` / `output_missing`)
- The schema travels in the turn's user message, so the result is read from the session file alone and stays the same after a service restart

**What a tool shows people**
- A `tool_result` item's optional `card` is what the tool offers people to show in place of `output`: opaque JSON the agent never reads, its shape agreed between the tool and the consumer
- On Pi: the `card` of an extension tool's result `details`, when it is not `null`; the other details, `patch` (the item's `diff`) aside, are dropped
- A tool of a tool server gives no `card`: its result reaches the agent's harness as text, images and structured content only
- A service started before the field existed sends none: show `output` whenever `card` is absent

**Codemode (`extras.codemode`)**
- On: Pi starts with its built-in `codemode` extension and the `codemode` tool; a script reaches the setup's built-in tools, its MCP servers' tools and its extensions' tools, never a built-in the setup leaves out. Off: the extension is never loaded
- A call a script makes (a nested call) shows as a `tool_call` and, once it finished, a `tool_result` item whose `parentCallId` is the script call's `callId`, between the script's `tool_call` and `tool_result` items. The agent's own calls carry no `parentCallId`
- Read from the record Pi keeps on the script's tool result, live too: nested items appear when the script ends, not while it runs. Kept: name, arguments (`input` is `null` when Pi kept only their size), ok or error and the error text (`output` is empty for a success). Lost: the nested results' output; calls beyond Pi's 256 per script
- Usage: what a script used (its nested calls and `models.*`) counts once, in the turn's usage; never in the context usage
- `beforeTool` sees the script call itself (`name: "codemode"`, `input: { code }`, `writes: []`) and each nested call by the usual rule, with its own `writes` and `parentCallId`; a denied nested call does not run

**Context usage**
- Reported (not estimated) parts of `contextBreakdown` show only after Pi's context-usage extension sent its widget in the conversation's current turn. The widget is kept in the service's memory: after a new turn (by the service or a terminal Pi) or a service restart the parts are estimated until the extension sends one again
- A `setAgent` or a compaction inside the same turn does not drop the widget: until the next turn, reported parts may describe the previous setup or the context before the compaction
- A session without a stored setup (started in a terminal) has its parts named by the widget alone; without one, all its tokens count as `conversation`
- A compaction (also one in a running Pi process) drops `contextUsage` to 0 used tokens until the next assistant message reports usage
- The model list, asked of Pi once per service, as it starts: a model added to Pi later shows once the service was restarted or replaced

**Setup and models**
- The model list is asked of a Pi that loads the user's own extensions, while a session with a setup runs without them: a model one of those extensions adds is listed and accepted, but can fail when such a session's Pi starts with it

**After an update of harness-bridge**
- A client meeting the older running service replaces it only once it runs no turn; until then the operations the old service lacks reject `outdated`, and `harnesses()` may answer that service's older capabilities

**Streaming**
- A streaming message grows in steps: at most one update of an item per 250 ms (a new item shows at once; the final items always)
  - Text that only grew arrives as `item.appended`, which holds what was added. Any other change arrives as `item.updated` with the whole item, among them a tool call's arguments, the longer the rarer
  - Once the message ended, also by an interrupt or a crash of its Pi process, each item that had an `item.appended` arrives once more whole as `item.updated`: a consumer that ignores `item.appended` still ends with the right item. Only a crash of the service leaves that out
- A streamed part that an interrupt cuts away from the final message stays visible in the live events until the transcript is read again

**Reading a large session**
- Measured on a generated session file of 43.3 MB (26,004 entries, 32,505 items): opening it takes about 150 to 170 ms warm (read 21 ms, parse 106 ms); that one open yields the first transcript page, the last page and the context usage
- There is no index or cache of a conversation: every `transcript` page, `sessionUsage`, `contextUsage`, `contextBreakdown` and `image` call on a session without a running turn reads and parses its file again (during a turn they are answered from the running Pi's conversation)

**Tests**
- Every test runs on the fake Pi (`test/support/fakePi.ts`, Pi's RPC mode scripted by directives); none runs a real Pi or model

## Tool server kit (`harness-bridge/tools`)

A consumer hands its tools to one server. It serves them as one MCP server over loopback HTTP (`127.0.0.1`) to every thread of every harness (Pi, Claude Code, Codex). Each thread gets its own bearer token, which decides the tools it sees.

- Built on the engine contract only: the kit imports nothing of an engine adapter
- `@modelcontextprotocol/sdk` is loaded only by this entry, except that `connectorKinds` and `connectorAt` import its client when they first ask a server whether it needs a login. `harness-bridge`, `harness-bridge/pi` and `harness-bridge/conformance` reach the kit with `import type` only, so a consumer of the adapter alone never loads the SDK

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
    // context: { session, role, signal }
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
  // messagePools: pools,           // optional, delivers their messages to sessions, see .docs/message-pools.md
});
server.url; // "http://127.0.0.1:<port>"
```

What a tool gets and returns:

| Part | Meaning |
| --- | --- |
| `context.session` | Issued token: the engine session it is bound to. Fixed token: the id the caller named |
| `context.role` | The role the token was issued or configured for |
| `context.signal` | Aborts when the caller cancels the call (Pi's Stop), when its HTTP request ends before the result, and on `server.close()` |
| `ToolResult.text` | What the model gets |
| `ToolResult.images` | Images the model gets after `text` |
| `ToolResult.structured` | Data for the calling program, as MCP `structuredContent`. Some harnesses give it to their model instead of `text`: set it only for callers known to read it |
| `ToolResult.isError` | Marks the result as failed; `false` when left out |

- A `call` that throws answers `isError: true` with the error's message as text
- `Tool.listingFor(role, session)`, when set, gives the description and input schema a token is listed, at once or as a promise
  - `session`: the engine session an issued token is bound to; `undefined` for a fixed token
- `Tool.inOrder`: the calls one thread makes of the tools marked so run one after another, in the order the model wrote them
  - They arrive in any order; the JSON-RPC ids keep the order, which relies on a client numbering its requests consecutively in send order, as Pi's does
  - Unmarked tools and other threads never wait; a marked call waits at most 2 s for a missing id and 60 s for a running call
  - A cancelled or revoked call that still waits never runs
- The server sets no idle or request timeout: a call may block as long as its tool waits
- A client may still give up on a long call by its own timeout (Pi's MCP client after 60 s)
  - The server sends it a progress notification every `progressIntervalMs` (option of `createToolServer`, default 15 s), but only when the client passed a progress token with the call
  - The client's timeout must restart on progress, as Pi's does
- A `notifications/cancelled` ends only a call of the same token and session
  - A fixed-token client must name the session on it as on its calls: per connection by the header, or in the notification's `_meta`
  - When two processes of one session run a call under the same request id, neither is ended: the server cannot tell which was meant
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
4. After `createSession`: `grant.bind(session.id)` on every grant. When `createSession`, a bind or the first `send` rejects, every grant is revoked and the rejection passes unchanged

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
- `grant.revoke()` drops the token, bound or not; call it when `createSession`, the bind or the first `send` rejects

### End a session

- `await server.revoke(session.id)` drops every token bound to that session; a session without one is a no-op
- Call it when the consumer ends the session (a finished factory run, a deleted thread). The kit follows no engine events: the engine contract has no session end yet
- `server.close()` stops listening, ends open event streams and aborts running calls' `signal`; idempotent. Bound tokens stay in `statePath`

### Tokens across restarts (`statePath`)

- The Pi engine keeps a session's setup, token included, across restarts. Without `statePath` tokens live in memory only, so every existing thread loses its tools when the consumer restarts
- With `statePath` the bound issued tokens (`token`, `session`, `role`, `tools`) are written to that JSON file (mode 0600) on every `bind` and revoke, and read back by `createToolServer`
- A missing file is an empty state; an unreadable or malformed one rejects `createToolServer` with `invalid_input`
- `createToolServer` returns a `RunningToolServer`, a `ToolServer` that also names every tool it can serve (`server.toolNames`) and answers for its bound grants: `server.latestGrant(session.id)` names the role, tools and MCP entry of the grant last bound to a session, also one bound before the restart; `undefined` for a session without one. With it a consumer renews a thread's definition without storing tokens itself. The state file's shape is the kit's own
- The MCP side is stateless (no `Mcp-Session-Id`), so a thread's client goes on calling with its token after the restart

### Wake a session from a tool

```ts
async call(input, context) {
  void waitForReview(input).then(() => server.wake(context.session, "review landed: call await_review again"));
  return { text: "waiting for the review" };
}
```

- `server.wake(session, { text, summary, react })` (`WakeContext`) wakes with more than one line: the agent gets `text` whole, the user sees `summary`. `react: false` starts no turn on an idle session: the agent reads the text at its next one
  - Harness without `idleContext`: sent as `react: true`. Without `injectContext`: `text` is the steer. A terminal client's stream gets `summary` as its line
  - With a `key` the wake can be repeated: it is always an `injectContext` call with that key, also for a session without a token, and rejects where the engine cannot inject
- A consumer that binds tokens to session ids of its own passes `engineSessionOf(session)` to `createToolServer`: its wakes then address the engine's id it answers
- `line` (and `summary`) is one line (no line break) of 1 to 500 characters; otherwise `wake` rejects `EngineError` `invalid_input` and nothing is sent
- A session with a bound issued token, chosen by the capabilities of the session's harness (`getSession`, `harnesses`):
  - Harness declaring `injectContext`: `engine.injectContext(session, { text: line, summary: line, outcome: "info", source: { kind: "toolServer", server: server.name }, react: true })`. A running turn gets it between the agent's steps, an idle session starts a turn with it; a user's interrupt keeps it in the conversation
  - Any other harness: `engine.send(session, { message: [{ type: "text", text: line }], delivery: "steer" })`. A steer joins the running turn; on an idle session it starts one
  - An `EngineError` of these calls rejects `wake` unchanged
- Any other session id (a terminal client's): the line goes to that session's event stream, the engine is not called
- What the user sees: with `injectContext` one `context_injected` item (no `user` item, no pending message; see "Inject context"); with a steer a `user` item of the steered turn and a pending steer until the agent reads it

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
- The session id is whatever the client chooses; `context.session` gets it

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
```

- Without a cursor the stream starts at the moment of the request
- With `Last-Event-ID` it first yields every later entry of that session once, in order, then goes on live
- The server keeps the last 1000 entries per session in memory. A cursor of another run of the server, or one older than the kept entries, answers `410`: connect again without a cursor (entries in between are lost)
- Several clients may read one session's stream; each gets every entry
- On a `wake` event the client starts or steers its own turn with the line

**5. Messages of the message pools** (only with the option `messagePools`)

```
event: message
data: {"id":"<message id>","text":"<all the agent gets>","summary":"<one line for people>"}
```

- It has no `id:` line: the client's cursor does not move with it. It lies in the message store, so a restart of the server does not lose it
- The oldest undelivered message comes whenever a stream opens and, with one open, as soon as it is stored. The next one follows once it is confirmed
- It comes again until confirmed: at every repeat of the delivery (30 s) and on every new stream. The client keeps the id with the message in its session and never hands a message it holds, or already handed over, to its agent again
- `data` may gain fields: ignore those you do not know
- `POST /sessions/<sessionId>/messages/<messageId>/confirm`, without a body, makes it delivered. Call it only once the session itself holds the message, so that a crash of the client does not lose it

| Answer to the confirmation | Client |
| --- | --- |
| `204`: recorded, also when it already was | done |
| `404`: no message of this session, or it went back to its sender | stop confirming |
| Anything else, or no connection: not recorded, e.g. `500` while the pools are closed | repeat |

### HTTP surface

Every request authenticates with `Authorization: Bearer <token>` before anything else; a missing, unknown, unbound or revoked token answers 401.

| Route | Answer |
| --- | --- |
| `POST /mcp` | MCP over Streamable HTTP (the SDK's transport), stateless; `GET`/`DELETE` answer 405 |
| `GET /sessions/<sessionId>/events` | The session's wake lines and pool messages, fixed tokens only |
| `POST /sessions/<sessionId>/messages/<messageId>/confirm` | Records a pool message as delivered, fixed tokens only; `404` for a server without `messagePools` |

On `/mcp`:

- A client sends `Accept: application/json, text/event-stream` and `Content-Type: application/json`, one JSON-RPC message per request: `initialize`, then `notifications/initialized`, then requests. An answer arrives as `application/json` or as a `message` event of `text/event-stream`: read both
- `initialize` answers `capabilities: { tools: {} }` and `serverInfo.name` = the server's `name`
- `tools/list` lists exactly the token's tools, in the order of `options.tools`
- `tools/call` of a tool outside the token's tools: JSON-RPC error `-32602`, no tool runs
- An issued token's session is always its bound one: `_meta` and the session header are ignored

### Known limits

- `engine.fork` copies the source's definition: a fork calls with its source's token and resolves to the source's session
- No session end in the engine contract yet: the consumer must call `server.revoke(session)` itself
- Event stream entries live in memory only: after a restart of the consumer every cursor answers 410

## Subagents (`harness-bridge/subagents`)

A session (the parent) starts hidden sessions for one task each. `openSubagents` queues and follows them and gives the parent their reports.

- **The host decides** what a subagent is: `start` takes its whole agent definition, model and folder
- **Reports**: added to the parent's conversation without starting a turn; the one that leaves none of the parent's subagents queued or running starts one. All of a parent's subagents are one group. A long report is cut and names the file with the whole text
- **Ended** means completed, failed or cancelled, so a failure never holds back the wake-up. A run that cannot start while the engine answers is failed after a few attempts; an unreachable engine is waited for
- **Limit**: `RUNNING_LIMIT` per parent, not per host; further ones queue
- **Restart**: everything is stored before `start` answers; the next `openSubagents` on the same `statePath` follows the running ones on. When the engine's own service ends, their turns fail and are reported so
- **Deleted parent**: `forgetAll` cancels its subagents and removes them with their sessions and reports, as does a report whose parent is `not_found`. `cancelAll` keeps them, for one put away
- **One opener per `statePath`** across processes, as for message pools

## Message pools (`harness-bridge/message-pools`)

Agents that share a pool message each other through one tool; harness-bridge stores and delivers the messages. What a pool is, what is guaranteed and what a host provides: [.docs/message-pools.md](.docs/message-pools.md).

## Conformance suite (`harness-bridge/conformance`)

`runConformance(subject)` registers the `bun:test` suites an engine implementation must pass. `harness-bridge/pi` runs them in `test/pi/conformance.test.ts` with its own `ConformanceSubject`.

```ts
import { runConformance } from "harness-bridge/conformance";

runConformance({
  name: "pi",                                   // prefixes the suites' names
  connect: () => connectMyEngine(),             // one engine per suite, closed after it
  stopEngine: () => stopMyService(),            // the next connect starts it anew
  harness: "pi-bare" as HarnessId,
  model: "fake/model" as ModelId,
  workspace: createWorkspace,                   // a fresh git repository with one commit, per call
  scenarios: { slowReply, reasoning, toolCall, writeFile, fail, busy, reportUsage, reply, loadedDefinition /* , optional ones */ },
  toolNames: { read: "read", write: "write" /* ... */ },
  reportsTurnUsage: true,
  closeIdleProcess: (session) => endIdleProcess(session), // optional, see below
});
```

**What the suites assert**
- Only what `src/contract.ts` states (its types and doc comments), through the `Engine` contract only
- Each test is gated on the capabilities `harnesses()` lists for `subject.harness`; a test of a capability the harness does not declare passes by returning early
- Behaviour only the Pi engine has is tested under `test/pi/`, not by the suites
- A limit the contract allows a harness is a declared subject field, never a check of the implementation's name

**What a subject provides** (the fields' meanings are the doc comments of `src/conformance/subject.ts`)
- Always: `name`, `connect`, `stopEngine`, `harness`, `model`, `workspace`, `toolNames`, `reportsTurnUsage`, and the scenarios `slowReply`, `reasoning`, `toolCall`, `writeFile`, `fail`, `busy`, `reportUsage`, `reply`, `loadedDefinition`
  - A scenario is the text of one user message that makes the subject's harness run a scripted turn
- Optional, each needed by the suite or capability its doc comment names (e.g. `readFile` with `toolHooks`, `commands` with `commands`); without one that suite's checks are skipped
  - The Pi subject is typed to provide every optional part, so one lost by accident fails the type check

| Optional part | Used by | Without it |
| --- | --- | --- |
| `closeIdleProcess(session)` | `setAgent`: a session that already ran loads the new definition at its next process | That check is skipped; the check on a session that has not run yet (read with `loadedDefinition`) still runs. The Pi subject provides it by moving the session to the workspace it already has, which closes the idle process |
| `revealSteer` | `injectContext`: what the agent got of an injection into a running turn | The running turn is `holdSteer` or `busy`; only the answer, the item and the events are checked |
| `revealPrompt` | `injectContext`: what the agent got of an injection that started a turn | The started turn is `slowReply`; only the answer, the item and the events are checked |
| `revealInjectedContext` | `injectContext` with `idleContext`: the injected texts the harness holds at a later turn (JSON array, oldest first, each as received, wrapping included) | Every check runs but the reading of what the agent holds |

- The `setAgent` suite also checks with the harness's capabilities: `fork` (a fork loads the new definition), `contextUsage` (`contextBreakdown` names the new context files), `toolHooks` (a session created with `beforeTool` stays gated)
- The file restore of `rewind` and `removeTurn` is asserted for no harness. A harness declaring `checkpoints` runs the conversation checks with `restoreFiles: false`; one without `fileRestore` is also checked to reject a file-restoring call `unsupported` / `fileRestore` with nothing changed
- An injection a turn's interrupt overtakes is asserted only for a harness declaring `idleContext` (today the Pi engine's `pi-bare`): it starts no turn and reaches the next turn once
- Tests never reach a real model: a Pi subject runs `test/support/fakePi.ts`, a stand-in for the Pi CLI in its RPC mode, scripted by `<fake-pi>` directives. agent-factory's tests run it too, so what they use of it stays
  - Its `revealInjectedContext` directive answers the texts of the active branch's `harness-bridge.injected-context` custom messages (the Pi engine's stored injected context)
