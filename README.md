# harness-bridge

The only seam between gigachad-bot / agent-factory and an agent engine (today the private t3code fork).

- `harness-bridge`: the engine contract (`Engine`, its types, `EngineError`) and the role API (`loadRole`, `runRole`), whose role files are documented under "Role files" below
- `harness-bridge/t3`: the adapter answering that contract on the t3 fork (`connectT3`)
- `harness-bridge/tools`: the tool server kit, documented below
- Consumers never import engine types: everything they need is in this package's contract

Gates: `bun run types` and `bun test`.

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
