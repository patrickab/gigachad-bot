# `packages/harness-bridge/README.md`

Manual of harness-bridge: how apps run agents through it, configure roles, places and agents, and serve tools to them.

The reference for anyone calling the package or changing its external API. It covers the adapter principle, role files, places (agent config layered from global, role, project, agent and thread), agents (who a thread is, as opposed to how a role runs it), the library of installed agents, skills and connectors, login kinds, changing a running session's setup, asking an agent something outside its conversation, the Pi engine with its read-only sessions and limits, the tool server, message pools (agents that message each other) and the conformance suite (the tests every engine must pass).

Consumes:
- The behaviour of the package's entries, which it describes by hand
- `docs/pi-engine-audit.md` for the reasons behind the Pi engine's process model

Provides:
- The two checks a change of the external API has to pass, and the accepted exception for Pi extras
- The list of the package's entries, among them `harness-bridge/schema` for Pi's schema library
- The file formats and merge rules of role files and place files, with their validation errors
- The owner's agent file format, what each layer does when set or left out, and which problems are issues and which are `PlaceError`s
- What a new agent source, layer kind or harness has to provide to the agent registry
- What the library keeps across installs, updates and removals, and what an outside agent format must guarantee
- The duties of a login kind, among them that no shown message holds an answer, key or token
- What `connectorAt` answers for an address: its time limit, the key header it assumes and when it is `unavailable`
- How an MCP server's tools are limited (`McpServer.tools`, `mcpTools`) and who can set the limit
- The consumer's duties: complete a resolved place's Pi extras before the engine gets it, re-resolve a place only between turns, bind a tool grant before the first send, revoke tokens at a session's end, count the usage of `btw` and `handoff` itself
- The tool server's optional listing per thread (role and session) and ordered calls within a thread, with what the order relies on and how long a call waits
- The systemd slice a session's Pi process can be put in, and its default
- Who may start the Pi service: a consumer whose systemd unit ends its whole cgroup connects with `runningServiceOnly` and leaves the start to a long-lived process
- How a consumer gets an engine apart from the user's Pi sessions (`sessionsDir`) and a service that ends with its process group (`ownService`)
- That one Pi service serves a state dir until its shutdown is complete, and the limits of that: Linux only, one network namespace, a hanging shutdown blocks the state dir
- When the service removes idle session event logs, after which an older session cursor is `cursor_expired`
- What a read-only session needs on the machine (bubblewrap, GNU `env`, unprivileged user namespaces) and what its read-only mount does not cover
- That `search` needs ripgrep (`rg`) on the service's PATH and rejects `unavailable` without it
- When to use a side question (`btw`) instead of a message: only for output the agent need not remember
- When `setAgent` closes an idle Pi process: for a change beyond the copied agent dir files or a changed context file text; copied files alone arrive with the next process start
- The list of what the Pi engine cannot do or forgets when its service restarts
- When a changed source replaces a running service (`replaceOutdatedSources`), why only one client per state dir may ask for it, and why that client has to be restarted after an update
- What the Pi engine's step hook does: how long a held step waits, what ends it and how `stop` ends a turn
- What `toolLimit`, model requests and resource usage do on the Pi engine, and when resource figures are null
- How a consumer renews a thread's definition without storing tokens itself: the tool server answers the grant last bound to a session, after a restart only when it was given a `statePath`
- What `injectContext` with a `key` guarantees and what its caller does after a rejection: repeat the call with the same key
- What the owner of message pools has to provide, how it serves a post (fetch, store, confirm), and the traps of its reaction to stored messages
- What message pools guarantee across crashes, and that a power loss can lose a message already recorded as delivered from Pi's conversation
- How a session the engine does not run reads pool messages from the event stream and confirms them

Facts:
- Its claim that only the `tools` entry, and `connectorKinds` and `connectorAt` when they first ask a server, load the MCP SDK holds for programs importing `harness-bridge` or `harness-bridge/pi`, not for `harness-bridge/conformance`, which loads it too; the Pi service process loads the SDK's JSON Schema validator
- Its limits do not mention that an interrupt waits without a bound for a Pi process that does not answer
- A project's place file counts only as committed on the default branch: uncommitted edits and other branches have no effect
- `worktree` in a role or place is only reported; harness-bridge never creates a worktree
- `agentDirCopies` of a role file becomes `agentDirFiles` only in a role run with places or through `completedDefinition`; a role run without places does not resolve it
- A fork calls the tool server with its source's token, so its tool calls resolve to the source's session
- A fork of a session whose tool calls need approval (`beforeTool`) is not gated: its tool calls run without a decision
- The `connectors` layer kind is made by `connectorKinds` and handed to the registry by its caller; the README's layer table and the login kinds section both say so

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
