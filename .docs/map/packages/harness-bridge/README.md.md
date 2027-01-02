# `packages/harness-bridge/README.md`

Manual of harness-bridge: how apps run agents through it, configure roles, places and agents, and serve tools to them.

The reference for anyone calling the package or changing its external API. It covers the adapter principle, role files, places (agent config layered from global, role, project, agent and thread), agents (who a thread is, as opposed to how a role runs it, and how one agent file is run alone), the library of installed agents, skills and connectors, login kinds, changing a running session's setup, sending a message at most once, asking an agent something outside its conversation, the Pi engine with its read-only sessions and limits, the tool server, subagents (hidden sessions a session starts for one task each) and the conformance suite (the tests every engine must pass). Message pools, through which agents message each other, have a document of their own that it links to.

Consumes:
- The behaviour of the package's entries, which it describes by hand
- `docs/pi-engine-audit.md` for the reasons behind the Pi engine's process model

Provides:
- The two checks a change of the external API has to pass, and the accepted exception for Pi extras
- The list of the package's entries, among them `harness-bridge/schema` for Pi's schema library
- What holds once a turn ended: its transcript items and usage are readable and the session takes the next send
- The file formats and merge rules of role files and place files, with their validation errors, and the frontmatter rule they share with agent files and skills
- The owner's agent file format, what each layer does when set or left out, and which problems are issues and which are `PlaceError`s
- How an app reads one agent file and runs its agent as a role with no role file (`loadAgentFile`, `agentRole`), and what that role refuses
- What `runRole` applies: the role layer alone, with no global or project place file, no completion of the Pi extras and no handoff request
- What a new agent source, layer kind or harness has to provide to the agent registry
- What the library keeps across installs, updates and removals, and what an outside agent format must guarantee
- The duties of a login kind, among them that no shown message holds an answer, key or token
- What `connectorAt` answers for an address: its time limit, the key header it assumes and when it is `unavailable`
- How an MCP server's tools are limited (`McpServer.tools`, `mcpTools`) and who can set the limit
- The consumer's duties: complete a resolved place's Pi extras before the engine gets it, re-resolve a place only between turns, bind a tool grant before the first send, revoke tokens at a session's end, count the usage of `btw` and `handoff` itself
- What `sendOnce` and `sentTurn` guarantee a sender that got no answer: how long a key is held, what a fork does with it and when a call rejects
- The tool server's optional listing per thread (role and session) and ordered calls within a thread, with what the order relies on and how long a call waits
- The systemd slice a session's Pi process can be put in, and its default
- That Pi sessions' `bash` commands find only allow-listed environment variables unless `withholdsSecrets` is switched off, that the engine's `bash` then replaces another extension's `bash` tool, and why that is no sandbox
- Who may start the Pi service: a consumer whose systemd unit ends its whole cgroup connects with `runningServiceOnly` and leaves the start to a long-lived process
- How a consumer gets an engine apart from the user's Pi sessions (`sessionsDir`) and a service that ends with its process group (`ownService`)
- That one Pi service serves a state dir until its shutdown is complete, and the limits of that: Linux only, one network namespace, a hanging shutdown, also on a disk that does not answer, blocks the state dir
- What the Pi service keeps durable: events are delivered before they are stored, so a killed service may lose the last ones but never a turn's end, and a client may then see `turn.ended` twice
- How a growing message reaches a consumer: added text as `item.appended`, such an item whole once more when the message ended, and whole first to a session subscription without a cursor
- How a turn cut off by a crash ends, when it gets an `error` notice and what of the waiting messages is lost
- When the service removes idle session event logs, after which an older session cursor is `cursor_expired`
- What a read-only session needs on the machine (bubblewrap, GNU `env`, unprivileged user namespaces) and what its read-only mount does not cover
- That `search` needs ripgrep (`rg`) on the service's PATH and rejects `unavailable` without it
- When to use a side question (`btw`) instead of a message: only for output the agent need not remember
- When `setAgent` closes an idle Pi process: for a change beyond the copied agent dir files or a changed context file text; copied files alone arrive with the next process start
- The list of what the Pi engine cannot do or forgets when its service restarts
- When a changed source replaces a running service (`replaceOutdatedSources`), why only one client per state dir may ask for it, and why that client has to be restarted after an update
- What the Pi engine's step hook does: how long a held step waits, what ends it and how `stop` ends a turn
- What `toolLimit`, model requests and resource usage do on the Pi engine, and when resource figures are null
- What codemode (Pi's script tool) shows of the calls a script makes, what is lost of them and how tool hooks see them
- That hidden sessions are left out of a listing on request and are no access control
- How a consumer renews a thread's definition without storing tokens itself: the tool server answers the grant last bound to a session, after a restart only when it was given a `statePath`
- What `injectContext` with a `key` guarantees and what its caller does after a rejection: repeat the call with the same key
- That a wake with a key can be repeated, and how a consumer whose tokens are bound to ids of its own has wakes reach the engine (`engineSessionOf`)
- How a session the engine does not run reads pool messages from the event stream and confirms them
- What subagents guarantee: who gets their reports and is woken, the limit per parent, what a restart and a deleted parent do

Facts:
- A project's place file counts only as committed on the default branch: uncommitted edits and other branches have no effect
- `worktree` in a role or place is only reported; harness-bridge never creates a worktree
- `agentDirCopies` of a role file becomes `agentDirFiles` only through `completedDefinition`; `runRole` does not resolve it
- A fork calls the tool server with its source's token, so its tool calls resolve to the source's session
- A fork of a session whose tool calls need approval (`beforeTool`) is not gated: its tool calls run without a decision
- The `connectors` layer kind is not built in: a registry takes it from `connectorKinds`, else it reports the field as `unapplied`

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
