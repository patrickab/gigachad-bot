# `DECISIONS.md`

Long log of design decisions of the agent factory and memory-store, rendered from a brainstorm.

A numbered list (decision-1 to decision-202) of rulings from factory plans and waves, each with a rationale and its source wave. Most entries concern the agent-factory, repo-map and gigachad-bot repositories; the ones that shape this repository are store root guard in test runs, structured reads, retire deleting facts, log fold files and the library/CLI-only surface. Its own header says it is generated from a brainstorm; other decisions in it state such a render was deleted, so it may be stale.

Consumes:
- Decision log of the factory brainstorm (external)

Provides:
- Rationale for memory-store behaviors: root refusal in tests (decision-116..119), `.fold` sidecar of logs (166..170), retire deletes facts (110), no MCP server (13)

Facts:
- Most decisions belong to other repositories (agent-factory-dev, repo-map, gigachad-bot) and do not describe code here
- Several decisions are repeated verbatim under different numbers (e.g. 86-100, 151-199)
- decision-126 says the tracked DECISIONS.md is to be deleted, yet the file is still present

## Directory

- [`.`](../module-map.md)
