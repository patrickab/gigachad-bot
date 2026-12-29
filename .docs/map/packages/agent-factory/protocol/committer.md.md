# `packages/agent-factory/protocol/committer.md`

Factory instructions for the committer, the agent that writes the message of a commit the factory makes.

Consumes:
- The change as a patch and the working directory
- The `commit_message` hand-over tool

Provides:
- How to read a cut patch: its end marker names the omitted files, which are read in the working directory

Facts:
- A committer that changed its working directory has its hand-over voided and the directory put back

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
