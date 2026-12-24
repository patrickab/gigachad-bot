# `.factory/agents`

This repository's own instructions for the agent factory's coding and reviewing agents.

The agent factory has agents build changes in the background; these files add what is particular to this repository. The coder's work is followed by the repository's checks and by the reviewer, who judges the patch against the task and `AGENTS.md` without changing anything. Failures and findings go back to the same coder as its next round, and the factory commits when the task merges.

## Boundaries

- A coder working on a factory task must not edit this directory: such a change is refused and sent back

## Parent

- [`.factory/`](../.factory.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`coder.md`](agents/coder.md.md)       | Instructions for the coding agent that implements a factory task in this repository. |
| [`reviewer.md`](agents/reviewer.md.md) | Instructions for the agent that reviews a factory task's change in this repository, read-only. |
