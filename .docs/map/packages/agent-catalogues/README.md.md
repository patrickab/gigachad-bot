# `packages/agent-catalogues/README.md`

Guide for changing the store's sources of agents, skills and connectors: boundaries, caching, versions and tests.

Read it before adding a marketplace repository, a hand-picked connector or another kind of source. It also says what the package leaves to others: harness-bridge's library installs, and genai-host owns the store's routes, search, paging and installed state.

Consumes:
- The source modules it describes: the marketplace list, the hand-picked connector list, the MCP registry source and the download code

Provides:
- The list of sources with their ids, kinds and origins
- The steps and conditions for adding a marketplace, a hand-picked connector or a new kind of source
- Where marketplace copies are cached and when a repository is asked again
- What each source's version is a digest of
- The commands for the package's tests and type check

Facts:
- Renaming a catalogue id or an entry stops updates for items already installed from it
- The order of the marketplaces matters: of a plugin two catalogues list, the store shows the earlier one's unless one is installed
- Changing how a version is computed offers updates for unchanged items; changing only how a download is delivered offers none
- The marketplace cache under `~/.cache/gigachad/catalogues` is shared by development, production and previews
- Everything a source says counts as untrusted: delivered content is never executed and points at nothing outside itself

## Directory

- [`packages/agent-catalogues/`](../agent-catalogues.md)
