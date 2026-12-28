# agent-catalogues

Finds and downloads the agents, skills and connectors the store offers. For whoever changes its sources.

## Boundaries

- Installs nothing: harness-bridge's library previews, installs and keeps what `load` delivers
- genai-host (`genai-host/src/library.ts`) owns the store's HTTP routes, the joined list with its search and paging, installed state and adding a connector by its address
- Imports harness-bridge's main entry only; harness-bridge never imports this package
- Needs Bun, and `git` on PATH for the marketplaces

## Sources

| id | kinds | source |
|---|---|---|
| `claude-plugins-official` | agent | github.com/anthropics/claude-plugins-official |
| `knowledge-work-plugins` | agent, skill | github.com/anthropics/knowledge-work-plugins |
| `wshobson-agents` | agent | github.com/wshobson/agents |
| `anthropic-skills` | skill | github.com/anthropics/skills |
| `vendor-connectors` | connector | hand-picked list, `src/vendorConnectors.ts` |
| `mcp-registry` | connector | registry.modelcontextprotocol.io, API v0.1, `src/mcpRegistry.ts` |

- An installed item remembers its catalogue's `id` and its `entry`: rename either and it gets no more updates

## Adding a marketplace repository

- One line in `MARKETPLACES` (`src/marketplaces.ts`): `id`, `repository` (`owner/name`), `kinds`
- The repository is public, on GitHub, with `.claude-plugin/marketplace.json`
- `id` also names the cache folder
- `agent`: one entry per plugin; `skill`: one per folder with a `SKILL.md`, only from plugins that lie in the repository itself
- Order matters: of a plugin that two catalogues list (same `location`), the store shows the earlier one's, unless one is installed
- A plugin that is missing from the list was refused: `load` of its name says why

## Adding a hand-picked connector

- One element of `VENDOR_CONNECTORS` (`src/vendorConnectors.ts`); the file's header says which servers qualify
- Ask `connectorAt` (harness-bridge) for the address how it signs in, before writing `signIn`
- A definition that `parseConnector` refuses throws in `openCatalogues`, so genai-host does not start

## Adding a source of another kind

- A module in `src/` that returns a `WholeCatalogue` or a `SearchedCatalogue` (`src/types.ts`), added to `openCatalogues` (`src/index.ts`)
- Whole when it can be read in one go: its entries show without choosing a source
- Searched otherwise: genai-host asks it only for a request that names it as `source`
- Everything a source says is untrusted
  - Every connector goes through `parseConnector` and holds no secret
  - Content is never executed, and nothing delivered points outside itself
- Leave out what can never work here, or refuse it in `load` with `invalid_input` and a sentence the owner reads

## Cached copies

- Only marketplaces are cached: `~/.cache/gigachad/catalogues/<id>/` (option `cacheDirectory`), shared by development, production and previews
  - `<commit>/`: a bare repository of that commit, never changed once it is there; the previous one stays for running downloads, others are removed once not taken into use for an hour
  - `state.json`: the current commit and when the repository was last asked
- A repository is asked at most once an hour, when something reads it; if it does not answer, the copy serves on
- Downloads go to the system's temp folder until `release`; plugins from other repositories are fetched anew on each `load`
- The two connector sources store nothing: without network the registry answers `unavailable`

## What makes a version

| source | `origin.version` is a digest of |
|---|---|
| marketplace skill | its folder (the git tree hash itself) |
| marketplace agent | its folder (another repository: commit and folder) and the fields the marketplace entry adds to `plugin.json` |
| `vendor-connectors` | the connector; a changed `url` page is no update |
| `mcp-registry` | the connector; a server that cannot be used has the registry's own version |

- A new version must mean that `load` delivers something else
  - `LISTING_FIELDS` (`src/marketplaces/marketplace.ts`) names the marketplace fields left out of manifest and version
  - Changing how a version is computed offers an update for installed items that did not change
  - Changing only how `download.ts` delivers changes no version, so installed items do not get it as an update

## Tests

- `factory/gates.sh packages/agent-catalogues/test/<file>.test.ts`, types: `factory/gates.sh packages/agent-catalogues:types`
- No network: the marketplace tests lead `git` to local repositories, the registry tests run a local server
- `test/vendorConnectors.test.ts` checks every element of the hand-picked list
