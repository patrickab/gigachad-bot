# `packages/agent-catalogues/src`

Finds and downloads the agents, skills and connectors the store offers, from marketplaces and connector catalogues.

The store is where the owner browses and installs what agents can use; this directory answers what is on offer and fetches it for the library, which keeps the installed items. Agents and skills come from marketplaces, GitHub repositories that list plugins. Connectors (MCP servers, which give agents further tools) come from the public MCP registry and from a hand-picked list of servers run by the service's own vendor.

`index.ts` opens the sources, and none is read until asked. A source is either small enough to be read as a whole or reached only through its own search. Loading an entry delivers its content for the library to preview and install, and the caller then releases it, which deletes the download. Downloads and repository copies are cached on disk, by default under `~/.cache/gigachad/catalogues`.

## Boundaries

- Content of marketplaces and the registry comes from strangers: nothing from the registry may become an option or environment setting of `npx` or `uvx` (mcpRegistry.ts)

## Where to change

- Add another kind of source to the store: `packages/agent-catalogues/src/index.ts`, `packages/agent-catalogues/src/types.ts`

## Parent

- [`packages/agent-catalogues/`](../agent-catalogues.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`marketplaces/`](src/marketplaces.md)              | Reads plugin marketplaces on GitHub and fetches the agents and skills they offer, distrusting their content. |
| [`index.ts`](src/index.ts.md)                       | Entry of agent-catalogues: opens every source of agents, skills and connectors that the app's store offers. |
| [`marketplaces.ts`](src/marketplaces.ts.md)         | Turns a fixed list of GitHub marketplace repositories into the store's catalogues of agents and skills. |
| [`mcpRegistry.ts`](src/mcpRegistry.ts.md)           | The searchable catalogue of connectors from the public MCP registry. |
| [`types.ts`](src/types.ts.md)                       | Defines what a source of the store is: the entries it offers and the content it delivers for installing. |
| [`vendorConnectors.ts`](src/vendorConnectors.ts.md) | The hand-picked list of remote MCP connectors that service vendors run themselves, offered in the store. |

## Entry points

- [`packages/agent-catalogues/src/index.ts`](src/index.ts.md) — Library entry of agent-catalogues: the store's sources are opened here
