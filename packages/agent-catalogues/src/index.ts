// The entry of agent-catalogues: finds and downloads the agents, skills and connectors the store offers, ready to be
// installed into harness-bridge's library.
import { homedir } from "node:os";
import { join } from "node:path";
import { marketplaceCatalogues } from "./marketplaces";
import { mcpRegistry } from "./mcpRegistry";
import type { Catalogue } from "./types";
import { vendorConnectors } from "./vendorConnectors";

export type * from "./types";

/** Every source of the store; none is read until asked. `cacheDirectory` defaults to `~/.cache/gigachad/catalogues`. */
export function openCatalogues(options: { cacheDirectory?: string } = {}): readonly Catalogue[] {
  const cacheDirectory = options.cacheDirectory ?? join(homedir(), ".cache", "gigachad", "catalogues");
  return [...marketplaceCatalogues({ cacheDirectory }), vendorConnectors(), mcpRegistry()];
}
