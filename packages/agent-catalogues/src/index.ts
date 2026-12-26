// The entry of agent-catalogues: finds and downloads what the store offers, for genai-host to install into
// harness-bridge's library. harness-bridge never imports this package. Each kind of source has a module of its own:
// `marketplaces.ts`, `vendorConnectors.ts` and `mcpRegistry.ts`.
import { homedir } from "node:os";
import { join } from "node:path";
import { marketplaceCatalogues } from "./marketplaces";
import { mcpRegistry } from "./mcpRegistry";
import type { Catalogue } from "./types";
import { vendorConnectors } from "./vendorConnectors";

export type * from "./types";

/** Every source of the store. `cacheDirectory`: default `~/.cache/gigachad/catalogues`. Nothing is read until asked. */
export function openCatalogues(options: { cacheDirectory?: string } = {}): readonly Catalogue[] {
  const cacheDirectory = options.cacheDirectory ?? join(homedir(), ".cache", "gigachad", "catalogues");
  return [...marketplaceCatalogues({ cacheDirectory }), vendorConnectors(), mcpRegistry()];
}
