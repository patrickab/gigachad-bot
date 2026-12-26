// The agent and skill catalogues read from marketplace repositories on GitHub, cached below `cacheDirectory`.
// - A further repository is one more line in `MARKETPLACES`; its agents and skills share one copy and one reading
// - `load` works on the copy that was current when it started
// Used by `index.ts`; `mcpRegistry.ts` shares its `unlessAborted`. Works with `marketplaces/repositoryCache.ts` (the local copy), `marketplaces/marketplace.ts` (what
// it offers) and `marketplaces/download.ts` (delivering one entry).
import { join } from "node:path";
import { EngineError } from "harness-bridge";
import { download } from "./marketplaces/download";
import {
  githubAddress,
  readMarketplace,
  type MarketplaceReading,
  type MarketplaceSource,
  type Offers,
} from "./marketplaces/marketplace";
import { repositoryCache, type Snapshot } from "./marketplaces/repositoryCache";
import type { WholeCatalogue } from "./types";

type OfferedKind = "agent" | "skill";

const MARKETPLACES: (MarketplaceSource & { kinds: OfferedKind[] })[] = [
  { id: "claude-plugins-official", repository: "anthropics/claude-plugins-official", kinds: ["agent"] },
  { id: "knowledge-work-plugins", repository: "anthropics/knowledge-work-plugins", kinds: ["agent", "skill"] },
  { id: "wshobson-agents", repository: "wshobson/agents", kinds: ["agent"] },
  { id: "anthropic-skills", repository: "anthropics/skills", kinds: ["skill"] },
];

type CurrentReading = MarketplaceReading & { snapshot: Snapshot };

export function marketplaceCatalogues(options: { cacheDirectory: string }): WholeCatalogue[] {
  return MARKETPLACES.flatMap(({ kinds, ...source }) => {
    const readCurrent = marketplaceReader(source, join(options.cacheDirectory, source.id));
    return kinds.map((kind) => marketplaceCatalogue(source, kind, readCurrent));
  });
}

function marketplaceCatalogue(
  { id, repository }: MarketplaceSource,
  kind: OfferedKind,
  readCurrent: () => Promise<CurrentReading>,
): WholeCatalogue {
  const offersOf = (reading: MarketplaceReading): Offers => (kind === "agent" ? reading.agents : reading.skills);
  return {
    id,
    label: repository,
    kind,
    async entries(signal) {
      const { offers } = offersOf(await unlessAborted(readCurrent(), signal));
      return [...offers.values()].map(({ entry }) => entry);
    },
    async find(entry, signal) {
      const { offers } = offersOf(await unlessAborted(readCurrent(), signal));
      return offers.get(entry)?.entry ?? null;
    },
    async load(entry, signal) {
      const reading = await unlessAborted(readCurrent(), signal);
      const { offers, refusals } = offersOf(reading);
      const offer = offers.get(entry);
      if (offer !== undefined) return download(offer, reading.snapshot.gitDirectory, signal);

      const refusal = refusals.get(entry);
      if (refusal !== undefined) throw new EngineError("invalid_input", refusal);
      throw new EngineError("not_found", `${repository} has no ${kind} "${entry}"`);
    },
  };
}

/** Reads a marketplace anew only when its repository changed. */
function marketplaceReader(source: MarketplaceSource, directory: string): () => Promise<CurrentReading> {
  const cache = repositoryCache({ url: githubAddress(source.repository), directory });
  let latest: { commit: string; reading: Promise<CurrentReading> } | null = null;

  return async () => {
    const snapshot = await cache.current();
    if (latest?.commit === snapshot.commit) return latest.reading;
    const reading = readMarketplace(source, snapshot).then((offers) => ({ ...offers, snapshot }));
    latest = { commit: snapshot.commit, reading };
    reading.catch(() => {
      latest = null;
    });
    return reading;
  };
}

/** Lets one caller leave while the shared reading goes on for the others. */
export async function unlessAborted<Result>(work: Promise<Result>, signal: AbortSignal | undefined): Promise<Result> {
  if (signal === undefined) return work;
  const aborted = Promise.withResolvers<never>();
  const onAbort = () => aborted.reject(signal.reason);
  signal.addEventListener("abort", onAbort);
  if (signal.aborted) onAbort();
  try {
    return await Promise.race([work, aborted.promise]);
  } finally {
    signal.removeEventListener("abort", onAbort);
  }
}
