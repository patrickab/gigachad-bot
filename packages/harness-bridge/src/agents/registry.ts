// `createAgentRegistry` (contract `agent-definition`): the one part that knows several agent sources, layer kinds and
// harnesses. A new one is passed in and changes nothing here.
// - Only the registry splits an `AgentId`: the text before the first `:` is the id of its source
// - Everything is read anew at each call; nothing is cached
// - `list` logs and leaves out what is broken, `resolve` rejects with `PlaceError`; a layer that has no effect or names
//   something unavailable is an issue in both
// Works with `layerKinds.ts` (built-in kinds, the check of an agent); `resolvePlace` takes the registry as an option.
import type { HarnessId } from "../contract";
import { PlaceError, type ThreadDeviations } from "../places/types";
import { builtinLayerKinds, checkAgent } from "./layerKinds";
import type {
  AgentId,
  AgentIssue,
  AgentRef,
  AgentRegistry,
  AgentRegistryOptions,
  AgentSource,
  GeneralAgent,
  LayerKind,
} from "./types";

type ListedAgent = Awaited<ReturnType<AgentRegistry["list"]>>[number];
type ResolvedAgent = Awaited<ReturnType<AgentRegistry["resolve"]>>;
type ReadAgent = { agent: GeneralAgent; issues: AgentIssue[] };

export function createAgentRegistry(options: AgentRegistryOptions): AgentRegistry {
  const { sources, harnesses } = options;
  const listingHarness = harnesses[0]?.id;
  if (listingHarness === undefined) throw new Error("An agent registry needs at least one harness, got none");
  const kinds = [...builtinLayerKinds(options), ...(options.kinds ?? [])];
  refuseRepeatedKind(kinds);

  async function resolveLayers(ref: AgentRef, read: ReadAgent, harness: HarnessId): Promise<ResolvedAgent> {
    const { agent } = read;
    const checked = checkAgent(agent, kinds);
    if (checked.problems.length > 0) throw new PlaceError("invalid", ref.id, checked.problems);

    const context = { ref, harness, sources };
    const applied = await Promise.all(checked.layers.map(({ kind, value }) => kind.apply(value, context)));
    const promptLayer: ThreadDeviations[] = agent.prompt.trim() === "" ? [] : [{ systemPrompt: agent.prompt }];
    return {
      agent,
      layers: [...promptLayer, ...applied.map(({ layer }) => layer)],
      issues: [...read.issues, ...applied.flatMap(({ issues }) => issues), ...unknownKindIssues(agent, kinds)],
    };
  }

  async function listSource(source: AgentSource, harness: HarnessId): Promise<ListedAgent[]> {
    const entries = await loggedUnlessBroken(`Agent source ${source.id}`, () => source.listAgents());
    const listed = (entries ?? []).map(({ ref, agent, origin, issues }) =>
      loggedUnlessBroken(`Agent ${ref.id}`, async (): Promise<ListedAgent> => {
        const resolved = await resolveLayers(ref, { agent, issues }, harness);
        const { name, description } = agent;
        return { ref, name, description, source: source.id, origin, issues: resolved.issues };
      }),
    );
    const agents = (await Promise.all(listed)).filter((agent) => agent !== null);
    return agents.sort((left, right) => left.name.localeCompare(right.name));
  }

  return {
    async list() {
      return (await Promise.all(sources.map((source) => listSource(source, listingHarness)))).flat();
    },

    async current(id) {
      const source = sourceOf(id, sources);
      const listed = (await source?.listAgents())?.find(({ ref }) => ref.id === id);
      if (listed !== undefined) return listed.ref;
      // A source lists no broken agent: reading it says what is wrong instead of calling it unknown.
      const live: AgentRef = { id, version: null };
      const read = await source?.readAgent(live);
      return read ? live : null;
    },

    async resolve(ref, harness) {
      const read = await sourceOf(ref.id, sources)?.readAgent(ref);
      if (!read) throw new PlaceError("not_found", ref.id, [`no such agent${versionText(ref)}`]);
      return resolveLayers(ref, read, harness);
    },
  };
}

function sourceOf(id: AgentId, sources: readonly AgentSource[]): AgentSource | undefined {
  const sourceId = id.slice(0, id.indexOf(":"));
  return sources.find((source) => source.id === sourceId);
}

function versionText(ref: AgentRef): string {
  return ref.version === null ? "" : ` in version ${ref.version}`;
}

function refuseRepeatedKind(kinds: readonly LayerKind[]): void {
  const names = kinds.map(({ kind }) => kind);
  const repeated = names.find((name, index) => names.indexOf(name) !== index);
  if (repeated !== undefined) throw new Error(`The agent layer kind "${repeated}" is registered twice`);
}

function unknownKindIssues(agent: GeneralAgent, kinds: readonly LayerKind[]): AgentIssue[] {
  const knownKinds = new Set(kinds.map(({ kind }) => kind));
  const unknownKinds = Object.keys(agent.layers).filter((kind) => agent.layers[kind] !== undefined && !knownKinds.has(kind));
  return unknownKinds.map((field) => ({ kind: "unapplied", field, text: `The field "${field}" has no effect here.` }));
}

/** What `read` answers; null, with the reason logged, when it fails. */
async function loggedUnlessBroken<Result>(what: string, read: () => Promise<Result>): Promise<Result | null> {
  try {
    return await read();
  } catch (error) {
    console.error(`${what} is left out: ${(error as Error).message}`);
    return null;
  }
}
