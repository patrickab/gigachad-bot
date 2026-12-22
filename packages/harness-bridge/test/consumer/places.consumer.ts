// Consumer type-check fixture, checked by `bun run types` only (never run).
// Imports from the package name `harness-bridge` alone, the way pi-host does, and proves the snapshot rule's chain:
// resolve a place, read its provenance and layers by narrowing `PlaceSource`, compare versions, build a role's
// definition, narrow `PlaceError` by an exhaustive `code` switch, and read the `worktree` setting.
import {
  resolvePlace,
  piAgentDir,
  roleAgentDefinition,
  PlaceError,
  type AgentDefinition,
  type HarnessId,
  type Role,
  type ResolvedPlace,
  type ThreadDeviations,
  type ConfigVersion,
  type PlaceSource,
  type ProvenanceEntry,
} from "harness-bridge";

type StoredThread = { cwd: string; deviations: ThreadDeviations; version: ConfigVersion };

function assertNever(value: never): never {
  throw new Error(`unhandled variant ${JSON.stringify(value)}`);
}

function describeSource(source: PlaceSource): string {
  switch (source.place) {
    case "global":
      return `global ${source.path}`;
    case "role":
      return `role ${source.name} (${source.path})`;
    case "project":
      return `project ${source.path} at ${source.commit}`;
    case "thread":
      return "thread";
    default:
      return assertNever(source);
  }
}

function describeProvenance(entry: ProvenanceEntry): string {
  const item = entry.item === undefined ? entry.field : `${entry.field} ${entry.item}`;
  const hidden = entry.hiddenBy === undefined ? "" : `, hidden by ${describeSource(entry.hiddenBy)}`;
  return `${item} from ${describeSource(entry.from)}${hidden}`;
}

function describeFailure(error: unknown): string {
  if (!(error instanceof PlaceError)) return String(error);
  switch (error.code) {
    case "not_found":
    case "invalid":
    case "unreadable":
      return `${error.path}: ${error.issues.join(", ")}`;
    default:
      return assertNever(error.code);
  }
}

export async function startThread(cwd: string): Promise<StoredThread | string> {
  const deviations: ThreadDeviations = { thinking: "high", hide: { tools: ["bash"] } };
  try {
    const place: ResolvedPlace = await resolvePlace(cwd, deviations, { globalFile: null });
    const why = place.provenance.map(describeProvenance);
    const read = place.layers.map(describeSource);
    void [why, read, place.harness, place.model, place.definition, place.serverTools];
    return { cwd, deviations, version: place.version };
  } catch (error) {
    return describeFailure(error);
  }
}

/** Before the next turn: a new definition only when the version changed. */
export async function beforeNextTurn(thread: StoredThread): Promise<ResolvedPlace | null> {
  const place = await resolvePlace(thread.cwd, thread.deviations);
  return place.version === thread.version ? null : place;
}

/** Contract `places-worktree`: whether a thread should work in a workspace of its own. */
export function worktreeSetting(place: ResolvedPlace, role: Role): void {
  const resolvedWorktree: boolean = place.worktree;
  const deviations: ThreadDeviations = { worktree: true };
  const roleWorktree: boolean | undefined = role.worktree;
  const worktreeField: ProvenanceEntry["field"] = "worktree";
  void [resolvedWorktree, deviations, roleWorktree, worktreeField];
}

export async function roleDefinition(role: Role, harness: HarnessId, workspace: string): Promise<AgentDefinition> {
  const agentDir: string = piAgentDir(process.env);
  void agentDir;
  return roleAgentDefinition(role, harness, workspace);
}
