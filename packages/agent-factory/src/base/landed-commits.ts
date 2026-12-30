/**
 * The record of landed commits (contract landed-commits): leads from a commit on a target to who made it, one JSON line per
 * commit of any repository. A commit is recorded once, also when several processes record at the same time.
 */
import { appendFile, mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { factoryHome } from "./home.ts";
import { withLock } from "./lock.ts";
import { ifMissing, jsonLines } from "./util.ts";

export interface LandedCommit {
  /** Full hash on the target. */
  commit: string;
  /** When it was recorded, ISO. */
  at: string;
  /** Primary checkout of the repository. */
  repo: string;
  target: string;
  /** goal: a goal's commit below a plan's; plan: a plan's topmost commit; wave: a wave without a plan; task: a task without a wave; workspace: a chat's work. */
  kind: "goal" | "plan" | "wave" | "task" | "workspace";
  /** The plan's store, `<repo dir>/<plan name>`. */
  plan: string | null;
  /** Ids of the waves whose change it holds: the goal's own first, then those without a goal folded into it. All merged waves of the landing for a plan, empty for task and workspace. */
  waves: string[];
  /** Ids of the specifications those waves serve. */
  goals: string[];
  /** Session id of the orchestrator of the first of `waves` that has one; null for kind plan and where there was none. */
  orchestrator: string | null;
  /** Who wrote the change: the merged tasks of `waves` with their session ids; the task itself; the workspace's recorded `thread` with `task: null`, none when it has no thread. Empty for kind plan. */
  coders: { task: string | null; session: string }[];
  /** Full hashes of the original commits behind it, oldest first, without merges; empty for plan, task and workspace. They are reachable locally through `refs/factory/landed/` (contract landed-history). */
  originals: string[];
}

const storePath = (): string => join(factoryHome(), "landed-commits.jsonl");

/** Appends those not recorded yet (same `repo` and `commit`), so a landing that is finished later records once. `at` is stamped here. */
export async function recordLandedCommits(commits: readonly Omit<LandedCommit, "at">[]): Promise<void> {
  await mkdir(factoryHome(), { recursive: true });
  await withLock(`${storePath()}.lock`, "the record of landed commits is busy", Infinity, async () => {
    const stored = await ifMissing(readFile(storePath(), "utf8"), "");
    const recorded = new Set(jsonLines<LandedCommit>(stored).map(recordKey));
    const at = new Date().toISOString();
    const lines: string[] = [];
    for (const commit of commits) {
      if (recorded.has(recordKey(commit))) continue;
      recorded.add(recordKey(commit));
      lines.push(`${JSON.stringify({ ...commit, at })}\n`);
    }
    if (lines.length === 0) return;
    // A writer that died mid line must not take the next record with it.
    const isCutShort = stored !== "" && !stored.endsWith("\n");
    await appendFile(storePath(), `${isCutShort ? "\n" : ""}${lines.join("")}`);
  });
}

/** The record of `commit`, a full hash or a unique prefix of one; null without one. */
export async function readLandedCommit(repo: string, commit: string): Promise<LandedCommit | null> {
  const records = jsonLines<LandedCommit>(await ifMissing(readFile(storePath(), "utf8"), ""));
  const matches = records.filter((record) => record.repo === repo && record.commit.startsWith(commit));
  return matches.length === 1 ? matches[0]! : null;
}

const recordKey = ({ repo, commit }: Pick<LandedCommit, "repo" | "commit">): string => JSON.stringify([repo, commit]);
