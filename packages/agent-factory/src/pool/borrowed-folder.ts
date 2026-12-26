/**
 * A prepared folder (dependencies installed as for a coder) borrowed for one call, for the reading roles, whose own
 * folders are bare: `factory borrow` (one command) and the final review's preview (`wave/review-preview.ts`).
 * - The folder is a pi-slot (`pi-slots.ts`) leased as a child: it never queues, and at a full pool it lies above the
 *   cap and is removed at the release
 * - The borrow can land on a dead coder's slot, so the caller passes what saves its work (`saveDeadHolderWork`)
 * - The folder holds the commit alone: nothing uncommitted of the caller's folder comes along
 * - `borrowOwner` answers for whom `factory borrow` leases, from the caller's agent values
 * - `runInBorrowedFolder` borrows first and waits for its cores (`core-budget.ts`) inside the borrow
 */
import { join } from "node:path";
import { AGENT_VALUE, agentValues } from "../base/agent-values.ts";
import { linkedDependencies } from "../base/dependency-checkouts.ts";
import { git, primaryCheckout } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { FactoryError } from "../base/util.ts";
import { runBookedAttached } from "./core-budget.ts";
import type { SlotDependencies } from "./pi-slots-folder.ts";
import { acquireSlot, type SaveDeadHolderWork, type SlotOwner } from "./pi-slots.ts";

/** Whom the calling reading agent works for, from its agent values; refused for any other caller. */
export function borrowOwner(): SlotOwner {
  const values = agentValues();
  const owners: [SlotOwner["kind"], string | undefined][] = [
    ["scout", values[AGENT_VALUE.scoutId]],
    ["wave", values[AGENT_VALUE.reviewWave] ?? values[AGENT_VALUE.orchestratorWave]],
    ["workspace", values[AGENT_VALUE.reviewWorkspace]],
    ["plan", values[AGENT_VALUE.architectPlan]],
    ["planner", values[AGENT_VALUE.plannerRun]],
  ];
  for (const [kind, id] of owners) if (id !== undefined) return { kind, id };
  throw new FactoryError("refused", "only a reading agent of the factory (reviewer, orchestrator, architect, planner, scout) borrows a folder; run the command in your own with `factory slot -- <command>`");
}

/** Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only. */
export async function withBorrowedFolder<T>(
  input: { repo: string; commit: string; dependencies?: SlotDependencies; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
  run: (folder: string) => Promise<T>,
): Promise<T> {
  const { repo, commit, dependencies, owner, saveDeadHolderWork } = input;
  const lease = await acquireSlot({ repo, checkout: { commit }, dependencies, owner, child: true, stop: () => false, saveDeadHolderWork });
  if (lease === null) throw new Error(`no folder to borrow for ${owner.kind} ${owner.id}: a child lease must never queue`);
  try {
    return await run(lease.slot.dir);
  } finally {
    await lease.release();
  }
}

/** Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative directory and with the same `.deps` links; its exit code. */
export async function runInBorrowedFolder(
  argv: string[],
  { cwd, owner, saveDeadHolderWork }: { cwd: string; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
): Promise<number> {
  const { primary: repo } = await primaryCheckout(runCommand, cwd);
  const root = await git(runCommand, cwd, ["rev-parse", "--show-toplevel"]);
  const relativeDir = await git(runCommand, cwd, ["rev-parse", "--show-prefix"]);
  const commit = await git(runCommand, cwd, ["rev-parse", "HEAD"]);
  const dependencies = await linkedDependencies(root);
  return withBorrowedFolder({ repo, commit, dependencies, owner, saveDeadHolderWork }, (folder) =>
    runBookedAttached(argv, { use: "probe", by: "agent" }, join(folder, relativeDir)),
  );
}
