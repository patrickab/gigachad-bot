/**
 * `hooks.after_merge` in the primary checkout: which changed files need them, running them, whether a run is owed.
 * Consumed by a merge (`merge.ts`), an upstream sync (`upstream.ts`) and a resume (`ops.ts`).
 * - `factory-after-merge.pid` locks the hooks apart from the merge lock of `merge-queue`: a long install holds up no move
 * - Older releases read it and `factory-after-merge.owed`: both keep their name and shape
 */
import { existsSync } from "node:fs";
import { rm, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { hookTimeoutMs, type FactoryConfig } from "../base/config.ts";
import { LOCKFILES } from "../base/git.ts";
import { withLock } from "../base/lock.ts";
import { timedOut, type Exec } from "../base/run.ts";
import { ERROR_TAIL_CHARS, errorText, outputTail } from "../base/util.ts";
import { gateStep } from "./gates.ts";
import { passed } from "./state.ts";

/** Held in the git common dir while the `after_merge` hooks run in the primary checkout. */
const AFTER_MERGE_LOCK = "factory-after-merge.pid";
/** There from the start of `hooks.after_merge` until all of them passed: the primary checkout's packages may lag behind its lockfiles. */
const AFTER_MERGE_OWED = "factory-after-merge.owed";

/** Whether a change of `changedPaths` leaves the primary checkout's packages to `hooks.after_merge`. */
export const needsAfterMerge = (changedPaths: readonly string[]): boolean => changedPaths.some((path) => LOCKFILES.includes(basename(path)));

/**
 * Runs `hooks.after_merge` in the primary checkout, which stops at the first that fails (`failure`).
 * One run at a time per repository, all its commands together: another run's success must not clear what this one still
 * owes. What fails or is cut short stays owed (`isAfterMergeOwed`).
 */
export async function runAfterMerge(exec: Exec, { primary, gitDir }: { primary: string; gitDir: string }, config: FactoryConfig, status: (text: string) => void = () => undefined) {
  const steps: ReturnType<typeof gateStep>[] = [];
  const owed = join(gitDir, AFTER_MERGE_OWED);
  const commands = config.hooks.after_merge;
  if (commands.length === 0) return { steps, failure: null };
  const run = async (): Promise<string | null> => {
    // Again: the run waited for may have cleared it.
    await writeFile(owed, "");
    for (const argv of commands) {
      status(`after_merge ${argv.join(" ")}`);
      const limit = hookTimeoutMs();
      const hook = await exec(argv, { cwd: primary, timeoutMs: limit });
      steps.push(gateStep(argv, hook));
      if (hook.timedOut) return `after_merge failed: ${timedOut(`hooks.after_merge ${argv.join(" ")}`, limit)}: ${outputTail(hook.output, ERROR_TAIL_CHARS)}`;
      if (!passed(hook)) return `after_merge failed: ${argv.join(" ")}: ${outputTail(hook.output, ERROR_TAIL_CHARS)}`;
    }
    await rm(owed, { force: true });
    return null;
  };
  await writeFile(owed, "");
  try {
    return { steps, failure: await withLock(join(gitDir, AFTER_MERGE_LOCK), "another after_merge runs", commands.length * hookTimeoutMs(), run) };
  } catch (error) {
    return { steps, failure: `after_merge failed: ${errorText(error)}` };
  }
}

/** Whether an earlier `runAfterMerge` did not finish. */
export const isAfterMergeOwed = (gitDir: string): boolean => existsSync(join(gitDir, AFTER_MERGE_OWED));
