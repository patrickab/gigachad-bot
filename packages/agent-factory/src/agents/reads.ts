/** Checks the `reads` of a start: refuses blank or repeated paths, and names the paths a commit does not hold, which count as new. */
import type { Reads } from "agent-definitions/contracts";
import type { CardRow } from "../base/card.ts";
import { git, nulList } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { FactoryError } from "../base/util.ts";

/** Refuses a blank or repeated path as `invalid`; `where` names the field, e.g. `tasks[0].reads`. */
export function requireReads(reads: Reads, where: string): void {
  const seen = new Set<string>();
  for (const [index, { path }] of reads.entries()) {
    if (path.trim() === "") throw new FactoryError("invalid", `${where}[${index}].path must not be blank`);
    if (seen.has(path)) throw new FactoryError("invalid", `${where}[${index}].path repeats ${path}; give each path once`);
    seen.add(path);
  }
}

/** The card row naming the paths `newPathsOf` found; none when all exist. */
export const newPathRows = (newPaths: readonly string[]): CardRow[] =>
  newPaths.length === 0 ? [] : [{ label: "new paths", text: `${newPaths.join(", ")}: do not exist yet, counted as new` }];

/** Those of `paths` that `commit` of `repo` holds neither as file nor as folder, each once, as given. Also right for paths the map leaves out. */
export async function newPathsOf(repo: string, commit: string, paths: readonly string[]): Promise<string[]> {
  if (paths.length === 0) return [];
  const entries = nulList(await git(runCommand, repo, ["ls-tree", "-r", "-t", "-z", commit]));
  const held = new Set(["./"]);
  for (const entry of entries) {
    // `<mode> <type> <id>\t<path>`
    const [info, path] = entry.split(/\t(.*)/s);
    held.add(path);
    const isFolder = info.split(" ")[1] !== "blob";
    if (isFolder) held.add(`${path}/`);
  }
  return [...new Set(paths)].filter((path) => !held.has(path));
}
