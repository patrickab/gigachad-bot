/**
 * Cross-repository dependencies of a plan wave as read-only shared checkouts, linked into every directory where the
 * dependent code is edited, read or gated.
 * - Shared checkout: `<factory home>/deps/<plan>/<repo dir name>/<commit>`, a detached git worktree of the dependency's
 *   repository, one per (plan, repository, commit), made under the plan's lock and without write bits afterwards; a link takes the lock
 *   too, so it waits for a checkout another caller is still making
 * - Link: `<dir>/.deps/<repo dir name>`; `/.deps/` is in the dependent repository's common `info/exclude`, so the links
 *   are never dirty, committed nor cleaned by `git clean` without `-x` (the pi-slot reset keeps them explicitly)
 * - A checkout folder removed by hand is recreated on the next link: its stale worktree entry is pruned first
 * - `plan` is the plan name, never the store path; the links alone say plan, repository and commit (`linkedDependencies`)
 */
import { existsSync } from "node:fs";
import { appendFile, mkdir, readdir, readFile, readlink, rm, symlink } from "node:fs/promises";
import { basename, dirname, join, relative } from "node:path";
import type { WaveDependency } from "../answers.ts";
import { git, primaryCheckout, removeWorktree } from "./git.ts";
import { withLock } from "./lock.ts";
import { runCommand } from "./run.ts";
import { factoryHome } from "./settings.ts";

const LINKS_DIR = ".deps";
const EXCLUDE_ENTRY = `/${LINKS_DIR}/`;

const checkoutsDir = (): string => join(factoryHome(), "deps");
const planCheckoutsDir = (plan: string): string => join(checkoutsDir(), plan);
const checkoutPath = (plan: string, dependency: WaveDependency): string => join(planCheckoutsDir(plan), basename(dependency.repo), dependency.commit);
const planLock = (plan: string): string => join(factoryHome(), "locks", `deps-${plan.replaceAll("/", "-")}`);

/** Makes `<dir>/.deps/` hold exactly a link per dependency to its shared read-only checkout of `plan` (the plan name), creating checkouts that are missing. */
export async function linkDependencies(dir: string, plan: string, dependencies: readonly WaveDependency[]): Promise<void> {
  const linksDir = join(dir, LINKS_DIR);
  await rm(linksDir, { recursive: true, force: true });
  if (dependencies.length === 0) return;
  await excludeLinks(dir);
  await mkdir(linksDir);
  for (const dependency of dependencies) {
    await symlink(await ensureCheckout(plan, dependency), join(linksDir, basename(dependency.repo)));
  }
}

/** What `linkDependencies` linked into `<dir>/.deps/`, read back from the links; undefined when it holds none. */
export async function linkedDependencies(dir: string): Promise<{ plan: string; dependencies: WaveDependency[] } | undefined> {
  const linksDir = join(dir, LINKS_DIR);
  const checkouts = await Promise.all((await listDirectory(linksDir)).map((name) => readlink(join(linksDir, name))));
  if (checkouts.length === 0) return undefined;
  const plan = relative(checkoutsDir(), dirname(dirname(checkouts[0]!)));
  const dependencies = await Promise.all(checkouts.map(async (checkout) => ({ repo: (await primaryCheckout(runCommand, checkout)).primary, commit: basename(checkout) })));
  return { plan, dependencies };
}

/** Removes every shared checkout of `plan` (git worktree remove in its repository, then the folder). */
export async function removePlanCheckouts(plan: string): Promise<void> {
  const plansDir = planCheckoutsDir(plan);
  await withPlanLock(plan, async () => {
    for (const repoDir of await listDirectory(plansDir)) {
      for (const commit of await listDirectory(join(plansDir, repoDir))) {
        const checkout = join(plansDir, repoDir, commit);
        if (existsSync(checkout)) await removeCheckout(checkout);
      }
    }
    await rm(plansDir, { recursive: true, force: true });
  });
}

/** The entries of `path`, none when it does not exist (removed by hand or by another cleanup). */
async function listDirectory(path: string): Promise<string[]> {
  try {
    return await readdir(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
}

async function withPlanLock<T>(plan: string, action: () => Promise<T>): Promise<T> {
  await mkdir(dirname(planLock(plan)), { recursive: true });
  return withLock(planLock(plan), `the dependency checkouts of plan ${plan} are busy`, Infinity, action);
}

/** The dependency's shared checkout, created when missing. Looked for only under the lock: its folder exists before its files do. */
async function ensureCheckout(plan: string, dependency: WaveDependency): Promise<string> {
  const path = checkoutPath(plan, dependency);
  return withPlanLock(plan, async () => {
    if (existsSync(path)) return path;
    await mkdir(dirname(path), { recursive: true });
    await git(runCommand, dependency.repo, ["worktree", "prune"]);
    await git(runCommand, dependency.repo, ["worktree", "add", "--quiet", "--force", "--detach", path, dependency.commit]);
    await chmodTree(path, "a-w");
    return path;
  });
}

async function removeCheckout(path: string): Promise<void> {
  await chmodTree(path, "u+w");
  const { primary } = await primaryCheckout(runCommand, path);
  await removeWorktree(runCommand, primary, path);
}

async function chmodTree(path: string, mode: string): Promise<void> {
  const result = await runCommand(["chmod", "-R", mode, path], { cwd: dirname(path) });
  if (result.exitCode !== 0 || result.killed) throw new Error(`chmod -R ${mode} ${path}: ${result.output.trim()}`);
}

/** Adds `/.deps/` to the common `info/exclude` of the repository `dir` belongs to, once. */
async function excludeLinks(dir: string): Promise<void> {
  const commonDir = await git(runCommand, dir, ["rev-parse", "--path-format=absolute", "--git-common-dir"]);
  const excludeFile = join(commonDir, "info", "exclude");
  const excluded = existsSync(excludeFile) ? await readFile(excludeFile, "utf8") : "";
  if (excluded.split("\n").includes(EXCLUDE_ENTRY)) return;
  await mkdir(dirname(excludeFile), { recursive: true });
  const separator = excluded === "" || excluded.endsWith("\n") ? "" : "\n";
  await appendFile(excludeFile, `${separator}${EXCLUDE_ENTRY}\n`);
}
