/**
 * The folder side of the pools of agent folders (`pi-slots.ts` calls it while it holds the folder's lease).
 * - `prepareSlotFolder` leaves a slot folder at exactly a checkout: tracked files of that branch or commit, no other
 *   file but the overlay `.venv`, the `node_modules` snapshots and the submodule files
 * - `prepareBareFolder` (the reading folders) does the same without anything installed: no `.venv`, no `node_modules`,
 *   no hook and no packages record
 * - Commits nothing: uncommitted changes in a reused or removed folder are discarded
 * - `<git dir>/pi-slot.packages.json` records per package directory the lockfile hash its `node_modules` matches:
 *   a snapshot is cloned again once it differs from the checkout's lockfile; `hooks.after_create` runs after any clone,
 *   after a drop, and in a new folder that cloned nothing
 * - A primary with `.git/packages.lock` (installs there hold it exclusively, by convention) is cloned under that lock,
 *   shared. Its `node_modules` may still lag behind its lockfile, so the folder then installs bun and npm packages itself
 *   from its own lockfile: every one when it is prepared, only the cloned ones at a refresh. Without the file the clone is
 *   trusted to match the primary's lockfile
 * - npm takes most of a second to find nothing to do, so its install is skipped while `npmInstallStamp` is what the last
 *   one left in the folder, or what one found complete in an earlier clone of the primary (`<repo>/.git/pi-slot.npm-stamps.json`:
 *   a clone keeps the times the stamp reads); bun's is quick and always runs
 * - The overlay `.venv` is made while the files and packages are; a failure is thrown only when both have ended.
 *   `hooks.after_create` waits for both, as it may use the `.venv`
 * - A package directory leaves the record before it is cloned: a clone, install or hook that fails is done anew next time
 * - Preparing and refreshing look at the same package directories, the record's and the primary's current ones: a
 *   `node_modules` the primary no longer has is dropped from the slot folder too
 * - The record marks a slot folder: `refreshSlotPackages` (a gate run, a preview start) refreshes only a folder that
 *   holds it, and with nothing to clone or drop installs nothing and runs no hook
 * - After every prepare, new or reused, bare or not, `.deps/` holds exactly the links of the lease's dependencies (none without);
 *   the reset's `git clean` keeps `/.deps`, the links are replaced afterwards
 * - An `index.lock` of another process is waited for briefly while a reused folder is prepared, never deleted: its
 *   owner may be alive
 */
import { createHash } from "node:crypto";
import { accessSync, constants, existsSync, readdirSync, realpathSync, statSync } from "node:fs";
import { readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { abortLeftoverRebase, git, nulList, removeWorktree } from "../base/git.ts";
import type { WaveDependency } from "../answers.ts";
import { runAfterCreate } from "../base/config.ts";
import { linkDependencies } from "../base/dependency-checkouts.ts";
import { type CommandResult, runCommand } from "../base/run.ts";
import { onPath } from "../base/spawn.ts";
import { allEnded, errorText, FactoryError, outputTail, writeAtomic } from "../base/util.ts";

export type SlotCheckout = { branch: string } | { commit: string };
/** The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name). */
export type SlotDependencies = { plan: string; dependencies: readonly WaveDependency[] };

/** agent-worktree's list: the first that exists in a package directory is its lockfile. */
const PACKAGE_LOCKFILES = ["bun.lock", "bun.lockb", "package-lock.json", "pnpm-lock.yaml", "yarn.lock"];
/** What preparing installs into a slot folder, as `git clean` patterns a reset keeps. */
const INSTALLED_PATHS = ["/.venv", "node_modules"];
const PACKAGES_RECORD = "pi-slot.packages.json";
/** Several git processes write the files: a new folder of about 5500 took a third of the time. */
const PARALLEL_CHECKOUT = ["-c", "checkout.workers=8"];
/**
 * Per package directory an `npmInstallStamp` with which npm has nothing to do.
 * - Beside the packages record: what the folder's last npm install left
 * - In the primary's git directory: the last clone npm found complete, for every folder cloned after it
 */
const NPM_STAMPS = "pi-slot.npm-stamps.json";
/** Lockfile to the install that brings an existing `node_modules` to it, in place and without changing the lockfile. */
const LOCKED_INSTALLS: Record<string, string[]> = {
  "bun.lock": ["bun", "install", "--frozen-lockfile", "--ignore-scripts"],
  "package-lock.json": ["npm", "install", "--no-save", "--ignore-scripts", "--prefer-offline", "--no-audit", "--no-fund"],
};
/** What npm answers when it changed nothing. `npmInstallStamp` cannot tell: it does not see a repaired nested package. */
const NPM_UNCHANGED = /^up to date\b/m;
/** What bun answers when a manifest asks for other packages than its `bun.lock` records. */
const BUN_FROZEN_LOCKFILE_REFUSAL = "lockfile is frozen";
/** How long a clone waits for an install in the primary checkout. */
const INSTALL_WAIT_SECONDS = 240;
/** The exit code `flock` is told to answer when that wait ends without the lock. */
const LOCK_BUSY_EXIT = 75;
/** How deep agent-worktree looks for a `node_modules` below the primary checkout. */
const PACKAGE_SEARCH_DEPTH = "4";
/** The mode of a submodule's entry in git's index. */
const SUBMODULE_MODE = "160000";
/** Room for the three paths `git rev-parse` answers about a folder. */
const REV_PARSE_STDOUT_CHARS = 16_000;
/** How long preparing a folder waits for another process to release git's `index.lock`. */
const INDEX_LOCK_WAIT_MS = 3000;
const INDEX_LOCK_POLL_MS = 100;

/** A hash per package directory (relative, "." for the root). */
type PerPackageDir = Record<string, string>;
/** The sha1 of the lockfile each package directory's `node_modules` matches. */
type PackagesRecord = PerPackageDir;

/** When a folder's packages are brought up to date: when it is prepared, new or reused, or while it is in use. */
type PackagesOccasion = "new folder" | "reused folder" | "refresh";

export async function prepareSlotFolder(repo: string, dir: string, checkout: SlotCheckout, dependencies?: SlotDependencies): Promise<void> {
  const isNewFolder = await createMissingFolder(repo, dir, checkout);
  const prepareFiles = async (): Promise<PackagesUpdate> => {
    const [, folder] = await allEnded([
      isNewFolder || resetFolder(repo, dir, checkout, INSTALLED_PATHS),
      step("packages", () => locatePackages(repo, dir)),
    ]);
    return step("packages", () => updatePackages(folder, isNewFolder ? "new folder" : "reused folder"));
  };
  const [packages] = await allEnded([prepareFiles(), step("agent-venv", () => renewOverlayVenv(repo, dir))]);
  await step("packages", () => finishPackages(packages));
  await linkSlotDependencies(dir, dependencies);
}

/** `prepareSlotFolder` for a folder that is only read: the checkout and the dependency links, nothing installed. */
export async function prepareBareFolder(repo: string, dir: string, checkout: SlotCheckout, dependencies?: SlotDependencies): Promise<void> {
  const isNewFolder = await createMissingFolder(repo, dir, checkout);
  if (!isNewFolder) await resetFolder(repo, dir, checkout, []);
  await linkSlotDependencies(dir, dependencies);
}

/** Creates the folder at `checkout` unless it is a worktree of `repo` already: whether it is new. */
async function createMissingFolder(repo: string, dir: string, checkout: SlotCheckout): Promise<boolean> {
  const [, isExisting] = await allEnded([assertCheckoutExists(repo, checkout), isRegisteredWorktree(repo, dir)]);
  if (isExisting) return false;
  // Also git's note of a folder that is gone, which would refuse the `worktree add`.
  await step("remove leftover directory", () => removeWorktree(runCommand, repo, dir));
  await step("git worktree add", () => git(runCommand, repo, [...PARALLEL_CHECKOUT, "worktree", "add", "--quiet", ...checkoutArgs(checkout), dir, checkoutRef(checkout)]));
  await step("copy submodule files", () => copySubmoduleFiles(repo, dir));
  return true;
}

/** Brings a reused folder to `checkout`; of what git does not track only `keptPaths` (`git clean` patterns) stay. */
async function resetFolder(repo: string, dir: string, checkout: SlotCheckout, keptPaths: readonly string[]): Promise<void> {
  await step("abort leftover rebase", () => retryWhileIndexLocked(() => abortLeftoverRebase(runCommand, dir)));
  await step("reset to checkout", () => retryWhileIndexLocked(() => resetToCheckout(repo, dir, checkout, keptPaths)));
}

async function linkSlotDependencies(dir: string, dependencies?: SlotDependencies): Promise<void> {
  await step("link dependencies", () => linkDependencies(dir, dependencies?.plan ?? "", dependencies?.dependencies ?? []));
}

/** Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the package directories reinstalled (relative, "." the root). */
export async function refreshSlotPackages(dir: string): Promise<string[]> {
  const folder = await slotPackagesFolder(dir);
  if (folder === null) return [];
  return step("packages", async () => {
    const packages = await updatePackages(folder, "refresh");
    await finishPackages(packages);
    return packages.cloned;
  });
}

export async function removeSlotFolder(repo: string, dir: string): Promise<void> {
  if (existsSync(dir)) {
    await step("abort leftover rebase", () => abortLeftoverRebase(runCommand, dir));
    await step("remove .venv", () => rm(join(dir, ".venv"), { recursive: true, force: true }));
  }
  await step("remove worktree", () => removeWorktree(runCommand, repo, dir));
}

/** Runs `action`; a failure becomes FactoryError `failed` naming `name`, a FactoryError passes as it is. */
async function step<T>(name: string, action: () => Promise<T>): Promise<T> {
  try {
    return await action();
  } catch (error) {
    if (error instanceof FactoryError) throw error;
    throw new FactoryError("failed", `agent folder, ${name}: ${error instanceof Error ? error.message : String(error)}`);
  }
}

const isIndexLocked = (error: unknown): boolean => /index\.lock'?: File exists/.test(errorText(error));

/** Repeats `action` while git refuses because of an existing `index.lock`; after `INDEX_LOCK_WAIT_MS` git's error passes. */
async function retryWhileIndexLocked(action: () => Promise<void>): Promise<void> {
  const deadline = Date.now() + INDEX_LOCK_WAIT_MS;
  while (true) {
    try {
      return await action();
    } catch (error) {
      if (!isIndexLocked(error) || Date.now() >= deadline) throw error;
    }
    await Bun.sleep(INDEX_LOCK_POLL_MS);
  }
}

async function run(argv: string[], cwd: string, env?: Record<string, string>): Promise<void> {
  assertSucceeded(argv, await runCommand(argv, { cwd, env }));
}

function assertSucceeded(argv: string[], result: CommandResult): void {
  if (result.exitCode !== 0 || result.killed) throw new Error(`${argv.join(" ")}: ${outputTail(result.output)}`);
}

const checkoutRef = (checkout: SlotCheckout): string => ("branch" in checkout ? checkout.branch : checkout.commit);
const checkoutArgs = (checkout: SlotCheckout): string[] => ("branch" in checkout ? [] : ["--detach"]);

async function assertCheckoutExists(repo: string, checkout: SlotCheckout): Promise<void> {
  const object = "branch" in checkout ? `refs/heads/${checkout.branch}` : `${checkout.commit}^{commit}`;
  const result = await runCommand(["git", "rev-parse", "--verify", "--quiet", object], { cwd: repo });
  if (result.exitCode !== 0) throw new FactoryError("not_found", `${checkoutRef(checkout)} is no ${"branch" in checkout ? "branch" : "commit"} of ${repo}`);
}

export async function isRegisteredWorktree(repo: string, dir: string): Promise<boolean> {
  if (!existsSync(dir)) return false;
  const listing = await step("git worktree list", () => git(runCommand, repo, ["worktree", "list", "--porcelain"]));
  const folder = realpathSync(dir);
  return listing.split("\n").some((line) => line.startsWith("worktree ") && resolve(line.slice("worktree ".length)) === folder);
}

async function resetToCheckout(repo: string, dir: string, checkout: SlotCheckout, keptPaths: readonly string[]): Promise<void> {
  // The submodules are read from the primary's index, the reset writes the folder's own.
  const [submodules] = await allEnded([submodulePaths(repo), git(runCommand, dir, ["reset", "--quiet", "--hard"])]);
  const excluded = ["/.deps", ...keptPaths, ...submodules.map((path) => `/${path}`)];
  await git(runCommand, dir, ["clean", "-ffdxq", ...excluded.flatMap((path) => ["-e", path])]);
  const target = "branch" in checkout ? [checkout.branch] : ["--detach", checkout.commit];
  await git(runCommand, dir, [...PARALLEL_CHECKOUT, "checkout", "--quiet", "--force", ...target]);
}

/** Replaces the folder's `.venv`, which may hold what its former user installed, by a fresh overlay; none without `agent-venv` or a primary `.venv`. */
async function renewOverlayVenv(repo: string, dir: string): Promise<void> {
  await rm(join(dir, ".venv"), { recursive: true, force: true });
  if (onPath("agent-venv") === null || !isExecutable(join(repo, ".venv", "bin", "python"))) return;
  // uv would read `uv.toml` and `pyproject.toml`, which the checkout may be writing at that moment.
  await run(["agent-venv"], dir, { UV_NO_CONFIG: "1" });
}

function isExecutable(path: string): boolean {
  try {
    accessSync(path, constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

/**
 * The paths of the initialised submodules, nested ones too. Read from the index, as `git submodule` is a shell script of
 * about eight processes, run for every folder prepared.
 */
async function submodulePaths(repo: string): Promise<string[]> {
  const entries = nulList(await git(runCommand, repo, ["ls-files", "-z", "--format=%(objectmode) %(path)"]));
  const submodules = entries.filter((entry) => entry.startsWith(SUBMODULE_MODE)).map((entry) => entry.slice(SUBMODULE_MODE.length + 1));
  const initialised = submodules.filter((path) => existsSync(join(repo, path, ".git")));
  const withNested = initialised.map(async (path) => [path, ...(await submodulePaths(join(repo, path))).map((nested) => join(path, nested))]);
  return (await allEnded(withNested)).flat();
}

/** The files of every initialised submodule of the primary, without `.git`, into its still empty directory. */
async function copySubmoduleFiles(repo: string, dir: string): Promise<void> {
  for (const path of await submodulePaths(repo)) {
    const target = join(dir, path);
    if (!existsSync(target) || readdirSync(target).length > 0) continue;
    const sources = readdirSync(join(repo, path)).filter((name) => name !== ".git");
    for (const name of sources) await run(["cp", "-a", "--reflink=auto", join(repo, path, name), target], dir);
  }
}

/** Package directories (relative) of the primary checkout that hold a `node_modules`, as agent-worktree finds them. */
async function primaryPackageDirs(repo: string): Promise<string[]> {
  const argv = ["find", ".", "-mindepth", "1", "-maxdepth", PACKAGE_SEARCH_DEPTH, "(", "-name", ".git", "-o", "-name", ".venv", ")", "-prune", "-o", "-name", "node_modules", "-prune", "-print"];
  const result = await runCommand(argv, { cwd: repo, maxStdoutChars: 1_000_000 });
  if (result.exitCode !== 0) throw new Error(`find node_modules: ${outputTail(result.output)}`);
  return result.stdout.split("\n").filter((line) => line !== "").map((line) => dirname(line).replace(/^\.\//, ""));
}

/** The name of the package directory's lockfile. */
function lockfileName(packageDir: string): string | undefined {
  return PACKAGE_LOCKFILES.find((name) => existsSync(join(packageDir, name)));
}

/** sha1 of the package directory's lockfile, "" without one. */
async function lockfileHash(packageDir: string): Promise<string> {
  const lockfile = lockfileName(packageDir);
  if (lockfile === undefined) return "";
  return createHash("sha1").update(await readFile(join(packageDir, lockfile))).digest("hex");
}

/**
 * Changes with whatever makes an npm install of the package directory do something; null when npm does not install it.
 * - The manifest, the lockfile and npm's own record of what it installed, which every npm install rewrites
 * - The times of `node_modules` and its scope folders, which change when a package is added or removed by hand
 * - Not the folder's own path: a clone has the stamp of what it was cloned from
 */
async function npmInstallStamp(packageDir: string): Promise<string | null> {
  const modules = join(packageDir, "node_modules");
  const installedRecord = join(modules, ".package-lock.json");
  if (lockfileName(packageDir) !== "package-lock.json" || !existsSync(installedRecord)) return null;
  const hash = createHash("sha1");
  for (const file of [join(packageDir, "package.json"), join(packageDir, "package-lock.json"), installedRecord]) hash.update(await readFile(file));
  const scopes = readdirSync(modules).filter((name) => name.startsWith("@")).sort();
  for (const name of ["", ...scopes]) hash.update(`${name}:${statSync(join(modules, name)).mtimeMs};`);
  return hash.digest("hex");
}

/** A slot folder's primary checkout `repo`, the folder `dir`, where its packages record lives and the package directories to look at. */
interface PackagesFolder {
  repo: string;
  dir: string;
  recordPath: string;
  packageDirs: string[];
}

/** `dir` as a slot folder: the top of a linked worktree whose git dir holds the packages record; null else. */
async function slotPackagesFolder(dir: string): Promise<PackagesFolder | null> {
  if (!existsSync(dir)) return null;
  const argv = ["git", "rev-parse", "--show-toplevel", "--absolute-git-dir", "--path-format=absolute", "--git-common-dir"];
  const result = await runCommand(argv, { cwd: dir, maxStdoutChars: REV_PARSE_STDOUT_CHARS });
  if (result.exitCode !== 0) return null;
  const [topLevel, gitDir, commonDir] = result.stdout.trim().split("\n");
  const recordPath = join(gitDir, PACKAGES_RECORD);
  // A directory inside a slot folder shares its git dir: only the folder itself is refreshed
  const isSlotFolder = resolve(topLevel) === realpathSync(dir) && existsSync(recordPath);
  if (!isSlotFolder) return null;
  const repo = dirname(commonDir);
  return { repo, dir, recordPath, packageDirs: await packageDirsOf(repo, recordPath) };
}

async function readPerPackageDir(recordPath: string): Promise<PerPackageDir> {
  return existsSync(recordPath) ? JSON.parse(await readFile(recordPath, "utf8")) : {};
}

/** `slotPackagesFolder` for a folder that is being prepared; reads nothing its checkout changes. */
async function locatePackages(repo: string, dir: string): Promise<PackagesFolder> {
  const recordPath = join(await git(runCommand, dir, ["rev-parse", "--absolute-git-dir"]), PACKAGES_RECORD);
  return { repo, dir, recordPath, packageDirs: await packageDirsOf(repo, recordPath) };
}

/** The package directories to look at: the record's plus the primary's current ones, so also those the primary gained or lost since; none without `agent-subvol`. */
async function packageDirsOf(repo: string, recordPath: string): Promise<string[]> {
  if (onPath("agent-subvol") === null) return [];
  const record = await readPerPackageDir(recordPath);
  return [...new Set([...Object.keys(record), ...(await primaryPackageDirs(repo))])];
}

/** What `updatePackages` leaves to `finishPackages`. */
interface PackagesUpdate {
  folder: PackagesFolder;
  /** The record as it is once the hook ran, but for `mismatched`. */
  record: PackagesRecord;
  /** The package directories cloned anew. */
  cloned: string[];
  /** Those whose `node_modules` only the hook can bring to their lockfile. */
  mismatched: string[];
  isHookDue: boolean;
}

/** Clones anew each package directory's `node_modules` that the record says no longer matches its lockfile, drops those the primary no longer has and installs what is missing. */
async function updatePackages(folder: PackagesFolder, occasion: PackagesOccasion): Promise<PackagesUpdate> {
  const { repo, dir, recordPath, packageDirs } = folder;
  const record = await readPerPackageDir(recordPath);
  const present: string[] = [];
  const cloned: string[] = [];
  let dropped = false;
  for (const packageDir of packageDirs) {
    if (!existsSync(join(dir, packageDir))) continue;
    if (!existsSync(join(repo, packageDir, "node_modules"))) {
      // The primary dropped this package directory's node_modules (e.g. a member moved into a root workspace): so does the slot
      await dropModules(join(dir, packageDir, "node_modules"));
      if (packageDir in record) {
        delete record[packageDir];
        dropped = true;
      }
      continue;
    }
    present.push(packageDir);
    const modules = join(dir, packageDir, "node_modules");
    if (!existsSync(modules) || record[packageDir] !== (await lockfileHash(join(dir, packageDir)))) {
      cloned.push(packageDir);
      delete record[packageDir];
    }
  }
  if (cloned.length > 0) {
    await writeFile(recordPath, JSON.stringify(record));
    await cloneAllModules(folder, cloned);
    for (const packageDir of cloned) record[packageDir] = await lockfileHash(join(repo, packageDir));
  }
  // After every clone: an install in a workspace root also writes the node_modules of its members
  if (existsSync(packagesLock(repo))) {
    for (const packageDir of occasion === "refresh" ? cloned : present) {
      const isInstalled = await bringToLockfile(folder, packageDir, cloned.includes(packageDir));
      if (isInstalled) record[packageDir] = await lockfileHash(join(dir, packageDir));
    }
  }
  const mismatched: string[] = [];
  for (const packageDir of present) {
    if (record[packageDir] !== (await lockfileHash(join(dir, packageDir)))) mismatched.push(packageDir);
  }
  const isNothingCloned = Object.keys(record).length === 0;
  // A snapshot cloned from another directory depth keeps its relative `link:` symlinks broken: the hook must repair them
  const isHookDue = cloned.length > 0 || dropped || mismatched.length > 0 || (occasion === "new folder" && isNothingCloned);
  return { folder, record, cloned, mismatched, isHookDue };
}

/** Runs `hooks.after_create` when it is due, then writes the record. */
async function finishPackages({ folder: { dir, recordPath }, record, mismatched, isHookDue }: PackagesUpdate): Promise<void> {
  if (isHookDue) {
    await runAfterCreate(runCommand, dir);
    for (const packageDir of mismatched) record[packageDir] = await lockfileHash(join(dir, packageDir));
  }
  if (isHookDue || !existsSync(recordPath)) await writeFile(recordPath, JSON.stringify(record));
}

/** Installs what the package directory lacks of its lockfile, unless npm is known to find nothing; false when no install knows its lockfile. */
async function bringToLockfile({ repo, dir, recordPath }: PackagesFolder, packageDir: string, isCloned: boolean): Promise<boolean> {
  const ownStampsPath = join(dirname(recordPath), NPM_STAMPS);
  const cloneStampsPath = join(repo, ".git", NPM_STAMPS);
  const ownStamps = await readPerPackageDir(ownStampsPath);
  const cloneStamps = await readPerPackageDir(cloneStampsPath);
  const folderPath = join(dir, packageDir);
  const stamp = await npmInstallStamp(folderPath);
  // Not the own stamp for a clone: it may be of a folder in which npm repaired what the primary still lacks.
  const knownStamp = (isCloned ? cloneStamps : ownStamps)[packageDir];
  const isComplete = stamp !== null && stamp === knownStamp;
  const outcome = isComplete ? "unchanged" : await installLockedPackages(folderPath);
  if (outcome === "no install") return false;

  const installedStamp = await npmInstallStamp(folderPath);
  if (installedStamp === null) return true;
  if (installedStamp !== ownStamps[packageDir]) await writeAtomic(ownStampsPath, JSON.stringify({ ...ownStamps, [packageDir]: installedStamp }));
  const isCloneFoundComplete = isCloned && !isComplete && outcome === "unchanged";
  if (isCloneFoundComplete) await writeAtomic(cloneStampsPath, JSON.stringify({ ...cloneStamps, [packageDir]: installedStamp }));
  return true;
}

/** Removes `modules`, a snapshot or a plain directory, when it exists. */
async function dropModules(modules: string): Promise<void> {
  if (!existsSync(modules)) return;
  await run(["agent-subvol", "drop", modules], dirname(modules));
  await rm(modules, { recursive: true, force: true });
}

/** The file installs in the primary checkout hold a `flock` on, in a repository that follows this convention. */
const packagesLock = (repo: string): string => join(repo, ".git", "packages.lock");

/**
 * Clones the `node_modules` of every one of `packageDirs`, at once: each btrfs snapshot waits for the disk, together they wait
 * about once.
 */
async function cloneAllModules({ repo, dir }: PackagesFolder, packageDirs: string[]): Promise<void> {
  await allEnded(packageDirs.map((packageDir) => cloneModules(repo, packageDir, join(dir, packageDir, "node_modules"))));
}

/** Drops `modules` (a snapshot, or the plain directory `agent-subvol drop` leaves) and clones the primary's anew. */
async function cloneModules(repo: string, packageDir: string, modules: string): Promise<void> {
  const primaryModules = join(repo, packageDir, "node_modules");
  await dropModules(modules);
  await runBetweenInstalls(repo, ["agent-subvol", "ensure", primaryModules], dirname(modules));
  await runBetweenInstalls(repo, ["agent-subvol", "clone", primaryModules, modules], dirname(modules));
}

/** Runs `argv` while no install runs in the primary checkout, as far as its installs take `packagesLock`. */
async function runBetweenInstalls(repo: string, argv: string[], cwd: string): Promise<void> {
  const lock = packagesLock(repo);
  if (!existsSync(lock)) return run(argv, cwd);
  const result = await runCommand(["flock", "-s", "-w", String(INSTALL_WAIT_SECONDS), "-E", String(LOCK_BUSY_EXIT), lock, ...argv], { cwd });
  if (result.exitCode === LOCK_BUSY_EXIT) throw new Error(`an install in ${repo} still holds ${lock} after ${INSTALL_WAIT_SECONDS} s`);
  assertSucceeded(argv, result);
}

/** Brings the `node_modules` of `packageDir` to its lockfile; "no install" when `LOCKED_INSTALLS` has none for it, "unchanged" only when npm says so. */
async function installLockedPackages(packageDir: string): Promise<"no install" | "installed" | "unchanged"> {
  const install = LOCKED_INSTALLS[lockfileName(packageDir) ?? ""];
  if (install === undefined) return "no install";
  const result = await runCommand(install, { cwd: packageDir });
  if (result.output.includes(BUN_FROZEN_LOCKFILE_REFUSAL)) {
    const repair = "a package.json and bun.lock disagree: repair them on the branch with `bun install` and commit bun.lock";
    throw new Error(`${install.join(" ")}: ${repair}\n${outputTail(result.output)}`);
  }
  assertSucceeded(install, result);
  return NPM_UNCHANGED.test(result.output) ? "unchanged" : "installed";
}
