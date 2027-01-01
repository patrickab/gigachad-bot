/**
 * The helpers any layer's tests share: it imports base/ alone, so a test that needs nothing above base/ is not picked
 * for a change of a higher layer (`factory/gates.sh --affected`).
 *
 * - Loading it checks that the factory home and memory-store root lie in the temp dir
 * - `copyRepoTemplate`: a copy of a repo made once per process, so two repos share their first commit
 * - `makeCurrentRelease`: a release of the case's own factory home with the package's real code, for tests of which
 *   release a start runs from
 * - `fakePiEngine`: the Pi engine of the tests that run agents as engine threads; its service is stopped by the test
 * - `inReadOnlyView`, with `REAL_SYSTEMD_PATH`: a command in the read-only view a session of a merged workspace has; only
 *   where `isReadOnlyViewTestable`
 * - `putCommandOnPath`: a shell script that stands in for a command, first on PATH until the fixture sets PATH back
 * - `caseTests`: a `test` whose body runs in a scope of its own, so an id built from `caseSerial()` stays the test's
 *   even when the body outlives its timeout and the next test has started
 */
import { isUserManagerReachable } from "./control-group.ts";
import { factoryHome, releasesDir } from "./home.ts";
import { ownFactoryRoot } from "./release-roots.ts";
import { LANDED_HISTORY_ENV } from "./run.ts";
import { FactoryError } from "./util.ts";
import { AsyncLocalStorage } from "node:async_hooks";
import { randomBytes } from "node:crypto";
import { expect, spyOn, test as bunTest } from "bun:test";
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";
import type { StoredSettings } from "../answers.ts";
import { stopService } from "../../../harness-bridge/src/pi/client.ts";
import { fakePiNativeCommand } from "../../../harness-bridge/test/support/fakePi.ts";

// Without the preload (bunfig.toml), the factory home and memory-store root are the real ones and fixtures leak into them.
const memoryStoreRoot = process.env.MEMORY_STORE_ROOT;
if (memoryStoreRoot === undefined) throw new Error("MEMORY_STORE_ROOT is unset: run the tests from the repository root so the preload src/test-preload.ts (bunfig.toml) sets it");
const tempDir = resolve(tmpdir());
for (const [name, path] of [["factory home", factoryHome()], ["memory-store root", memoryStoreRoot]]) {
  if (relative(tempDir, resolve(path)).startsWith("..")) {
    throw new Error(`The ${name} ${path} is outside the temp dir: run the tests from the repository root so the preload src/test-preload.ts (bunfig.toml) sets them`);
  }
}

const FAKE_SYSTEMD_DIR = join(process.env.FACTORY_TEST_RUN_FOLDER ?? "", "bin");

/** `path` (a PATH) without the folder of the fake `systemd-run` that `test-preload.ts` puts first. */
export const withoutFakeSystemd = (path: string): string => path.split(":").filter((dir) => dir !== FAKE_SYSTEMD_DIR).join(":");

/** The PATH the tests started with, with the real `systemd-run`. */
export const REAL_SYSTEMD_PATH = withoutFakeSystemd(process.env.PATH ?? "");

/** `command` in a session's read-only view of `workspace`, mounted as harness-bridge does it (`pi/launch.ts`). */
export function inReadOnlyView(workspace: string, command: string[]): string[] {
  return ["bwrap", "--unshare-user", "--dev-bind", "/", "/", "--ro-bind", workspace, workspace, "--chdir", workspace, "--", ...command];
}

/** Whether this machine can mount the view and has a user manager that starts what leaves it. */
export async function isReadOnlyViewTestable(): Promise<boolean> {
  const areToolsInstalled = ["bwrap", "systemd-run"].every((tool) => Bun.which(tool, { PATH: REAL_SYSTEMD_PATH }) !== null);
  if (!areToolsInstalled || !(await isUserManagerReachable())) return false;
  return Bun.spawnSync(inReadOnlyView(tempDir, ["true"])).success;
}

const scope = new AsyncLocalStorage<number>();
let serial = 0;

/** The running test's serial, 1 and up; 0 outside a `caseTests` body. */
export const caseSerial = (): number => scope.getStore() ?? 0;

/** `n` as the last group of an id: 12 digits. */
export const caseDigits = (n = caseSerial()): string => String(n).padStart(12, "0");

/** A `test` whose body (after `setup`, when given) runs in a scope of its own. */
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void {
  return (name, body, timeoutMs) =>
    bunTest(
      name,
      () =>
        scope.run(++serial, async () => {
          await setup?.();
          return body();
        }),
      timeoutMs,
    );
}

/** The git identity and config every fixture runs git with. */
export const GIT_ENV = {
  GIT_CONFIG_GLOBAL: "/dev/null",
  GIT_CONFIG_SYSTEM: "/dev/null",
  GIT_AUTHOR_NAME: "test",
  GIT_COMMITTER_NAME: "test",
  GIT_AUTHOR_EMAIL: "test@example.com",
  GIT_COMMITTER_EMAIL: "test@example.com",
};

export function git(cwd: string, ...args: string[]): string {
  return execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
}

/** `git` as the factory runs it: a landed branch counts as merged (`LANDED_HISTORY_ENV`), where `git` sees the clean history. */
export function factoryGit(cwd: string, ...args: string[]): string {
  return execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], env: { ...process.env, ...LANDED_HISTORY_ENV } }).trim();
}

/** Sets the environment back to `saved`: a variable set since is removed. */
export function restoreEnv(saved: NodeJS.ProcessEnv): void {
  for (const key of Object.keys(process.env)) if (!(key in saved)) delete process.env[key];
  Object.assign(process.env, saved);
}

/** Puts the shell script `script` (with its `#!` line) first on PATH as the command `name`; answers its new folder. */
export function putCommandOnPath(name: string, script: string): string {
  const dir = mkdtempSync(join(tmpdir(), "command-"));
  writeFileSync(join(dir, name), script, { mode: 0o755 });
  process.env.PATH = `${dir}:${process.env.PATH}`;
  return dir;
}

/** Stops every process whose command line holds `home` (a unique temporary directory), then removes it. */
export function removeHome(home: string): void {
  const prefix = `${home}/`;
  const holders = () =>
    readdirSync("/proc")
      .filter((name) => /^\d+$/.test(name) && Number(name) !== process.pid)
      .filter((name) => {
        try {
          return readFileSync(`/proc/${name}/cmdline`, "utf8").includes(prefix);
        } catch {
          return false;
        }
      })
      .map(Number);
  // A parent that dies may have started a child a moment before: kill until none is left.
  for (let round = 0; round < 50 && holders().length > 0; round++) {
    for (const pid of holders()) {
      try {
        process.kill(pid, round < 5 ? "SIGTERM" : "SIGKILL");
      } catch {}
    }
    Bun.sleepSync(20);
  }
  // Dependency checkouts (`dependency-checkouts.ts`) have no write bits: rm could not empty their folders.
  Bun.spawnSync(["chmod", "-R", "u+w", home]);
  rmSync(home, { recursive: true, force: true });
}

export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!(await check())) {
    if (Date.now() > deadline) throw new Error("timed out waiting");
    await Bun.sleep(20);
  }
}

/** Stands in for genai-host's `GET /usage`: answers `answer`, or fails with it, and `GET /usage/credit` with `isCreditAvailable`; other requests go through. The caller restores it. */
export function playQuota(answer: object | Error, isCreditAvailable = false) {
  const tokenPath = join(mkdtempSync(join(tmpdir(), "quota-")), "genai-host.token");
  writeFileSync(tokenPath, "token");
  process.env.GENAI_HOST_TOKEN_FILE = tokenPath;
  const realFetch = globalThis.fetch;
  const play = async (...[input, init]: Parameters<typeof fetch>): Promise<Response> => {
    if (String(input).includes("/usage/credit?")) return Response.json({ isAvailable: isCreditAvailable });
    if (!String(input).endsWith("/usage")) return realFetch(input, init);
    if (answer instanceof Error) throw answer;
    return Response.json(answer);
  };
  return spyOn(globalThis, "fetch").mockImplementation(play as typeof fetch);
}

/** The `FactoryError` `promise` rejects with. */
export async function failure(promise: Promise<unknown>): Promise<FactoryError> {
  const error = await promise.then(
    () => undefined,
    (caught: unknown) => caught,
  );
  if (!(error instanceof FactoryError)) throw new Error(`expected a FactoryError, got ${String(error)}`);
  return error;
}

export async function expectError(promise: Promise<unknown>, code: FactoryError["code"]): Promise<void> {
  expect((await failure(promise)).code).toBe(code);
}

/** Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these runners. */
export const RUN = randomBytes(2).toString("hex");

/** What the played agents and stand-in runners of this test noted of `kind` (`$FACTORY_FAKE_PI_LOG`), oldest first. */
export function noted<T = unknown>(kind: string): T[] {
  const log = process.env.FACTORY_FAKE_PI_LOG as string;
  if (!existsSync(log)) return [];
  return readFileSync(log, "utf8")
    .split("\n")
    .filter((line) => line.startsWith(`${kind} `))
    .map((line) => JSON.parse(line.slice(kind.length + 1)) as T);
}

/** The prompts the stand-in task runners got, oldest first. */
export const prompts = (): string[] => noted<string>("prompt");

/** Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo. */
export function assignAgentValues(values: Record<string, string>): () => void {
  const saved = process.env.FACTORY_PI_SLOT_ASSIGNMENT;
  const dir = mkdtempSync(join(tmpdir(), "factory-assignment-"));
  const file = join(dir, "assignment.json");
  const role = values.FACTORY_AGENT_ROLE ?? "coder";
  writeFileSync(file, JSON.stringify({ role, systemPrompt: "", values, startedAt: Date.now() }));
  process.env.FACTORY_PI_SLOT_ASSIGNMENT = file;
  return () => {
    if (saved === undefined) delete process.env.FACTORY_PI_SLOT_ASSIGNMENT;
    else process.env.FACTORY_PI_SLOT_ASSIGNMENT = saved;
    rmSync(dir, { recursive: true, force: true });
  };
}

/** The template folders by the key of `copyRepoTemplate`: building a repo costs a process per git command. */
const repoTemplates = new Map<string, string>();

/**
 * Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
 * so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
 * path behind: the copy lies elsewhere.
 */
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void {
  let template = repoTemplates.get(key);
  if (template === undefined) {
    // In the run's folder, not the file's: one process may run several files, and this map outlives each one's scratch dir.
    template = mkdtempSync(join(tempDir, "repo-template-"));
    // Without git's template folder: its sample hooks are half the files of a new repo.
    git(template, "init", "--quiet", "--template=", "-b", "main");
    for (const dir of ["hooks", "info"]) mkdirSync(join(template, ".git", dir));
    build(template);
    repoTemplates.set(key, template);
  }
  cpSync(template, repo, { recursive: true });
  // The index holds the inodes of the template's files: a command that trusts it would take every file for changed.
  git(repo, "update-index", "-q", "--refresh");
}

/** Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it. */
export function commitSettings(repo: string, settings: StoredSettings): void {
  const branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD");
  if (branch !== "main") throw new Error(`commitSettings: ${repo} must have main checked out, not ${branch}`);
  const path = join(repo, "factory.yaml");
  const config: unknown = existsSync(path) ? Bun.YAML.parse(readFileSync(path, "utf8")) : null;
  writeFileSync(path, Bun.YAML.stringify({ ...(config as object | null), settings }, null, 2));
  git(repo, "add", "factory.yaml");
  git(repo, "commit", "--quiet", "-m", "settings");
}

/** A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. */
export type FakePiEngine = {
  agentDir: string;
  stateDir: string;
  /** `<factoryHome>/agents.yaml` text whose `engine` key names this engine. */
  agentsYaml(): string;
  /** Stops the engine's service: it outlives the process that started it. */
  stop(): Promise<void>;
};

export function fakePiEngine(dir: string): FakePiEngine {
  const agentDir = join(dir, "pi-agent");
  const stateDir = join(dir, "pi-state");
  mkdirSync(agentDir, { recursive: true });
  return {
    agentDir,
    stateDir,
    agentsYaml: () => Bun.YAML.stringify({ engine: { agentDir, stateDir, piCommand: fakePiNativeCommand() } }),
    stop: () => stopService(stateDir),
  };
}

/** The factory's package inside a release, as in the monorepo. */
const RELEASE_PACKAGE_DIR = join("packages", "agent-factory");

/**
 * Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.
 * Its package and the agents' definitions are copies, free to be broken by a test; the packages it depends on are the
 * checkout's own.
 */
export function makeCurrentRelease(commit: string): string {
  const release = join(releasesDir(), commit);
  const root = join(release, RELEASE_PACKAGE_DIR);
  cpSync(ownFactoryRoot, root, { recursive: true, filter: (path) => !path.endsWith(".test.ts") });
  const checkout = resolve(ownFactoryRoot, "..", "..");
  cpSync(join(checkout, "agents"), join(release, "agents"), { recursive: true });
  symlinkSync(join(checkout, "node_modules"), join(release, "node_modules"));
  const current = join(releasesDir(), "current");
  rmSync(current, { force: true });
  symlinkSync(join(commit, RELEASE_PACKAGE_DIR), current);
  return root;
}
