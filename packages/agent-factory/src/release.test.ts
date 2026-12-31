import { afterAll, beforeEach, expect, test } from "bun:test";
import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readlinkSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, relative } from "node:path";
import { git, GIT_ENV, restoreEnv } from "./base/base-test-kit.ts";
import { nulList } from "./base/git.ts";
import { promote, releasePaths, rollback, status } from "./release.ts";

const scratch = mkdtempSync(join(tmpdir(), "factory-release-test-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));
const savedEnv = { ...process.env };
afterAll(() => restoreEnv(savedEnv));

let caseDir = "";
let repo = "";
let counter = 0;

const releases = () => join(caseDir, "agent", "factory", "releases");
const currentCommit = () => readlinkSync(join(releases(), "current"));
const previousCommit = () => readlinkSync(join(releases(), "previous"));
/** Promotes with a check that passes: the test repo has no CLI of its own. */
const PASSING = { sound: async () => {}, readsLiveState: async () => {} };
const publish = (path: string, commit: string) => promote(path, commit, PASSING);

/** Writes `files` into the repo and commits them; returns the commit. */
function commit(files: Record<string, string>): string {
  for (const [path, text] of Object.entries(files)) {
    mkdirSync(dirname(join(repo, path)), { recursive: true });
    writeFileSync(join(repo, path), text);
  }
  git(repo, "add", "-A");
  git(repo, "commit", "-q", "-m", "change");
  return git(repo, "rev-parse", "HEAD");
}

/** A repo whose package depends on a local package, with its lockfile: installs without the network. */
function initialCommit(): string {
  git(repo, "init", "-q", "-b", "main");
  writeFileSync(join(repo, ".gitignore"), "node_modules\n");
  mkdirSync(join(repo, "dep"));
  writeFileSync(join(repo, "dep", "package.json"), JSON.stringify({ name: "dep", version: "1.0.0" }));
  writeFileSync(join(repo, "package.json"), JSON.stringify({ name: "app", dependencies: { dep: "file:./dep" } }));
  execFileSync("bun", ["install"], { cwd: repo, stdio: "ignore" });
  return commit({ "app.txt": "first\n" });
}

beforeEach(() => {
  counter += 1;
  caseDir = join(scratch, `case-${counter}`);
  repo = join(caseDir, "repo");
  mkdirSync(repo, { recursive: true });
  Object.assign(process.env, { PI_CODING_AGENT_DIR: join(caseDir, "agent"), ...GIT_ENV });
});

test("Promote builds the commit's tree with its dependencies and points current at it", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const release = join(releases(), first);
  expect(currentCommit()).toBe(first);
  expect(readFileSync(join(release, "app.txt"), "utf8")).toBe("first\n");
  expect(existsSync(join(release, "node_modules", "dep", "package.json"))).toBe(true);
  expect(existsSync(join(release, ".git"))).toBe(false);
});

test("current moves to a descendant and never back to an ancestor, whose release is still built", async () => {
  const first = initialCommit();
  const second = commit({ "app.txt": "second\n" });
  await publish(repo, second);
  await publish(repo, first);
  expect(currentCommit()).toBe(second);
  expect(existsSync(join(releases(), first, "app.txt"))).toBe(true);
  const third = commit({ "app.txt": "third\n" });
  await publish(repo, third);
  expect(currentCommit()).toBe(third);
});

test("a failing build leaves current and no release of the commit, and its error names the commit and step", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const unlocked = commit({ "package.json": JSON.stringify({ name: "app", dependencies: { dep: "file:./dep", other: "file:./dep" } }) });
  const failure = await publish(repo, unlocked).then(() => null, (error: Error) => error.message);
  expect(failure).toContain(unlocked);
  expect(failure).toContain("bun install");
  expect(currentCommit()).toBe(first);
  expect(existsSync(join(releases(), unlocked))).toBe(false);
});

test("a one-time script the range adds runs once, from the new release, before the switch", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const runLog = join(caseDir, "script-runs.log");
  const script = `import { appendFileSync, readlinkSync } from "node:fs";
appendFileSync(${JSON.stringify(runLog)}, process.cwd() + " " + readlinkSync(${JSON.stringify(join(releases(), "current"))}) + "\\n");
`;
  const second = commit({ "scripts/migrate-example.ts": script });
  await publish(repo, second);
  const third = commit({ "app.txt": "third\n" });
  await publish(repo, third);
  expect(currentCommit()).toBe(third);
  expect(readFileSync(runLog, "utf8")).toBe(`${join(releases(), second)} ${first}\n`);
});

test("a release whose scenarios fail runs no one-time script and is never current", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const second = commit({ "scripts/migrate-example.ts": "export {};\n" });
  const unsound = { ...PASSING, sound: async () => { throw new Error("a scenario failed"); } };
  const failure = await promote(repo, second, unsound).then(() => null, (error: Error) => error.message);
  expect(failure).toContain("a scenario failed");
  expect(failure).not.toContain("scripts/migrate-example.ts");
  expect(currentCommit()).toBe(first);
});

test("a promotion that fails its scenarios names every failed one", async () => {
  initialCommit();
  // More failures and more output than a gate step's names and a command's kept output hold.
  const names = Array.from({ length: 25 }, (_, index) => `S${index + 1} fails`);
  const failing = (name: string) => `import { test } from "bun:test";\ntest("${name}", () => { throw new Error("x".repeat(5000)); });\n`;
  const broken = commit(Object.fromEntries(names.map((name, index) => [`src/scenarios/case-${index + 1}.test.ts`, failing(name)])));
  const failure = await promote(repo, broken).then(() => "", String);
  const named = [...failure.matchAll(/^failed scenario: (.+)$/gm)].map((match) => match[1]);
  expect(named.sort()).toEqual(names.sort());
});

test("a release that fails its check is built, never current, and the error names the one-time scripts that ran", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const second = commit({ "scripts/migrate-example.ts": "export {};\n" });
  const unreadable = { ...PASSING, readsLiveState: async () => { throw new Error("cannot read the state"); } };
  const failure = await promote(repo, second, unreadable).then(() => null, (error: Error) => error.message);
  expect(failure).toContain("cannot read the state");
  expect(failure).toContain(`current stays ${first}`);
  expect(failure).toContain("scripts/migrate-example.ts");
  expect(currentCommit()).toBe(first);
  expect(existsSync(join(releases(), second))).toBe(true);
});

test("a promotion keeps the release it left as previous, and rollback swaps the two", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const second = commit({ "scripts/migrate-example.ts": "export {};\n" });
  await publish(repo, second);
  expect(previousCommit()).toBe(first);
  const answer = await rollback(repo);
  expect(currentCommit()).toBe(first);
  expect(previousCommit()).toBe(second);
  expect(answer).toContain("scripts/migrate-example.ts");
});

test("rollback without a previous release is refused", async () => {
  await publish(repo, initialCommit());
  expect(await rollback(repo).then(() => null, (error: Error) => error.message)).toContain("no previous release");
});

test("a promotion removes a release older than previous once it is 30 days old, an open session's younger one stays", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const second = commit({ "app.txt": "second\n" });
  await publish(repo, second);
  const third = commit({ "app.txt": "third\n" });
  await publish(repo, third);
  expect(existsSync(join(releases(), first))).toBe(true);
  const old = new Date(Date.now() - 31 * 24 * 60 * 60 * 1000);
  utimesSync(join(releases(), first), old, old);
  const fourth = commit({ "app.txt": "fourth\n" });
  await publish(repo, fourth);
  expect(existsSync(join(releases(), first))).toBe(false);
  expect(existsSync(join(releases(), second))).toBe(true);
});

/** A living process that marked `release` as the plugin does; its command line, like a Pi session's, does not name it. */
async function startReleaseUser(release: string) {
  const script = `import { markReleaseUse } from ${JSON.stringify(join(import.meta.dirname, "base", "release-users.ts"))};
await markReleaseUse(process.env.TEST_RELEASE);
console.log("marked");
process.stdin.resume();`;
  const user = spawn("bun", ["-e", script], { env: { ...process.env, TEST_RELEASE: release }, stdio: ["pipe", "pipe", "inherit"] });
  const [firstOutput] = await Promise.race([once(user.stdout, "data"), once(user, "exit")]);
  expect(String(firstOutput)).toBe("marked\n");
  return user;
}

test("a promotion keeps an old release while a living process marked it, and the next one removes it with its marks", async () => {
  const first = initialCommit();
  await publish(repo, first);
  const release = join(releases(), first);
  const marks = join(releases(), "users", first);
  const user = await startReleaseUser(release);
  try {
    await publish(repo, commit({ "app.txt": "second\n" }));
    const old = new Date(Date.now() - 31 * 24 * 60 * 60 * 1000);
    utimesSync(release, old, old);
    await publish(repo, commit({ "app.txt": "third\n" }));
    expect(existsSync(release)).toBe(true);
    expect(existsSync(join(marks, String(user.pid)))).toBe(true);
  } finally {
    const ended = once(user, "exit");
    user.kill("SIGKILL");
    await ended;
  }
  await publish(repo, commit({ "app.txt": "fourth\n" }));
  expect(existsSync(release)).toBe(false);
  expect(existsSync(marks)).toBe(false);
});

test("status names the current release and the commits waiting for a promotion", async () => {
  const first = initialCommit();
  await publish(repo, first);
  commit({ "app.txt": "second\n" });
  const answer = await status(repo);
  expect(answer).toContain(`current: ${first}`);
  expect(answer).toContain("waiting: 1 commits");
});

/** A bun workspace: the factory depends on `definitions` in `agents/` and on `queue`, which depends on `store`; `unrelated` stands beside them. */
function factoryWorkspace(): string {
  git(repo, "init", "-q", "-b", "main");
  const manifest = (name: string, ...dependencies: string[]) =>
    JSON.stringify({ name, version: "1.0.0", dependencies: Object.fromEntries(dependencies.map((dependency) => [dependency, "workspace:*"])) });
  const files = {
    ".gitignore": "node_modules\n",
    "package.json": JSON.stringify({ name: "mono", private: true, workspaces: ["agents", "packages/*"] }),
    "agents/package.json": manifest("definitions"),
    "packages/agent-factory/package.json": manifest("agent-factory", "definitions", "queue"),
    "packages/queue/package.json": manifest("queue", "store"),
    "packages/queue/index.ts": `export { stored as queued } from "store";\n`,
    "packages/store/package.json": manifest("store"),
    "packages/store/index.ts": `export const stored = "held";\n`,
    "packages/unrelated/package.json": manifest("unrelated"),
  };
  commit(files);
  execFileSync("bun", ["install"], { cwd: repo, stdio: "ignore" });
  return commit({});
}

test("the release resolves the factory's workspace dependencies, and only commits in them wait besides its own", async () => {
  const first = factoryWorkspace();
  await publish(repo, first);
  const script = `import { queued } from "queue"; console.log(queued);`;
  expect(execFileSync("bun", ["-e", script], { cwd: join(releases(), "current"), encoding: "utf8" })).toBe("held\n");
  commit({ "packages/unrelated/index.ts": "export {};\n" });
  expect(await status(repo)).toContain("waiting: nothing");
  commit({ "packages/queue/index.ts": `export const queued = "fixed";\n` });
  expect(await status(repo)).toContain("waiting: 1 commits");
  commit({ "packages/store/index.ts": `export const stored = "fixed";\n` });
  expect(await status(repo)).toContain("waiting: 2 commits");
});

test("the dirs command, which a deploy calls, prints each folder the factory runs on in a line of its own", () => {
  const head = factoryWorkspace();
  const releaseScript = join(import.meta.dirname, "release.ts");
  const printed = execFileSync("bun", [releaseScript, "dirs", repo, head], { encoding: "utf8" });
  expect(printed.trim().split("\n").sort()).toEqual(["agents", "packages/agent-factory", "packages/queue", "packages/store"]);
});

test("a commit that touches only a workspace dependency outside packages/ counts as waiting", async () => {
  await publish(repo, factoryWorkspace());
  commit({ "agents/scout.md": "Look around.\n" });
  expect(await status(repo)).toContain("waiting: 1 commits");
});

test("a release of this repository holds its agent definitions", async () => {
  const repository = join(import.meta.dirname, "..", "..", "..");
  const manifests = ["package.json", "agents/package.json"].map((path) => [path, readFileSync(join(repository, path), "utf8")]);
  git(repo, "init", "-q", "-b", "main");
  const head = commit(Object.fromEntries(manifests));
  expect(await releasePaths(repo, head, "packages/agent-factory")).toContain("agents");
});

/** A factory that moved, scripts included, from the repo's root into `packages/agent-factory` of a bun workspace. */
function moveIntoMonorepo(): string {
  mkdirSync(join(repo, "packages", "agent-factory"), { recursive: true });
  for (const path of ["app.txt", "scripts", "dep", "package.json"]) {
    if (existsSync(join(repo, path))) git(repo, "mv", path, join("packages", "agent-factory", path));
  }
  rmSync(join(repo, "node_modules"), { recursive: true, force: true });
  rmSync(join(repo, "bun.lock"), { force: true });
  writeFileSync(join(repo, "package.json"), JSON.stringify({ name: "mono", private: true, workspaces: ["packages/*"] }));
  writeFileSync(
    join(repo, "packages", "agent-factory", "package.json"),
    JSON.stringify({ name: "agent-factory", dependencies: { dep: "file:./dep" } }),
  );
  mkdirSync(join(repo, "outside"), { recursive: true });
  writeFileSync(join(repo, "outside", "big.txt"), "not part of the release\n");
  execFileSync("bun", ["install"], { cwd: repo, stdio: "ignore" });
  return commit({});
}

test("a factory inside a monorepo: the release holds the workspace, current names its package, moved scripts do not run", async () => {
  initialCommit();
  const first = commit({ "scripts/migrate-once.ts": "throw new Error('ran again')\n" });
  await publish(repo, first);
  const moved = moveIntoMonorepo();
  expect(await publish(repo, moved)).toContain(`release ${moved} is current`);
  expect(currentCommit()).toBe(`${moved}/packages/agent-factory`);
  expect(previousCommit()).toBe(first);
  const release = join(releases(), "current");
  expect(readFileSync(join(release, "app.txt"), "utf8")).toBe("first\n");
  expect(existsSync(join(releases(), moved, "outside"))).toBe(false);
  const outsideOnly = commit({ "outside/big.txt": "changed\n" });
  expect(await status(repo)).toContain("waiting: nothing");
  expect(await publish(repo, outsideOnly)).toContain(`release ${outsideOnly} is current`);
  await rollback(repo);
  expect(currentCommit()).toBe(`${moved}/packages/agent-factory`);
});

/** The test preloads the `bunfig.toml` file names, as absolute paths. */
function testPreloads(bunfig: string): string[] {
  const config = Bun.TOML.parse(readFileSync(bunfig, "utf8")) as { test?: { preload?: string | string[] } };
  return [config.test?.preload ?? []].flat().map((preload) => Bun.resolveSync(preload, dirname(bunfig)));
}

/** The files `file` imports by a relative or workspace path. */
function localImports(file: string): string[] {
  const imports = new Bun.Transpiler({ loader: "ts" }).scanImports(readFileSync(file, "utf8"));
  const resolved = imports.map((imported) => Bun.resolveSync(imported.path, dirname(file)));
  return resolved.filter((path) => path.startsWith("/") && !path.includes("/node_modules/"));
}

test("no test preload of this repository's release, nor what it imports, lies outside the release's paths", async () => {
  const root = join(import.meta.dirname, "..", "..", "..");
  const paths = await releasePaths(root, "HEAD", "packages/agent-factory");
  const released = nulList(git(root, "ls-files", "-z", "--", ...paths));
  const bunfigs = released.filter((path) => basename(path) === "bunfig.toml");
  const loaded = new Set(bunfigs.flatMap((bunfig) => testPreloads(join(root, bunfig))));
  // A set visits what is added while it is walked: this follows the imports to their end.
  for (const file of loaded) for (const imported of localImports(file)) loaded.add(imported);
  const outside = [...loaded].map((file) => relative(root, file)).filter((file) => !paths.some((path) => file === path || file.startsWith(`${path}/`)));
  expect(loaded.size).toBeGreaterThan(0);
  expect(outside).toEqual([]);
});
