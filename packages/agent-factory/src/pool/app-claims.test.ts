/** An agent's app claim against a stand-in for the pool's command, which logs its arguments. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AGENT_TOOLS } from "../actions/agent-tools.ts";
import { type Exec, runCommand } from "../base/run.ts";
import { appLines, appSlotsOf, inFolderTurn, releaseApps, serveApp, visitedApp } from "./app-claims.ts";

let root: string;
/** agent-browser stays out of the test. */
const exec: Exec = (argv, options) => runCommand(argv[0] === "agent-browser" ? ["true"] : argv, options);
const calls = async (): Promise<string[]> => (await readFile(join(root, "calls"), "utf8").catch(() => "")).trim().split("\n").filter(Boolean);
const neverAborted = new AbortController().signal;

/** Declares a pool whose `action` runs until `finishHeldAction`. */
const declareHeld = (action: string): Promise<void> =>
  declare(`if [ "$0" = ${action} ]; then until [ -e ${join(root, "finish")} ]; do sleep 0.02; done; fi; echo '{"url": "http://127.0.0.1:1/", "restarted": [], "seconds": 2}'`);
const finishHeldAction = (): Promise<void> => writeFile(join(root, "finish"), "");

async function untilCalled(action: string): Promise<void> {
  while (!(await calls()).includes(action)) await Bun.sleep(10);
}

async function declare(script: string): Promise<void> {
  const command = JSON.stringify(["sh", "-c", `echo "$0" >> ${join(root, "calls")}; ${script}`]);
  await writeFile(join(root, "factory.yaml"), `app_slots: ${command}\npreview:\n  apps:\n    main: {description: The whole app}\n`);
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "app-claims-"));
  await runCommand(["git", "init", "-q"], { cwd: root });
  await declare(`echo '{"url": "http://127.0.0.1:1/", "restarted": [], "seconds": 2}'`);
});
afterEach(() => rm(root, { recursive: true, force: true }));

test("agents see an app's name and description", () => {
  expect(appLines(appSlotsOf(root))).toEqual(["- main: The whole app"]);
});

test("a claim passes on the links the pool answers", async () => {
  const links = [{ name: "Markdown document", url: "http://127.0.0.1:1/?open=abc" }];
  await declare(`echo '${JSON.stringify({ url: "http://127.0.0.1:1/", restarted: [], seconds: 2, links })}'`);
  expect((await serveApp(exec, root, "claim", "main")).links).toEqual(links);
});

test.each([
  { pool: "with links", links: [{ name: "Markdown document", url: "http://127.0.0.1:1/?open=abc" }], lines: "\n- Markdown document: http://127.0.0.1:1/?open=abc" },
  { pool: "older than links", links: undefined, lines: "" },
])("the app tool lists the sample links below the app's URL: pool $pool", async ({ links, lines }) => {
  await declare(`echo '${JSON.stringify({ url: "http://127.0.0.1:1/", restarted: [], seconds: 2, links })}'`);
  const appTool = AGENT_TOOLS.find((tool) => tool.name === "app")!;
  const answer = await appTool.execute({ action: "claim" }, { cwd: root, sessionId: "claimant", signal: neverAborted });
  expect(answer).toEqual({ text: `main serves your current files at http://127.0.0.1:1/ (2 s)${lines}`, isError: false });
});

test("a claimed app is the browser's until its folder is freed", async () => {
  expect(await visitedApp(exec, root)).toBeNull();
  expect((await serveApp(exec, root, "claim", "main")).url).toBe("http://127.0.0.1:1/");
  expect((await visitedApp(exec, root))?.url).toBe("http://127.0.0.1:1/");
  expect(await releaseApps(exec, root)).toBe(true);
  expect(await visitedApp(exec, root)).toBeNull();
  expect(await calls()).toEqual(["claim", "release"]);
});

test("a folder without a claim starts no process at its release", async () => {
  expect(await releaseApps(exec, root)).toBe(false);
  expect(await calls()).toEqual([]);
});

test("an app that fails to start tells why and is still released with the folder", async () => {
  await declare(`[ "$0" = claim ] || { echo '[]'; exit; }; echo "page.tsx does not compile" >&2; exit 1`);
  await expect(serveApp(exec, root, "claim", "main")).rejects.toThrow("page.tsx does not compile");
  expect(await visitedApp(exec, root)).toBeNull();
  expect(await releaseApps(exec, root)).toBe(true);
});

test("a claim that outlives its agent leaves the folder's next agent nothing", async () => {
  // The claim runs until the release, as one waiting for memory does, and then still answers an app.
  await declare(`echo "$2" >> ${join(root, "holders")}; if [ "$0" = claim ]; then until grep -q release ${join(root, "calls")}; do sleep 0.02; done; echo '{"url": "http://127.0.0.1:1/", "restarted": [], "seconds": 2}'; else echo '[]'; fi`);
  const late = serveApp(exec, root, "claim", "main").catch((error: unknown) => String(error));
  while (!(await calls()).includes("claim")) await Bun.sleep(10);
  expect(await releaseApps(exec, root)).toBe(true);
  expect(await late).toContain("released meanwhile");
  expect(await visitedApp(exec, root)).toBeNull();
  await serveApp(exec, root, "claim", "main");
  const [first, released, next] = (await readFile(join(root, "holders"), "utf8")).trim().split("\n");
  expect(released).toBe(first);
  expect(next).not.toBe(first);
});

test("an app claimed while the release of the same app runs stays claimed after the release ended", async () => {
  await declareHeld("release");
  await serveApp(exec, root, "claim", "main");
  const released = await visitedApp(exec, root);
  const release = releaseApps(exec, root);
  await untilCalled("release");
  await serveApp(exec, root, "claim", "main");
  await finishHeldAction();
  expect(await release).toBe(true);
  const claimed = await visitedApp(exec, root);
  expect(claimed?.url).toBe("http://127.0.0.1:1/");
  expect(claimed?.holder).not.toBe(released?.holder);
  expect(existsSync(claimed!.screenshots)).toBe(true);
});

test("a browser call made while the claim still runs reaches the app once it serves", async () => {
  await declareHeld("claim");
  const claim = inFolderTurn(root, neverAborted, () => serveApp(exec, root, "claim", "main"));
  await untilCalled("claim");
  const visited = inFolderTurn(root, neverAborted, () => visitedApp(exec, root));
  await finishHeldAction();
  expect((await visited)?.url).toBe("http://127.0.0.1:1/");
  await claim;
});

test("a call that stops waiting for a running claim says so and never runs", async () => {
  await declareHeld("claim");
  const claim = inFolderTurn(root, neverAborted, () => serveApp(exec, root, "claim", "main"));
  await untilCalled("claim");
  await expect(inFolderTurn(root, AbortSignal.abort(), () => releaseApps(exec, root))).rejects.toThrow("still running");
  await finishHeldAction();
  await claim;
  expect(await calls()).toEqual(["claim"]);
});

test("a release that fails still leaves the folder without an app", async () => {
  await declare(`[ "$0" = claim ] && { echo '{"url": "http://127.0.0.1:1/", "restarted": [], "seconds": 2}'; exit; }; echo "no database" >&2; exit 1`);
  await serveApp(exec, root, "claim", "main");
  await expect(releaseApps(exec, root)).rejects.toThrow("no database");
  expect(await visitedApp(exec, root)).toBeNull();
});

test("a worktree's claim runs the main checkout's pool", async () => {
  await writeFile(join(root, "pool.sh"), `#!/bin/sh\necho '{"url": "http://127.0.0.1:2/", "restarted": [], "seconds": 1}'\n`, { mode: 0o755 });
  await writeFile(join(root, "factory.yaml"), `app_slots: [./pool.sh]\npreview:\n  apps:\n    main: {description: The whole app}\n`);
  const git = ["git", "-c", "user.name=t", "-c", "user.email=t@localhost"];
  await runCommand([...git, "add", "factory.yaml"], { cwd: root });
  await runCommand([...git, "commit", "-qm", "base"], { cwd: root });
  await runCommand([...git, "worktree", "add", "-q", join(root, "tree")], { cwd: root });
  expect((await serveApp(exec, join(root, "tree"), "claim", "main")).url).toBe("http://127.0.0.1:2/");
});

test("app_slots without an app is refused", async () => {
  await writeFile(join(root, "factory.yaml"), `app_slots: [x]\n`);
  expect(() => appSlotsOf(root)).toThrow("app_slots needs an app");
});
