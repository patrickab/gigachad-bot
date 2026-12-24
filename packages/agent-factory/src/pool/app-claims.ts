/**
 * The apps agents claim (contract app-slots): the factory's side of the pool that `factory.yaml`'s `app_slots` command runs.
 * - The command takes `claim`, `refresh`, `visit` or `release` with `--holder`, `--worktree` and `--app`, answers one JSON
 *   line on stdout and exits non-zero with the reason on stderr
 * - It runs in the main checkout, so one version of the pool's code serves every branch; what an app is, the claimant's
 *   own `factory.yaml` says
 * - A pi-slot or reading folder has one agent at a time, so freeing it (`pi-slots.ts`) frees its apps whatever its agent
 *   did, and a dead agent's go with its folder. A bare folder serves: the pool runs a commit of its files elsewhere
 * - The holder is the folder with an id of its own per claim: a released holder never gets an app again, so the pool ends a
 *   claim that outlives its agent, and the folder's next agent inherits nothing
 * - A claim leaves a file under `<factory home>/app-claims/`: `release` starts no process for a folder without one, and
 *   the `browser` tool finds the app's URL there
 * - Agents see an app's name and description only
 */
import { createHash, randomUUID } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, readFile, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { type AppSlots, parseFactoryYaml } from "../base/config.ts";
import { git } from "../base/git.ts";
import type { Exec } from "../base/run.ts";
import { factoryHome } from "../base/settings.ts";
import { FactoryError, ifMissing, writeAtomic } from "../base/util.ts";

export const AGENT_BROWSER = "agent-browser";
/** Longer than a cold start and the pool's own wait for memory and CPU. */
const CLAIM_TIMEOUT_MS = 8 * 60_000;
const RELEASE_TIMEOUT_MS = 60_000;
/** A claim is confirmed again after this long: well below the pool's 30 min expiry, and not on every browser command. */
const VISIT_EVERY_MS = 5 * 60_000;

/** The app a folder has: `holder` names it to the pool, `session` its browser's, `screenshots` where that puts them. */
export interface AppClaim {
  app: string;
  url: string;
  folder: string;
  holder: string;
  command: string[];
  session: string;
  screenshots: string;
  checkedAt: number;
}

type Served = { url: string; restarted: string[]; seconds: number };

const claimKey = (folder: string): string => createHash("sha1").update(folder).digest("hex").slice(0, 12);
const claimFile = (folder: string): string => join(factoryHome(), "app-claims", `${claimKey(folder)}.json`);

/** The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse. */
export function appSlotsOf(folder: string): AppSlots | undefined {
  const path = join(folder, "factory.yaml");
  return existsSync(path) ? parseFactoryYaml(readFileSync(path, "utf8")).app_slots : undefined;
}

export function appLines(slots: AppSlots | undefined): string[] {
  return Object.entries(slots?.apps ?? {}).map(([name, description]) => `- ${name}: ${description}`);
}

async function runPool(exec: Exec, { folder, holder, command }: AppClaim, action: string, app: string | undefined, timeoutMs: number): Promise<unknown> {
  const argv = [...command, action, "--holder", holder, "--worktree", folder, ...(app === undefined ? [] : ["--app", app])];
  const commonDir = await git(exec, folder, ["rev-parse", "--path-format=absolute", "--git-common-dir"]);
  const result = await exec(argv, { cwd: dirname(commonDir.trim()), timeoutMs, maxStdoutChars: 10_000 });
  if (result.timedOut) throw new FactoryError("failed", `${action} did not finish within ${timeoutMs / 1000} s`);
  if (result.exitCode !== 0) throw new FactoryError("refused", result.output.trim().slice(-4000) || `${action} exited ${result.exitCode}`);
  return JSON.parse(result.stdout.trim().split("\n").at(-1) ?? "");
}

async function readClaim(folder: string): Promise<AppClaim | null> {
  const text = await ifMissing(readFile(claimFile(folder), "utf8"), null);
  return text === null ? null : (JSON.parse(text) as AppClaim);
}

const writeClaim = (claim: AppClaim): Promise<void> => writeAtomic(claimFile(claim.folder), JSON.stringify(claim));

/** Keeps what the pool answered, unless the folder was freed meanwhile. */
async function updateClaim(claim: AppClaim): Promise<void> {
  if ((await readClaim(claim.folder))?.holder !== claim.holder) throw new FactoryError("refused", "the app was released meanwhile");
  await writeClaim(claim);
}

/** Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time. */
export async function serveApp(exec: Exec, folder: string, action: "claim" | "refresh", app: string): Promise<Served> {
  const command = appSlotsOf(folder)?.command;
  if (command === undefined) throw new FactoryError("refused", "this repository's factory.yaml declares no apps");
  const earlier = await readClaim(folder);
  if (earlier !== null && earlier.app !== app) throw new FactoryError("refused", `you hold the app ${earlier.app}: release it first`);
  const key = claimKey(folder);
  const screenshots = join(factoryHome(), "app-claims", `${key}-screenshots`);
  await mkdir(screenshots, { recursive: true });
  // Before the pool is asked: a claim whose caller dies meanwhile is still released with the folder.
  const holder = earlier?.holder ?? `${folder}#${randomUUID()}`;
  const claim: AppClaim = { app, url: earlier?.url ?? "", folder, holder, command, session: `app-${key}`, screenshots, checkedAt: Date.now() };
  await writeClaim(claim);
  const served = (await runPool(exec, claim, action, app, CLAIM_TIMEOUT_MS)) as Served;
  await updateClaim({ ...claim, url: served.url, checkedAt: Date.now() });
  return served;
}

/** The app `folder` has for its browser, null without one. Refused once the pool took it back. */
export async function visitedApp(exec: Exec, folder: string): Promise<AppClaim | null> {
  const claim = await readClaim(folder);
  if (claim === null || claim.url === "") return null;
  if (Date.now() - claim.checkedAt < VISIT_EVERY_MS) return claim;
  const url = (await runPool(exec, claim, "visit", claim.app, RELEASE_TIMEOUT_MS)) as string;
  const visited = { ...claim, url, checkedAt: Date.now() };
  await updateClaim(visited);
  return visited;
}

/** Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a failure the folder has nothing either: the pool takes the app back by itself. */
export async function releaseApps(exec: Exec, folder: string): Promise<boolean> {
  const claim = await readClaim(folder);
  if (claim === null) return false;
  await closeBrowser(exec, claim.session).catch(() => undefined);
  try {
    await runPool(exec, claim, "release", undefined, RELEASE_TIMEOUT_MS);
  } finally {
    await rm(claimFile(folder), { force: true });
    await rm(claim.screenshots, { recursive: true, force: true });
  }
  return true;
}

/** Closes the browser of `session`; agent-browser exits 0 also when none runs. */
export async function closeBrowser(exec: Exec, session: string): Promise<void> {
  const result = await exec([AGENT_BROWSER, "--session", session, "close"], { cwd: process.cwd(), timeoutMs: RELEASE_TIMEOUT_MS });
  if (result.exitCode !== 0) throw new Error(`agent-browser close of session ${session} failed: ${result.output.trim().slice(-500)}`);
}
