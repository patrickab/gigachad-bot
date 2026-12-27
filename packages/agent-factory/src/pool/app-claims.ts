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
 *   the `browser` tool finds the app's URL there. `releaseApps` takes the file away first, and browser session and
 *   screenshots are the claim's own: a release that still runs touches nothing of a newer claim
 * - An agent's `app` and `browser` calls run one after another per folder (`inFolderTurn`), however long a claim takes: the
 *   tool server's own order (`inOrder`) waits only 60 s for an earlier call. Freeing the folder takes no turn, so it ends
 *   a claim that still runs
 * - Agents see an app's name and description only
 */
import { createHash, randomUUID } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, readFile, rename, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { pool } from "memory-store/slot-pool";
import { type AppSlots, parseFactoryYaml } from "../base/config.ts";
import { git } from "../base/git.ts";
import type { Exec } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { FactoryError, ifMissing, writeAtomic } from "../base/util.ts";

export const AGENT_BROWSER = "agent-browser";
/** Longer than a cold start and the pool's own wait for memory and CPU. */
const CLAIM_TIMEOUT_MS = 8 * 60_000;
const RELEASE_TIMEOUT_MS = 60_000;
/** A claim is confirmed again after this long: well below the pool's 30 min expiry, and not on every browser command. */
const VISIT_EVERY_MS = 5 * 60_000;
/** Longer than the longest single call, a claim. */
const TURN_WAIT_MS = 10 * 60_000;
const TURN_POLL_MS = 100;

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

/** `links` lead to the app's sample content; a pool older than them answers none. */
type Served = { url: string; restarted: string[]; seconds: number; links?: { name: string; url: string }[] };

const claimKey = (folder: string): string => createHash("sha1").update(folder).digest("hex").slice(0, 12);
const claimsDir = (): string => join(factoryHome(), "app-claims");
const claimFile = (folder: string): string => join(claimsDir(), `${claimKey(folder)}.json`);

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

/** Takes the claim off `folder`: from then on the folder has none and can get a new one. */
async function takeClaim(folder: string): Promise<AppClaim | null> {
  const takenFile = `${claimFile(folder)}.${randomUUID()}`;
  const isTaken = await ifMissing(rename(claimFile(folder), takenFile).then(() => true), false);
  if (!isTaken) return null;
  const claim = JSON.parse(await readFile(takenFile, "utf8")) as AppClaim;
  await rm(takenFile);
  return claim;
}

function newClaim(folder: string, app: string, command: string[]): AppClaim {
  const id = randomUUID();
  const session = `app-${claimKey(folder)}-${id.slice(0, 8)}`;
  return { app, url: "", folder, holder: `${folder}#${id}`, command, session, screenshots: join(claimsDir(), `${session}-screenshots`), checkedAt: Date.now() };
}

/** Runs `call` once the earlier app and browser calls of `folder` ended, first come, first served; refused when they take too long or `signal` aborts the wait. */
export async function inFolderTurn<Result>(folder: string, signal: AbortSignal, call: () => Promise<Result>): Promise<Result> {
  const turns = pool<string>({ dir: join(claimsDir(), `${claimKey(folder)}-turns`), size: 1, pollMs: TURN_POLL_MS });
  const deadline = Date.now() + TURN_WAIT_MS;
  const turn = await turns.take(folder, { choose: () => turns.holdFree(), stop: () => signal.aborted || Date.now() > deadline });
  if (turn === null) throw new FactoryError("busy", "an earlier app or browser call, such as a claim, is still running: call again once it ended");
  try {
    return await call();
  } finally {
    await turns.release(turn);
  }
}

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
  const claim: AppClaim = earlier === null ? newClaim(folder, app, command) : { ...earlier, command, checkedAt: Date.now() };
  await mkdir(claim.screenshots, { recursive: true });
  // Before the pool is asked: a claim whose caller dies meanwhile is still released with the folder.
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
  const claim = await takeClaim(folder);
  if (claim === null) return false;
  await closeBrowser(exec, claim.session).catch(() => undefined);
  try {
    await runPool(exec, claim, "release", undefined, RELEASE_TIMEOUT_MS);
  } finally {
    await rm(claim.screenshots, { recursive: true, force: true });
  }
  return true;
}

/** Closes the browser of `session`; agent-browser exits 0 also when none runs. */
export async function closeBrowser(exec: Exec, session: string): Promise<void> {
  const result = await exec([AGENT_BROWSER, "--session", session, "close"], { cwd: process.cwd(), timeoutMs: RELEASE_TIMEOUT_MS });
  if (result.exitCode !== 0) throw new Error(`agent-browser close of session ${session} failed: ${result.output.trim().slice(-500)}`);
}
