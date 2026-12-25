/**
 * The factory's release against its repository's master (`release.status`) and a promotion started by an action
 * (`release.promote`), for a UI that offers it.
 * - A promotion runs `bun src/release.ts promote <repo> <master head>` of the running release, as `bun run promote`
 *   does (scenario tests included), in a detached job (`job.ts`): the scenarios take minutes
 * - One promotion at a time: it has one job id, whose lock refuses a second; `promotions/last.json` and `last.log` hold
 *   the last one and are replaced when the next starts
 * - Its outcome is read from the `current` link, not from release.ts's exit code: a promotion that does not move
 *   forward exits 0 and leaves `current`
 * - Running work: tasks and open waves whose runner lives, machine-wide; a promotion is refused while any runs
 * - `repo` must be the factory's own repository: its master holds `src/release.ts`
 * - Master is ahead by the commits in the packages the factory runs on (`releasedPathspec`, as in release.ts)
 */
import { existsSync } from "node:fs";
import { lstat, mkdir, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import { factoryPackageDir, git, releasedPathspec } from "../base/git.ts";
import { readJob, runJob, startJob, type JobKind } from "../base/job.ts";
import { runCommand } from "../base/run.ts";
import { factoryHome, linkedCommit, releasesDir } from "../base/settings.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { FactoryError, ifMissing, writeAtomic } from "../base/util.ts";
import { liveRunners } from "../task/launch.ts";
import { listTasks } from "../task/tasks.ts";
import { listWaves, liveWaveRunners } from "./wave-store.ts";

const RELEASE_BRANCH = "master";
const RELEASE_SCRIPT = join(import.meta.dirname, "..", "release.ts");
const LISTED_COMMITS_MAX = 10;
const PROMOTION_ID = "last";

export interface Promotion {
  repo: string;
  /** The release current when it started, null without one: the previous release once it is `ok`. */
  from: string | null;
  /** The master head it promotes: the current release once it is `ok`. */
  to: string;
  /** `failed`: it ended and `current` is not `to`, or its runner stopped before it ended. */
  state: "running" | "ok" | "failed";
  startedAt: string;
  endedAt: string | null;
  /** The output of release.ts's promotion. */
  log: string;
  error: string | null;
}

export interface ReleaseStatus {
  /** The commit of the release the factory runs, null before the first promotion. */
  current: string | null;
  /** When `current` was switched last (a promotion or a rollback), null without a release. */
  promotedAt: string | null;
  master: string;
  /** `current` is not master's head. */
  behind: boolean;
  /** The commits of master not in `current`, and the subjects of the newest `LISTED_COMMITS_MAX` of them. */
  ahead: number;
  commits: string[];
  /** Tasks and waves whose runner lives. */
  running: { tasks: number; waves: number };
  promoting: boolean;
  canPromote: boolean;
  lastPromotion: Promotion | null;
}

type PromotionRecord = Pick<Promotion, "repo" | "from" | "to" | "startedAt"> & { end?: { state: "ok" | "failed"; at: string; error: string | null } };

const promotionsDir = () => join(factoryHome(), "promotions");
const recordPath = () => join(promotionsDir(), `${PROMOTION_ID}.json`);
const currentLink = () => join(releasesDir(), "current");

async function readRecord(): Promise<PromotionRecord> {
  const text = await ifMissing(readFile(recordPath(), "utf8"), null);
  if (text === null) throw new FactoryError("not_found", "no promotion was started");
  return JSON.parse(text) as PromotionRecord;
}

const writeRecord = (record: PromotionRecord) => writeAtomic(recordPath(), `${JSON.stringify(record, null, 2)}\n`);

const promotionKind: JobKind<PromotionRecord> = {
  name: "promotion",
  runner: join(import.meta.dirname, "release-promotion.ts"),
  files: (id) => ({ lock: join(promotionsDir(), `${id}.runner.lock`), log: join(promotionsDir(), `${id}.log`) }),
  ids: async () => (existsSync(recordPath()) ? [PROMOTION_ID] : []),
  read: readRecord,
  ended: (record) => record.end !== undefined,
  origin: () => null,
};

/** The last promotion, null before the first. */
async function lastPromotion(): Promise<Promotion | null> {
  if (!existsSync(recordPath())) return null;
  const { record, state } = await readJob(promotionKind, PROMOTION_ID);
  const { end, ...started } = record;
  const log = promotionKind.files(PROMOTION_ID).log;
  if (end !== undefined) return { ...started, state: end.state, endedAt: end.at, log, error: end.error };
  if (state === "running") return { ...started, state: "running", endedAt: null, log, error: null };
  return { ...started, state: "failed", endedAt: null, log, error: "its runner stopped before it ended" };
}

const currentRelease = () => linkedCommit("current");

/** Master's head of `repo` and the factory package's folder in it; refused unless `repo` holds the factory. */
async function factoryMaster(repo: string): Promise<{ master: string; packageDir: string }> {
  const master = await git(runCommand, repo, ["rev-parse", "--verify", `refs/heads/${RELEASE_BRANCH}^{commit}`]).catch(() => null);
  const packageDir = master === null ? null : await factoryPackageDir(runCommand, repo, master).catch(() => null);
  const hasReleaseScript =
    master !== null && packageDir !== null && (await git(runCommand, repo, ["cat-file", "-e", `${master}:${packageDir === "" ? "" : `${packageDir}/`}src/release.ts`]).then(() => true, () => false));
  if (!hasReleaseScript || master === null || packageDir === null) throw new FactoryError("refused", `${repo} is not the factory's repository: its ${RELEASE_BRANCH} has no src/release.ts`);
  return { master, packageDir };
}

async function runningWork(): Promise<ReleaseStatus["running"]> {
  const taskRunners = await Promise.all((await listTasks()).map(liveRunners));
  const waveRunners = await Promise.all((await listWaves({ scope: "open" })).map((wave) => liveWaveRunners(wave.declaration.id)));
  const live = (runners: number[][]) => runners.filter((pids) => pids.length > 0).length;
  return { tasks: live(taskRunners), waves: live(waveRunners) };
}

/** The current release against master's head of the factory's repository `repo`. */
export async function releaseStatus(repo: string): Promise<ReleaseStatus> {
  const { master, packageDir } = await factoryMaster(repo);
  const current = await currentRelease();
  const waiting = current === null ? master : `${current}..${master}`;
  const pathspec = await releasedPathspec(runCommand, repo, master, packageDir);
  const ahead = Number(await git(runCommand, repo, ["rev-list", "--count", waiting, ...pathspec]));
  const subjects = ahead === 0 ? "" : await git(runCommand, repo, ["log", `--max-count=${LISTED_COMMITS_MAX}`, "--format=%s", waiting, ...pathspec]);
  const switchedAt = await ifMissing(lstat(currentLink()), null);
  const running = await runningWork();
  const promotion = await lastPromotion();
  // In a monorepo master moves with commits outside the factory: only commits in the packages it runs on make it behind
  const behind = current === null || ahead > 0;
  const promoting = promotion?.state === "running";
  const isIdle = running.tasks === 0 && running.waves === 0;
  return {
    current,
    promotedAt: switchedAt?.mtime.toISOString() ?? null,
    master,
    behind,
    ahead,
    commits: subjects === "" ? [] : subjects.split("\n"),
    running,
    promoting,
    canPromote: behind && isIdle && !promoting,
    lastPromotion: promotion,
  };
}

/** Why `status` admits no promotion, null when it does. */
function promotionRefusal(status: ReleaseStatus): string | null {
  if (status.promoting) return "a promotion runs already";
  const { tasks, waves } = status.running;
  if (tasks > 0 || waves > 0) return `work runs: ${tasks} tasks and ${waves} waves; promote once none runs`;
  if (!status.behind) return `the current release holds every commit of ${RELEASE_BRANCH} that touches what the factory runs on`;
  return null;
}

/** `release.promote`: starts the promotion of master's head of `repo`; answers it running. */
export async function startPromotion(repo: string, env: RunnerEnv): Promise<Promotion> {
  const status = await releaseStatus(repo);
  const refusal = promotionRefusal(status);
  if (refusal !== null) throw new FactoryError("refused", `release.promote: ${refusal}`);
  await mkdir(promotionsDir(), { recursive: true });
  const declare = async () => {
    await rm(promotionKind.files(PROMOTION_ID).log, { force: true });
    await writeRecord({ repo, from: status.current, to: status.master, startedAt: new Date().toISOString() });
  };
  await startJob(promotionKind, PROMOTION_ID, { env, cwd: repo, declare });
  const started = await lastPromotion();
  if (started === null) throw new Error("release.promote: the promotion's record is gone");
  return started;
}

/** The runner: release.ts's promotion, its output into the job's log, then the end as `current` shows it. */
async function runPromotion(): Promise<void> {
  const record = await readRecord();
  const promotion = Bun.spawn(["bun", RELEASE_SCRIPT, "promote", record.repo, record.to], { cwd: record.repo, stdout: "inherit", stderr: "inherit" });
  const exitCode = await promotion.exited;
  const current = await currentRelease();
  const isPromoted = current === record.to;
  const error = isPromoted ? null : exitCode === 0 ? `current stays ${current ?? "unset"}` : `release.ts promote exited ${exitCode}: see the log`;
  await writeRecord({ ...record, end: { state: isPromoted ? "ok" : "failed", at: new Date().toISOString(), error } });
}

if (import.meta.main) await runJob(promotionKind, PROMOTION_ID, runPromotion);
