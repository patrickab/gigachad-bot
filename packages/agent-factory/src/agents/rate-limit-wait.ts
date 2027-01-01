/**
 * The wait before an agent's rerun after the provider's rate limit, for the two places that rerun one: the role
 * children (`role-child.ts`) and a task's coder (`task/thread-task.ts`). `rateLimitError` (`base/pi-events.ts`)
 * recognises the limit.
 * - A used-up subscription limit that applies to the agent's model: the wait lasts until it resets, or until the quota has
 *   room again before that (the backend switched to another account) or paid credit takes over, and uses up no retry
 * - Else (nothing used up, no reset ahead, quota unreadable): a growing wait, `RATE_LIMIT_RETRIES` times
 * - No wait is shorter than the first growing one: a limit hit again right after its reset never loops without a pause
 * - The quota is genai-host's `GET /usage` (body: `UsageBody` of completion-bridge), its one reader. It caches for a
 *   minute, so many agents that hit the limit together ask the provider once. A failed read never fails a run
 * - A role child's wait is noted in its session dir (`noteWait`): the views take its end as the agent's last activity, so a
 *   waiting agent never reads as a hung one
 * - The wait lives in the waiting process: one that dies leaves its task or wave interrupted, as during any run
 */
import { readFile, rm, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { errorText } from "../base/util.ts";
import type { AgentSession } from "./agent-contexts.ts";

/** Growing waits in a row; the n-th is `firstWaitMs() * 2 ** n`: about 31 minutes in all. */
export const RATE_LIMIT_RETRIES = 5;
const FIRST_WAIT_MS = 60_000;
/** How often a wait looks for a cancel. */
export const CANCEL_POLL_MS = 1000;
/** What a rerun sends to the thread that already holds the agent's message. */
export const RATE_LIMIT_RERUN_MESSAGE = "Your last run ended on the provider's rate limit. Continue where you left off.";
const QUOTA_TIMEOUT_MS = 10_000;
const USED_UP_PERCENT = 100;
/** genai-host of production, then of development: copies of `deploy/addresses.json`, which a factory release lacks. */
export const GENAI_HOST_URLS = ["http://127.0.0.1:8301", "http://127.0.0.1:8300"];

/** What is read of a limit in genai-host's `UsageBody`. */
interface UsageLimit {
  window: string;
  /** Display name of the only model it covers; absent: it covers the whole account. */
  label?: string;
  usedPercent: number;
  resetsAt: string | null;
}
interface UsageReport {
  provider: string;
  limits?: UsageLimit[];
  error?: { message: string };
}

export interface RateLimitWait {
  until: Date;
  /** It ends with a known reset, which may be days away. */
  isForReset: boolean;
  /** The retries used up once it is over. */
  retriesUsed: number;
  /** Why it waits, and until when. */
  text: string;
}

/** `FACTORY_RATE_LIMIT_WAIT_MS` replaces a minute. */
const firstWaitMs = (): number => Number(process.env.FACTORY_RATE_LIMIT_WAIT_MS) || FIRST_WAIT_MS;

/** The wait before the next run of an agent on `model` (provider/id) that hit a rate limit; null: its retries are used up. */
export async function rateLimitWait(model: string, retriesUsed: number): Promise<RateLimitWait | null> {
  let cause: string;
  try {
    const reset = usedUpLimitReset(await readUsageReports(), model);
    if (reset !== null) {
      const earliestMs = Math.max(reset.getTime(), Date.now() + firstWaitMs());
      const spreadMs = Math.random() * firstWaitMs();
      const until = new Date(earliestMs + spreadMs);
      return { until, isForReset: true, retriesUsed, text: `its limit is used up, resumes at ${timeText(until)}` };
    }
    cause = "no used-up limit with a reset ahead";
  } catch (error) {
    cause = `the quota could not be read: ${errorText(error)}`;
  }
  if (retriesUsed >= RATE_LIMIT_RETRIES) return null;
  const until = new Date(Date.now() + firstWaitMs() * 2 ** retriesUsed);
  return { until, isForReset: false, retriesUsed: retriesUsed + 1, text: `${cause}, retry ${retriesUsed + 1} of ${RATE_LIMIT_RETRIES} at ${timeText(until)}` };
}

/** Sleeps until `until`, ending within a second once `cancelled()`; answers whether it slept to the end. */
export async function waitUnlessCancelled(until: Date, cancelled: () => boolean): Promise<boolean> {
  const end = until.getTime();
  while (Date.now() < end) {
    if (cancelled()) return false;
    await Bun.sleep(Math.min(CANCEL_POLL_MS, Math.max(0, end - Date.now())));
  }
  return !cancelled();
}

/** Sleeps through `wait`, or until `model` has quota again or can go on by paid credit before the reset; answers false once `cancelled()`. */
export async function waitForQuota(wait: RateLimitWait, model: string, cancelled: () => boolean): Promise<boolean> {
  if (!wait.isForReset) return waitUnlessCancelled(wait.until, cancelled);
  for (;;) {
    // Spread, so that agents waiting together do not all start again at once.
    const nextLook = new Date(Date.now() + firstWaitMs() * (1.5 + Math.random()));
    if (nextLook >= wait.until) return waitUnlessCancelled(wait.until, cancelled);
    if (!(await waitUnlessCancelled(nextLook, cancelled))) return false;
    if ((await hasQuota(model)) || (await hasCredit(model))) return true;
  }
}

/** Whether the provider reports limits and none that applies to `model` is used up; false when the quota is unreadable. */
async function hasQuota(model: string): Promise<boolean> {
  try {
    const reports = await readUsageReports();
    const isReported = reports.some(({ provider, limits }) => model.startsWith(`${provider}/`) && limits !== undefined);
    return isReported && usedUpLimitReset(reports, model) === null;
  } catch {
    return false;
  }
}

/** Whether calls of `model` go on by paid credit now; false when genai-host does not say. */
async function hasCredit(model: string): Promise<boolean> {
  const provider = encodeURIComponent(model.split("/", 1)[0]!);
  try {
    return (await askGenaiHost<{ isAvailable?: boolean }>(`/usage/credit?provider=${provider}`)).isAvailable === true;
  } catch {
    return false;
  }
}

const waitNotePath = ({ dir, id }: AgentSession): string => join(dir, `${id}.waits-until`);

/** Notes until when the agent of `session` waits; a later wait replaces it. */
export const noteWait = (session: AgentSession, until: Date): Promise<void> => writeFile(waitNotePath(session), until.toISOString());

/** Forgets the noted wait of `session`: one that was cut short says nothing about a later run of it. */
export const forgetWait = (session: AgentSession): Promise<void> => rm(waitNotePath(session), { force: true });

/** When the last noted wait of `session` ends or ended, in ms; null: it never waited. */
export async function notedWaitEnd(session: AgentSession): Promise<number | null> {
  const noted = await readFile(waitNotePath(session), "utf8").catch(() => null);
  return noted === null ? null : Date.parse(noted);
}

/** A time as a person on this machine reads it: `2026-12-27 14:05 CET`. */
export const timeText = (time: Date): string =>
  time.toLocaleString("sv-SE", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", timeZoneName: "short" });

/** The latest reset still ahead of the used-up limits that apply to `model`; null: none. */
function usedUpLimitReset(reports: readonly UsageReport[], model: string): Date | null {
  const provider = model.split("/", 1)[0]!;
  const report = reports.find((candidate) => candidate.provider === provider);
  if (report?.error !== undefined) throw new Error(report.error.message);
  const modelId = model.slice(provider.length + 1);
  const resetTimesMs = (report?.limits ?? [])
    // Mistral's pay-as-you-go budget: agents draw on the subscription, which has its own windows.
    .filter(({ window }) => window !== "api")
    .filter(({ usedPercent }) => usedPercent >= USED_UP_PERCENT)
    .filter(({ label }) => label === undefined || isLabelOfModel(label, modelId))
    .map(({ resetsAt }) => (resetsAt === null ? NaN : Date.parse(resetsAt)))
    .filter((timeMs) => timeMs > Date.now());
  return resetTimesMs.length === 0 ? null : new Date(Math.max(...resetTimesMs));
}

/** Whether a limit's display name (`Fable`, `Claude Opus 5.6`) names the model `claude-opus-5-6`; one without a version names every version. */
function isLabelOfModel(label: string, modelId: string): boolean {
  const named = nameParts(label);
  const run = nameParts(modelId);
  const isSameFamily = named.words.length > 0 && named.words.every((word) => run.words.includes(word));
  return isSameFamily && (named.version === "" || named.version === run.version);
}

/** A model name's words and its version; longer numbers are release dates. */
function nameParts(name: string): { words: string[]; version: string } {
  return {
    words: name.toLowerCase().match(/[a-z]+/g) ?? [],
    version: (name.match(/\d+/g) ?? []).filter((digits) => digits.length <= 2).join("."),
  };
}

/** The quota reports of the first genai-host that answers. */
const readUsageReports = async (): Promise<UsageReport[]> => (await askGenaiHost<{ reports: UsageReport[] }>("/usage")).reports;

/** The answer to `GET path` of the first genai-host that answers; `GIGACHAD_GENAI_HOST_URL` names another one. */
async function askGenaiHost<Answer>(path: string): Promise<Answer> {
  const stateDir = process.env.XDG_STATE_HOME || join(homedir(), ".local", "state");
  const tokenPath = process.env.GENAI_HOST_TOKEN_FILE || join(stateDir, "gigachad-bot", "genai-host.token");
  const headers = { authorization: `Bearer ${(await readFile(tokenPath, "utf8")).trim()}` };
  const configuredUrl = process.env.GIGACHAD_GENAI_HOST_URL;
  let failure: unknown;
  for (const url of configuredUrl ? [configuredUrl] : GENAI_HOST_URLS) {
    try {
      // Each address gets its own time: one that hangs must not use up the next one's.
      const response = await fetch(`${url}${path}`, { headers, signal: AbortSignal.timeout(QUOTA_TIMEOUT_MS) });
      if (!response.ok) throw new Error(`${url}${path} answered ${response.status}`);
      return (await response.json()) as Answer;
    } catch (error) {
      failure = error;
    }
  }
  throw failure;
}
