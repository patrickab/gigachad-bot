/**
 * The architect of a plan store: a read-only child (`runRoleChild`, role `architect`) that reads the plan, the map,
 * the store's contracts and the graph of open plans, sets the links of its plan's goals (`graph.apply`), writes the
 * contracts between the specifications (`contract_write`) and ends with `architect_done`: its decisions and per
 * specification the contracts it provides and consumes.
 * - Its run carries its turn's id (`architectRun`), which signs its changes of the graph; the waves are declared after
 *   the done turn, so those links hold from the start
 * - It hands them over with the tool `architect_done`, checked by `checkArchitectDone` (`architecture-result.ts`); a turn
 *   whose hand-over is missing or stays refused fails
 * - Asked by the plan record's `architect: yes` (`architectPending`); `startArchitect` starts its detached runner
 *   (`architect-runner.ts`) as a job of `src/base/job.ts` (`architectJob`, id: the store, the origin a runner argument),
 *   which holds `<architectDir>/lock`; a job is ended when its latest turn has an `end`
 * - A turn whose runner died has no `end` (`cutOffTurns`): the due plans' sweep (`plan-due.ts`) starts the architect again
 *   until `MAX_CUT_OFF_TURNS` in a row were cut off, then the plan reads stuck (`plan-standing.ts`)
 * - Its records live in `<factory home>/architects/<store URI-encoded>/`: `log.jsonl` (turns and their ends), one
 *   directory per turn (its fresh session and `brief.md`), `lock` and `runner.log`
 * - Every append to a log rewrites the empty marker `architects/<store URI-encoded>.changed`: the notifier watches
 *   `architectsDir()` alone, so one watch hears every store
 * - A turn runs in a reading folder at the tip of the plan's central branch (detached), released after the turn
 * - The planner (`planner.ts`) keeps its records with `planJobRecords` and reads its hand-over with `handedOver`, too
 */
import { mkdir, readdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { contractNames, contractsByStability, readContract } from "../wave/contracts.ts";
import { git } from "../base/git.ts";
import { planRecordOf } from "./plan-store.ts";
import { readPlanState } from "./plan-state.ts";
import { type Job, type JobKind, startJob } from "../base/job.ts";
import { compose } from "../agents/context-launcher.ts";
import { deliveredUses, goalMap } from "../agents/context-map.ts";
import { recordMapUse } from "../agents/map-use.ts";
import { ARCHITECT_DONE, type ArchitectDone } from "agent-definitions/contracts";
import { Log, record } from "memory-store";
import type { AgentContract } from "agent-definitions/contracts";
import type { AgentLaunch, SpecificationContracts } from "../answers.ts";
import { composedPrompt, runRoleChild, withRoleSlot, type ComposedPrompt, type RoleRun } from "../agents/role-child.ts";
import { runCommand } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { FactoryError, ifMissing, isBusy } from "../base/util.ts";
import { loadSettings } from "../base/config.ts";
import { resolveSettings, roleTier } from "../base/settings.ts";
import { checkArchitectDone } from "./architecture-result.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

export type ArchitectEvent =
  | { at: string; kind: "launch"; id: string; agent: AgentLaunch }
  | { at: string; kind: "turn"; id: string; origin: string | null }
  | ({ at: string; kind: "end"; id: string; state: "done" } & ArchitectDone)
  | { at: string; kind: "end"; id: string; state: "failed"; error: string };
type Distribute<T> = T extends unknown ? Omit<T, "at"> : never;

/**
 * The records of a plan agent's jobs in `<factory home>/<folder>/`: per job id a directory, the id URI-encoded, with
 * `log.jsonl`, `lock` and `runner.log`. Every append rewrites the empty marker beside it, `<directory>.changed`.
 */
export function planJobRecords<Event extends Record<string, unknown>>(folder: string, kind: ReturnType<typeof record>) {
  const root = (): string => join(factoryHome(), folder);
  const dir = (id: string): string => join(root(), encodeURIComponent(id));
  const log = (id: string) => new Log(kind, join(dir(id), "log.jsonl"), {});
  return {
    root,
    dir,
    files: (id: string) => ({ lock: join(dir(id), "lock"), log: join(dir(id), "runner.log") }),
    ids: async (): Promise<string[]> => {
      const entries = await ifMissing(readdir(root(), { withFileTypes: true }), []);
      return entries.filter((entry) => entry.isDirectory()).map((entry) => decodeURIComponent(entry.name));
    },
    read: async (id: string) => (await log(id).since(0)).map(({ at, data }) => ({ at, ...data }) as Event & { at: string }),
    append: async (id: string, event: Event): Promise<void> => {
      await log(id).event(event, "factory");
      // The event is recorded: a marker that cannot be written only delays its notice to the notifier's slow look.
      await writeFile(`${dir(id)}.changed`, "").catch(() => undefined);
    },
  };
}

/** What a plan agent's run handed over; throws why there is nothing. */
export function handedOver<T>(role: "architect" | "planner", run: RoleRun | null, contract: AgentContract<T>): T {
  if (run === null) throw new FactoryError("failed", `the ${role} got no reading folder`);
  const { end, edited, handOver } = run;
  if (end.kind !== "settled") throw new FactoryError("failed", `the ${role}'s run ended ${end.kind}: ${end.error}`);
  if (edited.length > 0) throw new FactoryError("failed", `the ${role} changed its worktree (${edited.join(", ")})`);
  if (handOver.kind === "missing") throw new FactoryError("failed", `the ${role} ended without ${contract.name}`);
  if (handOver.kind === "refused") throw new FactoryError("failed", `the ${role}'s ${contract.name} was refused: ${handOver.reason}`);
  return handOver.value as T;
}

const architectRecords = planJobRecords<Distribute<ArchitectEvent>>("architects", record("architect_turn", { describe: "an architect turn's start and end", fields: {} }));
export const { root: architectsDir, dir: architectDir, read: readArchitectLog, append: appendArchitectEvent } = architectRecords;

/** The store's latest turn, undefined before its first. */
type ArchitectTurnEvent = Extract<ArchitectEvent, { kind: "turn" }>;
const latestTurn = (events: ArchitectEvent[]): ArchitectTurnEvent | undefined =>
  events.findLast((event): event is ArchitectTurnEvent => event.kind === "turn");

/** The architect of a plan store as a detached job: its record is the store's `log.jsonl`. */
export const architectJob: JobKind<ArchitectEvent[]> = {
  name: "architect",
  runner: join(import.meta.dirname, "architect-runner.ts"),
  files: architectRecords.files,
  ids: architectRecords.ids,
  read: readArchitectLog,
  ended: (events) => {
    const turn = latestTurn(events);
    return turn !== undefined && events.some((event) => event.kind === "end" && event.id === turn.id);
  },
  origin: (events) => latestTurn(events)?.origin ?? null,
};

/** How many turns in a row may be cut off before the factory stops starting the architect again by itself. */
export const MAX_CUT_OFF_TURNS = 3;

/** How many of the architect's latest turns in a row died without an end; 0 while its runner lives or once its latest turn ended. */
export function cutOffTurns({ state, record: events }: Job<ArchitectEvent[]>): number {
  if (state !== "interrupted") return 0;
  const lastEnd = events.findLastIndex((event) => event.kind === "end");
  return events.slice(lastEnd + 1).filter((event) => event.kind === "turn").length;
}

// DECISION GATE: Whether a plan store needs the architect: factory, from its plan record's `architect: yes` until a done turn; never by default
/** Whether the store's plan record asks for the architect and no turn of it ended done. */
export async function architectPending(store: string): Promise<boolean> {
  const plan = await readPlanState(store);
  if (plan === null) return false;
  const { record } = await planRecordOf(plan);
  if (record.architect !== "yes") return false;
  return !(await readArchitectLog(store)).some((event) => event.kind === "end" && event.state === "done");
}

/** The contracts of each specification from the store's last done architect turn; empty before one. */
export async function architectContracts(store: string): Promise<SpecificationContracts[]> {
  const done = (await readArchitectLog(store)).findLast((event) => event.kind === "end" && event.state === "done");
  return done?.kind === "end" && done.state === "done" ? done.specifications : [];
}

/** Starts the store's detached architect runner; false when one lives. */
export async function startArchitect(store: string, origin: string | null): Promise<boolean> {
  return await startJob(architectJob, store, { env: process.env, cwd: import.meta.dirname, args: [origin ?? ""] }).then(
    () => true,
    (error: unknown) => {
      if (isBusy(error)) return false;
      throw error;
    },
  );
}

/** Every contract of the store with its facts. */
async function contractsSection(store: string): Promise<string[]> {
  const names = await contractNames(store);
  if (names.length === 0) return ["(none)"];
  const texts = await Promise.all(contractsByStability(names).map(async (name) => [`### ${name}`, "", ...[...(await readContract(store, name, true))].map(([path, text]) => `#### ${path}\n\n${text}\n`)]));
  return texts.flat();
}

/** The architect's brief in `worktree`; the overviews its map holds are recorded for the session `sessionId`. */
async function architectBrief(input: ArchitectInput, worktree: string, sessionId: string): Promise<ComposedPrompt> {
  const map = await goalMap(worktree, input.planDocument);
  await recordMapUse(input.plan, deliveredUses(map.delivered, "architect", sessionId));
  const context = await compose("architect", {
    root: worktree,
    ...map.inputs,
    planDocument: input.planDocument,
    planContracts: (await contractsSection(input.plan)).join("\n").trim(),
    openGraph: input.openGraph,
    header: `# Architecting the plan ${input.plan}\n\nThe code is in ${worktree} (the plan's central branch, read only).`,
    instruction: `Set the links of this plan's goals and write the contracts between its specifications, then hand over with ${ARCHITECT_DONE.name}.`,
  });
  return composedPrompt(context);
}

type ArchitectInput = { plan: string; repo: string; branch: string; planDocument: string; openGraph: string; origin: string | null };

/** One turn: its directory, reading folder and child; the done call's details, throws why there are none. */
async function architectTurnResult(input: ArchitectInput, turn: string, log: (text: string) => void): Promise<ArchitectDone> {
  const dir = join(architectDir(input.plan), turn);
  await mkdir(dir, { recursive: true });
  const tip = await git(runCommand, input.repo, ["rev-parse", `${input.branch}^{commit}`]);
  // DECISION GATE: Architect tier and thinking: factory, from the repo's `architect` role tier; thinking fixed at medium
  const settings = resolveSettings([await loadSettings(input.repo)]);
  const tier = roleTier(settings, "architect");
  const agent: AgentLaunch = { tier, model: settings.models[tier], thinking: "medium" };
  const values = { [AGENT_VALUE.architectPlan]: input.plan, [AGENT_VALUE.architectRun]: turn };
  const slotRequest = { repo: input.repo, commit: tip, owner: { kind: "plan" as const, id: input.plan }, child: false, cancelled: () => false };
  const run = await withRoleSlot(slotRequest, async (slot) => {
    const briefFile = join(dir, "brief.md");
    const sessionId = crypto.randomUUID();
    const brief = await architectBrief(input, slot.dir, sessionId);
    await writeFile(briefFile, brief.text);
    const prompt = `The plan needs your architecture: its brief is in ${briefFile}, read it with the read tool.`;
    const launch = { slot, dir, sessionId, agentRole: "architect" as const, handle: `architect:${input.plan}`, caller: { kind: "plan" as const, id: input.plan }, agent, rolePrompt: undefined, prompt, promptParts: brief.parts, values, log, cancelled: () => false, handOver: { contract: ARCHITECT_DONE, expect: "required" as const, check: checkArchitectDone } };
    await appendArchitectEvent(input.plan, { kind: "launch", id: turn, agent });
    return await runRoleChild("architect", launch);
  });
  return handedOver("architect", run, ARCHITECT_DONE);
}

/** Runs one architect turn between its `turn` and `end` events; answers why it failed, null when done. */
export async function runArchitect(input: ArchitectInput, log: (text: string) => void): Promise<string | null> {
  const id = crypto.randomUUID();
  await appendArchitectEvent(input.plan, { kind: "turn", id, origin: input.origin });
  const result = await architectTurnResult(input, id, log).catch((error: unknown) => (error instanceof Error ? error.message : String(error)));
  if (typeof result === "string") {
    await appendArchitectEvent(input.plan, { kind: "end", id, state: "failed", error: result });
    return result;
  }
  await appendArchitectEvent(input.plan, { kind: "end", id, state: "done", decisions: result.decisions, specifications: result.specifications });
  return null;
}
