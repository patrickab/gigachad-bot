/**
 * What `orchestration_done` takes and does: the orchestrator's answer format, and `recordOrchestration`, which the wave
 * runner runs for a thread's handoff.
 * - The closing's lists hold every entry's text, its `owner_notes` only the owner's (contract owner-notes)
 * - `DECISION` and `decisionEntries` serve the architect's answer too (`plan/architecture-result.ts`)
 */
import { arr, bool, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import { facts } from "../base/store.ts";
import { FactoryError } from "../base/util.ts";
import { CONTRACT_DIR, decisionsFactText, waveContractName, writeWaveContract, type WaveDecision } from "./contracts.ts";
import type { OrchestrationClosing } from "./orchestrator.ts";
import type { OwnerNoteSection } from "./wave-record.ts";
import { findWave } from "./wave-store.ts";

export const ORCHESTRATION_DONE_TOOL = "orchestration_done";
const AUDIENCES = ["owner", "internal"] as const;
/** The closing's audience-marked lists, each with its owner-notes section, in the order `owner_notes` lists them. */
const OWNER_NOTE_SECTIONS = { owner_changes: "can_do", deviations: "differs", limits: "limits", follow_ups: "open" } as const satisfies Record<string, OwnerNoteSection>;

export const DECISION = obj({ decision: str(), reason: str() });

const AUDIENCE = oneOf([...AUDIENCES], {
  description: "owner: the owner sees, uses or must decide it (it goes into the plan's owner notes); internal: how the factory or the code is built",
});
const entries = (description: string, options: { maxItems?: number } = {}) =>
  opt(arr(obj({ text: str(), audience: AUDIENCE }), { ...options, description: `${description}; each {text, audience}` }));

export const ORCHESTRATION_DONE_PARAMS = obj({
  summary: str({ description: "What the wave builds and why, short" }),
  plan_complete: bool({ description: "true: the wave needs no further task as far as you know, so a handoff that leaves nothing open wakes you no more; false: you add tasks after a coder's handoff" }),
  decisions: arr(DECISION, { minItems: 1, description: "Every decision of the wave that still holds, each with the reason a later reader needs not to undo it; they replace those of the closing before" }),
  deviations: entries("Each requirement not met or met differently, with its reason"),
  owner_changes: entries("What the owner sees or does differently and how to try it, one line each"),
  breaking: opt(arr(str(), { description: "Removed or renamed actions, fields, events, stored formats" })),
  follow_ups: entries("Work the goal leaves for later", { maxItems: 2 }),
  limits: entries("Limits and risks the owner meets in use"),
});
export type OrchestrationDoneParams = Static<typeof ORCHESTRATION_DONE_PARAMS>;

const isBlank = (value: string) => value.trim() === "";
/** The non-blank strings of an optional list param ([] when absent). */
const stringList = (values: readonly string[] | undefined): string[] => (values ?? []).filter((value) => !isBlank(value));

/** The audience-marked lists, breaking changes and owner notes of the closing `params` give; throws naming the first entry without a valid audience. */
function closingOf(params: OrchestrationDoneParams): Omit<OrchestrationClosing, "summary" | "plan_complete"> {
  const lists = Object.entries(OWNER_NOTE_SECTIONS).map(([name, section]) => {
    const given = params[name as keyof typeof OWNER_NOTE_SECTIONS] ?? [];
    given.forEach(({ audience }, index) => {
      if (AUDIENCES.includes(audience)) return;
      throw new FactoryError("invalid", `${ORCHESTRATION_DONE_TOOL}: ${name}[${index}].audience must be "owner" or "internal", e.g. {"text": "waves.retry now resumes a blocked wave", "audience": "owner"}`);
    });
    return { name, section, given: given.filter(({ text }) => !isBlank(text)) };
  });
  const texts = Object.fromEntries(lists.map(({ name, given }) => [name, given.map(({ text }) => text)])) as Record<keyof typeof OWNER_NOTE_SECTIONS, string[]>;
  const owner_notes = lists.flatMap(({ section, given }) => given.filter(({ audience }) => audience === "owner").map(({ text }) => ({ section, text })));
  return { ...texts, breaking: stringList(params.breaking), owner_notes };
}

/** `tool`'s decisions; throws naming the first incomplete one. */
export function decisionEntries(decisions: WaveDecision[], tool: string): WaveDecision[] {
  if (decisions.length === 0) throw new FactoryError("invalid", `${tool}: decisions must list at least one {decision, reason}, both non-empty`);
  decisions.forEach(({ decision, reason }, index) => {
    const missing = [isBlank(decision) ? "decision" : "", isBlank(reason) ? "reason" : ""].filter(Boolean);
    if (missing.length > 0) throw new FactoryError("invalid", `${tool}: decision ${index + 1} lacks a non-empty ${missing.join(" and ")}`);
  });
  return decisions;
}

/** Makes `decisions` the one fact `decisions` of the wave's own contract, in place of every fact of earlier closings. */
async function replaceDecisions(decisions: WaveDecision[], ids: { wave: string; plan: string }): Promise<void> {
  const { tag } = (await findWave(ids.wave)).declaration;
  const name = waveContractName(tag);
  const [kept, ...leftovers] = await facts(ids.plan, `${CONTRACT_DIR}/${name}/decisions`);
  const target = kept === undefined ? { op: "add", description: "The wave's decisions and their reasons" } : { op: "update", id: kept.id };
  await writeWaveContract(ids.wave, ids.plan, name, { ...target, path: "decisions", text: decisionsFactText(decisions) });
  for (const { id } of leftovers) await writeWaveContract(ids.wave, ids.plan, name, { op: "retire", path: "decisions", id });
}

/**
 * `orchestration_done`'s effect: checks the closing and stores its decisions in the wave's own contract; answers
 * the closing. Throws `invalid` for a blank summary, an entry without a valid audience or an incomplete decision.
 */
export async function recordOrchestration(params: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<OrchestrationClosing> {
  const { summary, plan_complete } = params;
  if (isBlank(summary)) throw new FactoryError("invalid", `${ORCHESTRATION_DONE_TOOL}: summary must not be empty`);
  const closing = closingOf(params);
  const decisions = decisionEntries(params.decisions, ORCHESTRATION_DONE_TOOL);
  await replaceDecisions(decisions, ids);
  return { summary, plan_complete, ...closing };
}
