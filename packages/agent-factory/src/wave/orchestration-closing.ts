/**
 * What `orchestration_done` takes and does: the orchestrator's answer format, and `recordOrchestration`, which the wave
 * runner runs for a thread's handoff.
 * - The closing's lists hold every entry's text, its `owner_notes` only the owner's (contract owner-notes)
 * - A closing states only the decisions that changed, by key; it is applied to those the wave's own contract holds
 *   (contract closing-changes), so one it does not mention still holds. Every other field is stated whole
 * - `DECISION` and `decisionEntries` serve the architect's answer too (`plan/architecture-result.ts`)
 */
import { arr, bool, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import { FactoryError } from "../base/util.ts";
import { DECISION_KEY, decisionsFactText, readWaveDecisions, waveContractName, writeWaveContract, type KeyedDecision, type WaveDecision } from "./contracts.ts";
import type { OrchestrationClosing } from "./orchestrator.ts";
import type { OwnerNoteSection } from "./wave-record.ts";
import { findWave } from "./wave-store.ts";

export const ORCHESTRATION_DONE_TOOL = "orchestration_done";
const AUDIENCES = ["owner", "internal"] as const;
/** The closing's audience-marked lists, each with its owner-notes section, in the order `owner_notes` lists them. */
const OWNER_NOTE_SECTIONS = { owner_changes: "can_do", deviations: "differs", limits: "limits", follow_ups: "open" } as const satisfies Record<string, OwnerNoteSection>;

export const DECISION = obj({ decision: str(), reason: str() });
const KEYED_DECISION = obj({
  key: str({ description: "Your short name for the decision, kept for it: a-z 0-9 -, at most 40, e.g. sync-wakes-on-conflict" }),
  decision: str(),
  reason: str(),
});

const AUDIENCE = oneOf([...AUDIENCES], {
  description: "owner: the owner sees, uses or must decide it (it goes into the plan's owner notes); internal: how the factory or the code is built",
});
const entries = (description: string, options: { maxItems?: number } = {}) =>
  opt(arr(obj({ text: str(), audience: AUDIENCE }), { ...options, description: `${description}; each {text, audience}` }));

export const ORCHESTRATION_DONE_PARAMS = obj({
  summary: str({ description: "What the wave builds and why, short" }),
  plan_complete: bool({ description: "true: the wave needs no further task as far as you know, so a handoff that leaves nothing open wakes you no more; false: you add tasks after a coder's handoff" }),
  decisions: arr(KEYED_DECISION, {
    description: "Your first closing: every decision of the wave. A later one: only the new ones and the changed ones (whole, under their key); those you do not mention still hold. Each with the reason a later reader needs not to undo it",
  }),
  withdrawn: opt(arr(str(), { description: "Keys of the decisions that no longer hold" })),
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

function requireCompleteDecisions(decisions: readonly WaveDecision[], tool: string): void {
  decisions.forEach(({ decision, reason }, index) => {
    const missing = [isBlank(decision) ? "decision" : "", isBlank(reason) ? "reason" : ""].filter(Boolean);
    if (missing.length > 0) throw new FactoryError("invalid", `${tool}: decision ${index + 1} lacks a non-empty ${missing.join(" and ")}`);
  });
}

/** `tool`'s decisions; throws for none or naming the first incomplete one. */
export function decisionEntries(decisions: WaveDecision[], tool: string): WaveDecision[] {
  if (decisions.length === 0) throw new FactoryError("invalid", `${tool}: decisions must list at least one {decision, reason}, both non-empty`);
  requireCompleteDecisions(decisions, tool);
  return decisions;
}

/**
 * The decisions in force after a closing that states `stated` and withdraws `withdrawn`: a changed one keeps its place,
 * new ones come last. Throws `invalid` for what a closing may not state.
 */
function appliedDecisions(inForce: readonly KeyedDecision[], stated: readonly KeyedDecision[], withdrawn: readonly string[]): KeyedDecision[] {
  const refusal = (problem: string) => new FactoryError("invalid", `${ORCHESTRATION_DONE_TOOL}: ${problem}`);
  requireCompleteDecisions(stated, ORCHESTRATION_DONE_TOOL);
  const statedKeys = stated.map(({ key }) => key);
  const malformed = statedKeys.find((key) => !DECISION_KEY.test(key));
  if (malformed !== undefined) throw refusal(`${JSON.stringify(malformed)} is no decision key (a-z 0-9 -, at most 40 characters)`);
  const namedKeys = [...statedKeys, ...withdrawn];
  const repeated = namedKeys.find((key, index) => namedKeys.indexOf(key) !== index);
  if (repeated !== undefined) throw refusal(`the key ${repeated} is given twice: state or withdraw a decision once`);
  const keysInForce = inForce.map(({ key }) => key);
  const unknown = withdrawn.find((key) => !keysInForce.includes(key));
  if (unknown !== undefined) throw refusal(`withdrawn: no decision in force has the key ${unknown}; the keys in force: ${keysInForce.join(", ") || "(none)"}`);
  const byKey = new Map([...inForce, ...stated].map((entry) => [entry.key, entry]));
  for (const key of withdrawn) byKey.delete(key);
  if (byKey.size === 0) throw refusal("no decision would hold: decisions must list at least one {key, decision, reason}");
  return [...byKey.values()];
}

/** Applies the closing's decisions to the one fact `decisions` of the wave's own contract, which also takes over every further fact of earlier releases. */
async function storeDecisions({ decisions, withdrawn = [] }: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<void> {
  const { tag } = (await findWave(ids.wave)).declaration;
  const name = waveContractName(tag);
  const { facts, decisions: inForce } = await readWaveDecisions(ids.plan, tag);
  const text = decisionsFactText(appliedDecisions(inForce, decisions, withdrawn));
  const [kept, ...leftovers] = facts;
  const target = kept === undefined ? { op: "add", description: "The wave's decisions and their reasons" } : { op: "update", id: kept.id };
  await writeWaveContract(ids.wave, ids.plan, name, { ...target, path: "decisions", text });
  for (const { id } of leftovers) await writeWaveContract(ids.wave, ids.plan, name, { op: "retire", path: "decisions", id });
}

/**
 * `orchestration_done`'s effect: checks the closing and stores its decisions in the wave's own contract; answers
 * the closing. Throws `invalid`, storing nothing, for a blank summary, an entry without a valid audience or decisions
 * that cannot be applied.
 */
export async function recordOrchestration(params: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<OrchestrationClosing> {
  const { summary, plan_complete } = params;
  if (isBlank(summary)) throw new FactoryError("invalid", `${ORCHESTRATION_DONE_TOOL}: summary must not be empty`);
  const closing = closingOf(params);
  await storeDecisions(params, ids);
  return { summary, plan_complete, ...closing };
}
