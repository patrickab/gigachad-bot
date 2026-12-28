/**
 * What `orchestration_done` does: `checkOrchestration` refuses a closing while its agent can still correct it, and
 * `recordOrchestration` stores it, the same one any number of times.
 * - The closing's lists hold every entry's text, its `owner_notes` only the owner's (contract owner-notes)
 * - A closing states only the decisions that changed, by key; it is applied to those the wave's own contract holds
 *   (contract closing-changes), so one it does not mention still holds. Every other field is stated whole
 * - `DECISION` and `decisionEntries` serve the architect's answer too (`plan/architecture-result.ts`)
 */
import { AUDIENCES, ORCHESTRATION_DONE, type OrchestrationDone } from "agent-definitions/contracts";
import { obj, str } from "harness-bridge/schema";
import { checkOf } from "../agents/hand-over.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import { DECISION_KEY, decisionsFactText, readWaveDecisions, waveContractName, writeWaveContract, type KeyedDecision, type WaveDecision } from "./contracts.ts";
import type { OrchestrationClosing } from "./orchestrator.ts";
import type { OwnerNoteSection } from "./wave-record.ts";
import { findWave } from "./wave-store.ts";

export const ORCHESTRATION_DONE_TOOL = ORCHESTRATION_DONE.name;
/** The closing's audience-marked lists, each with its owner-notes section, in the order `owner_notes` lists them. */
const OWNER_NOTE_SECTIONS = { owner_changes: "can_do", deviations: "differs", limits: "limits", follow_ups: "open" } as const satisfies Record<string, OwnerNoteSection>;

export const DECISION = obj({ decision: str(), reason: str() });

const refusal = (problem: string) => new FactoryError("invalid", `${ORCHESTRATION_DONE_TOOL}: ${problem}`);
const isBlank = (value: string) => value.trim() === "";
/** The non-blank strings of an optional list param ([] when absent). */
const stringList = (values: readonly string[] | undefined): string[] => (values ?? []).filter((value) => !isBlank(value));

/** The closing `params` give; throws for a blank summary or naming the first entry without a valid audience. */
function closingOf(params: OrchestrationDone): OrchestrationClosing {
  const { summary, plan_complete } = params;
  if (isBlank(summary)) throw refusal("summary must not be empty");
  const lists = Object.entries(OWNER_NOTE_SECTIONS).map(([name, section]) => {
    const given = params[name as keyof typeof OWNER_NOTE_SECTIONS] ?? [];
    given.forEach(({ audience }, index) => {
      if (AUDIENCES.includes(audience)) return;
      throw refusal(`${name}[${index}].audience must be "owner" or "internal", e.g. {"text": "waves.retry now resumes a blocked wave", "audience": "owner"}`);
    });
    return { name, section, given: given.filter(({ text }) => !isBlank(text)) };
  });
  const texts = Object.fromEntries(lists.map(({ name, given }) => [name, given.map(({ text }) => text)])) as Record<keyof typeof OWNER_NOTE_SECTIONS, string[]>;
  const owner_notes = lists.flatMap(({ section, given }) => given.filter(({ audience }) => audience === "owner").map(({ text }) => ({ section, text })));
  return { summary, plan_complete, ...texts, breaking: stringList(params.breaking), owner_notes };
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
 * new ones come last. A withdrawn key that is not in force is ignored, so applying a closing again changes nothing.
 * Throws `invalid` for what a closing may not state.
 */
function appliedDecisions(inForce: readonly KeyedDecision[], stated: readonly KeyedDecision[], withdrawn: readonly string[]): KeyedDecision[] {
  requireCompleteDecisions(stated, ORCHESTRATION_DONE_TOOL);
  const statedKeys = stated.map(({ key }) => key);
  const malformed = statedKeys.find((key) => !DECISION_KEY.test(key));
  if (malformed !== undefined) throw refusal(`${JSON.stringify(malformed)} is no decision key (a-z 0-9 -, at most 40 characters)`);
  const namedKeys = [...statedKeys, ...withdrawn];
  const repeated = namedKeys.find((key, index) => namedKeys.indexOf(key) !== index);
  if (repeated !== undefined) throw refusal(`the key ${repeated} is given twice: state or withdraw a decision once`);
  const byKey = new Map([...inForce, ...stated].map((entry) => [entry.key, entry]));
  for (const key of withdrawn) byKey.delete(key);
  if (byKey.size === 0) throw refusal("no decision would hold: decisions must list at least one {key, decision, reason}");
  return [...byKey.values()];
}

/** The wave's own contract: its name, its `decisions` facts and the decisions in force. */
async function readOwnContract({ wave, plan }: { wave: string; plan: string }) {
  const { tag } = (await findWave(wave)).declaration;
  return { name: waveContractName(tag), ...(await readWaveDecisions(plan, tag)) };
}

/** Applies the closing's decisions to the one fact `decisions` of the wave's own contract, which also takes over every further fact of earlier releases. */
async function storeDecisions({ decisions, withdrawn = [] }: OrchestrationDone, ids: { wave: string; plan: string }): Promise<void> {
  const { name, facts, decisions: inForce } = await readOwnContract(ids);
  const text = decisionsFactText(appliedDecisions(inForce, decisions, withdrawn));
  const [kept, ...leftovers] = facts;
  const target = kept === undefined ? { op: "add", description: "The wave's decisions and their reasons" } : { op: "update", id: kept.id };
  await writeWaveContract(ids.wave, ids.plan, name, { ...target, path: "decisions", text });
  for (const { id } of leftovers) await writeWaveContract(ids.wave, ids.plan, name, { op: "retire", path: "decisions", id });
}

/**
 * `orchestration_done`'s check: throws `invalid` for a blank summary, an entry without a valid audience or decisions
 * that cannot be applied to those in force, the withdrawal of a key none of them has included. Writes nothing.
 */
export async function checkOrchestration(params: OrchestrationDone, ids: { wave: string; plan: string }): Promise<void> {
  closingOf(params);
  const { decisions, withdrawn = [] } = params;
  const { decisions: inForce } = await readOwnContract(ids);
  appliedDecisions(inForce, decisions, withdrawn);
  const keysInForce = inForce.map(({ key }) => key);
  const unknown = withdrawn.find((key) => !keysInForce.includes(key));
  if (unknown !== undefined) throw refusal(`withdrawn: no decision in force has the key ${unknown}; the keys in force: ${keysInForce.join(", ") || "(none)"}`);
}

/** `checkOrchestration` for a hand-over: the wave and its plan are the thread's values. */
export const checkOrchestrationDone = checkOf(ORCHESTRATION_DONE, (closing, { values }) =>
  checkOrchestration(closing, { wave: values[AGENT_VALUE.orchestratorWave]!, plan: values[AGENT_VALUE.orchestratorPlan]! }),
);

/** `orchestration_done`'s effect: stores the closing's decisions in the wave's own contract and answers the closing. */
export async function recordOrchestration(params: OrchestrationDone, ids: { wave: string; plan: string }): Promise<OrchestrationClosing> {
  const closing = closingOf(params);
  await storeDecisions(params, ids);
  return closing;
}
