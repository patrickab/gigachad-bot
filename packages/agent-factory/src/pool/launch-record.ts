/**
 * What one launch of an agent is made of and records.
 * - `recordLaunch`: the run facts (contract run-facts) of one launch, for both launch points (`task/runner.ts`,
 *   `agents/role-child.ts`): its `launch` fact, written before the agent's first turn so the session's later facts find
 *   its wave, its slot_wait and agent spans (a wave's agents only) and the provider events of its event stream. An
 *   event's time `at` counts instead of its arrival
 * - `PiEvent`: one object of an agent's event stream, in Pi's shapes (`agents/thread-transcript.ts`)
 */
import { join } from "node:path";
import type { AgentLaunch, AgentType, ProviderEventKind } from "../answers.ts";
import { recordRunFact, type PromptPartInput, type RuntimeSpan } from "../base/run-facts.ts";

export interface Assignment {
  /** The agent's role (`AgentRole` of `agents/agent-roles.ts`). */
  role: string;
  agent: AgentLaunch;
  systemPrompt: string;
  session: { dir: string; id: string };
  values: Record<string, string>;
  /** The first user message. */
  message: string;
}

export type PiEvent = Record<string, unknown>;

export interface RunEnd {
  kind: "settled" | "failed" | "cancelled" | "lost";
  error: string | null;
}

/** Whom a launch works for, as its run facts name it; `agent` is its `<type>:<id>` handle. */
export interface LaunchSubject {
  agent: string;
  role: AgentType;
  wave: string | null;
  plan: string | null;
}

/** When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role. */
export interface SlotWait {
  askedAt: string;
  gotAt: string;
  folders?: RuntimeSpan["folders"];
}

/** A recorded launch: give it every event of the agent, then its exit. */
export interface LaunchRecord {
  observe(event: PiEvent): void;
  exited(): Promise<void>;
}

/** A model response that takes longer than this, request to its end, is a `slow_response`. */
const SLOW_RESPONSE_LIMIT_MS = 180_000;
export const RATE_LIMIT_PATTERN = /\b429\b|rate[ _-]?limit|too many requests/i;
const OVERLOAD_PATTERN = /\b529\b|\b503\b|overloaded/i;
/** Stop reasons of a response that ended as asked; "aborted" is the factory's own cancel, no provider trouble. */
const NORMAL_STOP_REASONS = new Set(["stop", "toolUse", "aborted"]);

/** The factory code this process runs (a realpath: Bun and Pi resolve the `current` link when they load it). */
const FACTORY_ROOT = join(import.meta.dirname, "..", "..");

/**
 * The commit of the factory code this process runs: its release's folder name, else the checkout's HEAD; null when git
 * cannot tell. A release is a `git archive` tree under `releases/<commit>`, the package at its root or in a folder of it
 * (a monorepo), so git knows no HEAD there.
 */
function factoryRelease(): string | null {
  const release = /\/releases\/([0-9a-f]{40})(?:\/|$)/.exec(FACTORY_ROOT);
  if (release !== null) return release[1];
  const head = Bun.spawnSync(["git", "-C", FACTORY_ROOT, "rev-parse", "HEAD"]).stdout.toString().trim();
  return head === "" ? null : head;
}

type ProviderTrouble = { kind: ProviderEventKind; message: string; latencyMs: number | null };

function errorKind(errorMessage: string): ProviderEventKind {
  if (RATE_LIMIT_PATTERN.test(errorMessage)) return "rate_limit";
  if (OVERLOAD_PATTERN.test(errorMessage)) return "overload";
  return "provider_error";
}

/** The provider trouble one Pi event shows: a retry, or an abnormal stop as `stop_reason` plus, for an error, its kind. */
function providerTrouble(event: PiEvent): ProviderTrouble[] {
  if (event.type === "auto_retry_start") return [{ kind: "retry", message: String(event.errorMessage ?? ""), latencyMs: null }];
  if (event.type !== "message_end") return [];
  const message = event.message as { role?: string; stopReason?: string; errorMessage?: unknown } | undefined;
  const stopReason = message?.role === "assistant" ? message.stopReason : undefined;
  if (stopReason === undefined || NORMAL_STOP_REASONS.has(stopReason)) return [];
  const errorMessage = typeof message?.errorMessage === "string" ? message.errorMessage : "";
  const stop: ProviderTrouble = { kind: "stop_reason", message: errorMessage === "" ? stopReason : `${stopReason}: ${errorMessage}`, latencyMs: null };
  if (stopReason !== "error") return [stop];
  return [stop, { kind: errorKind(errorMessage), message: errorMessage, latencyMs: null }];
}

export const isAssistantEnd = (event: PiEvent): boolean => event.type === "message_end" && (event.message as { role?: string } | undefined)?.role === "assistant";

/**
 * Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;
 * the answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.
 */
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord> {
  const launchedAt = new Date().toISOString();
  const { agent, wave } = subject;
  const fullModel = assignment.agent.model;
  const slash = fullModel.indexOf("/");
  const provider = slash < 0 ? null : fullModel.slice(0, slash);
  const model = fullModel.slice(slash + 1);
  const { tier, thinking } = assignment.agent;
  await recordRunFact({ fact: "launch", at: launchedAt, ...subject, session: assignment.session.id, model, provider, tier, thinking, release: factoryRelease(), parts });
  const writes: Promise<void>[] = [];
  const recordSpan = (kind: "slot_wait" | "agent", startedAt: string, endedAt: string, folders?: RuntimeSpan["folders"]) => {
    if (wave !== null) writes.push(recordRunFact({ fact: "span", wave, kind, agent, startedAt, endedAt, folders }));
  };
  if (slotWait !== null) recordSpan("slot_wait", slotWait.askedAt, slotWait.gotAt, slotWait.folders);
  let requestStartedAt: number | null = null;
  const observe = (event: PiEvent) => {
    // An engine thread's events tell their time `at`: they may arrive later.
    const now = typeof event.at === "number" ? event.at : Date.now();
    if (event.type === "turn_start") requestStartedAt = now;
    // The retry's request starts after its delay.
    if (event.type === "auto_retry_start") requestStartedAt = now + Number(event.delayMs ?? 0);
    const troubles = providerTrouble(event);
    if (isAssistantEnd(event) && requestStartedAt !== null) {
      const latencyMs = now - requestStartedAt;
      requestStartedAt = null;
      if (latencyMs > SLOW_RESPONSE_LIMIT_MS) troubles.push({ kind: "slow_response", message: `a response took ${latencyMs} ms`, latencyMs });
    }
    const at = new Date(now).toISOString();
    for (const trouble of troubles) writes.push(recordRunFact({ fact: "provider_event", at, ...subject, model, provider, ...trouble }));
  };
  const exited = async () => {
    recordSpan("agent", launchedAt, new Date().toISOString());
    await Promise.all(writes);
  };
  return { observe, exited };
}
