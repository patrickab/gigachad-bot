/**
 * The committer child: a read-only agent that writes the conventional commit message of a change no factory coder
 * made (a workspace's landing) from its diff. One fresh session per call (`writeCommitMessage`).
 * - The diff is in its prompt (`reviewPatch`, cut at `PATCH_MAX_CHARS`)
 * - It hands the message over as `commit_message`: one that breaks a rule is refused with the reason and can be
 *   corrected; without an accepted one the caller's fallback title is the message
 * - A used-up rate limit is not waited out (`skipsResetWait`): a landing would stay blocked until the reset
 * - No message for a failed, cancelled, rate-limited or editing run: the caller falls back (`commitMessageFallback`)
 * - It runs as a read-only role child (`agents/role-child.ts`) in the caller's slot, which must be at a detached
 *   checkout of the change; agent record, rate-limit rerun and thread revoke are there
 */
import { COMMIT_MESSAGE } from "agent-definitions/contracts";
import type { TaskDiff } from "../base/git.ts";
import { roleTier } from "../base/settings.ts";
import type { ModelSettings } from "../answers.ts";
import type { AgentCaller } from "../agents/agent-runs.ts";
import { compose } from "../agents/context-launcher.ts";
import { composedPrompt, runRoleChild, type RoleRun } from "../agents/role-child.ts";
import { isAssistantEnd, type PiEvent } from "../base/pi-events.ts";
import type { PiSlot } from "../pool/pi-slots.ts";
import type { AgentLaunch, Usage } from "../answers.ts";
import { addUsage, NO_USAGE, piUsage } from "../base/util.ts";
import { commitMessageFallback, handedOverMessage, type CommitMessage } from "./commitmsg.ts";
import { reviewPatch } from "./reviewer.ts";

const PATCH_MAX_CHARS = 100_000;
const INSTRUCTION = `Hand over the commit message of the change above and its changelog entry with \`${COMMIT_MESSAGE.name}\`.`;

export interface CommitWriterLaunch {
  /** At a detached checkout of the change: the committer may read its files. */
  slot: PiSlot;
  /** The session directory of its run. */
  dir: string;
  /** Who its agent record and cost belong to. */
  caller: AgentCaller;
  diff: Pick<TaskDiff, "paths" | "patch">;
  /** The title of the message when none is handed over. */
  fallbackTitle: string;
  /** The repository's resolved model settings: the committer's model is chosen from them. */
  settings: ModelSettings;
  log: (text: string) => void;
  cancelled: () => boolean;
}

export interface CommitWriterRun {
  /** Null: the run did not end clean, the caller falls back. */
  message: CommitMessage | null;
  agent: AgentLaunch;
  usage: Usage;
}

/** One run of the committer on `input.diff`: its message, the launch it ran with and the usage of its messages. */
export async function writeCommitMessage(input: CommitWriterLaunch): Promise<CommitWriterRun> {
  // DECISION GATE: Committer model: factory, the `scout` role's tier; the committer has no setting of its own
  const tier = roleTier(input.settings, "scout");
  const agent: AgentLaunch = { tier, model: input.settings.models[tier], thinking: null };
  const context = await compose("committer", { root: input.slot.dir, diff: reviewPatch(input.diff, PATCH_MAX_CHARS), instruction: INSTRUCTION });
  const prompt = composedPrompt(context);
  const run = await runRoleChild("committer", {
    slot: input.slot,
    dir: input.dir,
    sessionId: crypto.randomUUID(),
    agentRole: "committer",
    handle: `committer:${input.caller.id ?? input.caller.kind}`,
    caller: input.caller,
    agent,
    rolePrompt: undefined,
    prompt: prompt.text,
    promptParts: prompt.parts,
    handOver: { contract: COMMIT_MESSAGE, expect: "required" },
    log: input.log,
    skipsResetWait: true,
    cancelled: input.cancelled,
  });
  if (run === null) return { message: null, agent, usage: NO_USAGE };
  const isCleanEnd = run.end.kind === "settled" && !input.cancelled() && run.edited.length === 0;
  const message = run.handOver.kind === "accepted" ? handedOverMessage(run.handOver.value as CommitMessage) : commitMessageFallback(input.fallbackTitle);
  return { message: isCleanEnd ? message : null, agent, usage: runUsage(run) };
}

function runUsage(run: RoleRun): Usage {
  return assistantMessages(run.events).reduce<Usage>((sum, message) => addUsage(sum, piUsage(message.usage)), NO_USAGE);
}

function assistantMessages(events: readonly PiEvent[]): { usage?: unknown }[] {
  return events.filter(isAssistantEnd).map((event) => event.message as { usage?: unknown });
}
