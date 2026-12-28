/**
 * What the factory says in the user's Pi session: a word to the user (`tellUser`), a notice to user and model
 * (`addNotice`), and pool messages, telling when each one is safe there: once the stored session holds it.
 * - A message for a running agent waits in Pi's memory until its next step. The user's interrupt clears that queue and a
 *   dying Pi loses it, and Pi reports neither: the entries are looked at every `STORED_CHECK_INTERVAL_MS`, and what a
 *   settled run did not take is given again, after an interrupt without starting a turn
 * - `/compact` interrupts a run without clearing the queue: the copy left there becomes a short note (`withoutRepeat`)
 * - The notice key in the entry's details tells a message again, also in a resumed session
 * Consumes Pi's session entries. Provides `supervisor-session.ts` the notifier's `send`, and the parts of the extension `tellUser`.
 */
import { existsSync } from "node:fs";
import type { AgentSettledEvent, ExtensionAPI, ExtensionContext, MessageEndEvent } from "@earendil-works/pi-coding-agent";
import type { ClaimedNotice } from "../notify/notice-look.ts";
import { NOTICE_TYPE } from "./cards-tui.ts";

const STORED_CHECK_INTERVAL_MS = 1_000;

/** The entry of a context the engine injected; must equal `INJECTED_CONTEXT_TYPE` of harness-bridge's `src/pi/piExtension.ts`. */
const INJECTED_CONTEXT_TYPE = "harness-bridge.injected-context";
/** The entries whose details hold a message's key as `key`. */
const MESSAGE_ENTRY_TYPES: readonly string[] = [NOTICE_TYPE, INJECTED_CONTEXT_TYPE];

type SessionManager = ExtensionContext["sessionManager"];

/** Shows `text` to the user, on stderr in a session without a UI. */
export function tellUser({ hasUI, ui }: Pick<ExtensionContext, "hasUI" | "ui">, text: string, level: "warning" | "error"): void {
  if (hasUI) ui.notify(text, level);
  else console.error(text);
}

/** Hands the model the notice's brief as a hidden message. */
function giveBrief(pi: ExtensionAPI, brief: string, notice: ClaimedNotice, triggerTurn: boolean): void {
  pi.sendMessage({ customType: NOTICE_TYPE, content: brief, display: false, details: { key: notice.key, card: notice.card } }, { triggerTurn });
}

/** Adds the whole notice as a transcript entry, which Pi never sends to the model, and hands the model its `brief`. */
export function addNotice(pi: ExtensionAPI, brief: string, notice: ClaimedNotice, triggerTurn: boolean): void {
  pi.appendEntry(NOTICE_TYPE, { key: notice.key, card: notice.card, text: notice.text, brief });
  giveBrief(pi, brief, notice, triggerTurn);
}

export interface SessionMessages {
  /** Resolves once the stored session holds the message; rejects when the session ends before. */
  add(text: string, notice: ClaimedNotice, startsTurn: boolean): Promise<void>;
  /** To be called when a run settled: gives again what it did not take. */
  settled(event: Pick<AgentSettledEvent, "aborted">): void;
  /** The session ends: what it does not hold is not delivered. */
  end(): void;
}

type WaitingMessage = { give(startsTurn: boolean): void; stored: PromiseWithResolvers<void> };

export function createSessionMessages(pi: ExtensionAPI, ctx: ExtensionContext): SessionMessages {
  // Read now: Pi's context throws on access once the session is replaced.
  const { sessionManager } = ctx;
  const waiting = new Map<string, WaitingMessage>();
  let checks: ReturnType<typeof setInterval> | undefined;

  const stopChecksWhenIdle = () => {
    if (waiting.size > 0) return;
    clearInterval(checks);
    checks = undefined;
  };
  const checkStored = () => {
    for (const [key, { stored }] of waiting) {
      if (!isMessageStored(sessionManager, key)) continue;
      waiting.delete(key);
      stored.resolve();
    }
    stopChecksWhenIdle();
  };

  return {
    add(text, notice, startsTurn) {
      const give = (triggerTurn: boolean) => giveBrief(pi, text, notice, triggerTurn);
      const stored = Promise.withResolvers<void>();
      if (!holdsMessage(sessionManager, notice.key)) {
        // To a running agent only a message that asks for a turn comes at its next step, not at its turn's end.
        addNotice(pi, text, notice, startsTurn || !ctx.isIdle());
      }
      waiting.set(notice.key, { give, stored });
      checks ??= setInterval(checkStored, STORED_CHECK_INTERVAL_MS);
      checkStored();
      return stored.promise;
    },

    settled({ aborted }) {
      checkStored();
      const dropped = [...waiting].filter(([key]) => !holdsMessage(sessionManager, key));
      // One turn for all of them: the last one starts it.
      dropped.forEach(([, { give }], index) => give(!aborted && index === dropped.length - 1));
      checkStored();
    },

    end() {
      checkStored();
      for (const { stored } of waiting.values()) stored.reject(new Error("the session ended before its agent took the message"));
      waiting.clear();
      stopChecksWhenIdle();
    },
  };
}

/** A short note in place of a message the session holds already; undefined for any other message. */
export function withoutRepeat({ message }: MessageEndEvent, { sessionManager }: ExtensionContext) {
  if (message.role !== "custom" || message.customType !== NOTICE_TYPE) return undefined;
  const { key } = message.details as { key: string };
  const isPoolMessage = key.startsWith("message:");
  if (!isPoolMessage || !holdsMessage(sessionManager, key)) return undefined;
  return { message: { ...message, content: "This message is already in the conversation." } };
}

/** Whether the session holds the message, added here or by the tool server through the engine. */
function holdsMessage(sessionManager: SessionManager, key: string): boolean {
  return sessionManager
    .getEntries()
    .some((entry) => entry.type === "custom_message" && MESSAGE_ENTRY_TYPES.includes(entry.customType) && (entry.details as { key?: string } | undefined)?.key === key);
}

/** Whether the message survives a crash: Pi writes a new session's file only with its first user or assistant message. */
function isMessageStored(sessionManager: SessionManager, key: string): boolean {
  const file = sessionManager.getSessionFile();
  const isSessionWritten = file === undefined || existsSync(file);
  return isSessionWritten && holdsMessage(sessionManager, key);
}
