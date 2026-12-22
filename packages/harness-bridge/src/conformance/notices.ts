// Conformance suite: a notice a harness raises in a turn is a `notice` item, live and in the transcript, never a
// `native` item. Runs only for a subject with the `notify` scenario. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, TranscriptItem, TurnId } from "harness-bridge";

import { useEngine, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

type NoticeItem = Extract<TranscriptItem, { type: "notice" }>;
type NoticeLevel = NoticeItem["level"];

export function registerNoticeSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: notices`, () => {
    const engine = useEngine(subject);
    const notify = subject.scenarios.notify;

    async function raiseNotice(level: NoticeLevel, text: string) {
      const session = (
        await engine().createSession({
          agent: EMPTY_AGENT,
          harness: subject.harness,
          model: subject.model,
          workspace: await subject.workspace(),
        })
      ).id;
      const events = engine().events({ session })[Symbol.asyncIterator]();
      try {
        const turn = await engine().send(session, { message: [{ type: "text", text: notify!({ level, text }) }] });
        const liveItems = await itemEventsUntilEnded(events, turn);
        expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
        const stored = (await engine().transcript(session)).items;
        return { turn, liveItems, stored };
      } finally {
        await events.return?.();
      }
    }

    test.each(["warning", "error", "info"] as const)(
      "a %s notice is a notice item, live and stored with the same id, and no native item",
      async (level) => {
        if (!notify) return;
        const text = `notice-${level}-marker`;
        const { liveItems, stored } = await raiseNotice(level, text);

        const liveNotices = liveItems.filter(isNoticeItem);
        const storedNotices = stored.filter(isNoticeItem);
        expect(storedNotices).toHaveLength(1);
        expect(storedNotices[0]).toMatchObject({ origin: { kind: "harness" }, level, text });
        expect(storedNotices[0]!.action).toBeUndefined();
        expect(liveNotices.at(-1)).toEqual(storedNotices[0]);

        const nativeNotices = [...liveItems, ...stored].filter(
          (item) => item.type === "native" && JSON.stringify(item.data).includes(text),
        );
        expect(nativeNotices).toEqual([]);
      },
      TURN_TIMEOUT_MS,
    );
  });
}

function isNoticeItem(item: TranscriptItem): item is NoticeItem {
  return item.type === "notice";
}

/** Items of `item.added` / `item.updated` events up to the end of `turn`. */
async function itemEventsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TranscriptItem[]> {
  const items: TranscriptItem[] = [];
  for (;;) {
    const { value: event, done } = await events.next();
    if (done) throw new Error("event stream ended before the turn ended");
    if (event.type === "item.added" || event.type === "item.updated") items.push(event.item);
    if (event.type === "turn.ended" && event.turn === turn) return items;
  }
}
