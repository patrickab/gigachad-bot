// Conformance suite: a notice the harness raises in a turn is a `notice` item, never a `native` one.
import { describe, expect, test } from "bun:test";
import type { SessionId, TranscriptItem } from "harness-bridge";

import { createSubjectSession, itemEventsUntilEnded, transcriptOf, useEngine, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;

type NoticeItem = Extract<TranscriptItem, { type: "notice" }>;
type NoticeLevel = NoticeItem["level"];

export function registerNoticeSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: notices`, () => {
    const engine = useEngine(subject);
    const notify = subject.scenarios.notify;

    async function newSession(): Promise<SessionId> {
      return (await createSubjectSession(engine(), subject)).id;
    }

    async function raiseNotice(session: SessionId, level: NoticeLevel, text: string) {
      const events = engine().events({ session })[Symbol.asyncIterator]();
      try {
        const turn = await engine().send(session, { message: [{ type: "text", text: notify!({ level, text }) }] });
        const liveItems = await itemEventsUntilEnded(events, turn);
        expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
        const stored = (await transcriptOf(engine(), session)).filter((item) => item.turn === turn);
        return { liveItems, stored };
      } finally {
        await events.return?.();
      }
    }

    test(
      "a warning, error and info notice is each a notice item, live and stored with the same id, and no native item",
      async () => {
        if (!notify) return;
        const session = await newSession();
        for (const level of ["warning", "error", "info"] as const) {
          const text = `notice-${level}-marker`;
          const { liveItems, stored } = await raiseNotice(session, level, text);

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
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

function isNoticeItem(item: TranscriptItem): item is NoticeItem {
  return item.type === "notice";
}
