// Conformance suite: each status line of the harness is one `status` item per key, updated live; the transcript holds
// only the lines still set.
import { describe, expect, test } from "bun:test";
import type { EngineEvent, TranscriptItem } from "harness-bridge";

import {
  createSubjectSession,
  readEvents,
  requiredScenario,
  transcriptOf,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;

type StatusItem = Extract<TranscriptItem, { type: "status" }>;
type StatusEvent = Extract<EngineEvent, { type: "item.added" | "item.updated" }> & { item: StatusItem };

export function registerStatusItemSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: status items`, () => {
    const engine = useEngine(subject);
    const resumingEngine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    test(
      "status lines arrive added, updated and cleared, the transcript holds the set ones and a resume replays them",
      async () => {
        if (!harnessCapabilities().has("statusItems")) return;
        const setStatus = requiredScenario(subject, "setStatus");
        const session = (await createSubjectSession(engine(), subject)).id;
        const events = readEvents(engine().events({ session }));
        try {
          const playStatusTurn = async (key: string, text: string | null): Promise<StatusEvent> => {
            const turn = await engine().send(session, { message: [{ type: "text", text: setStatus(key, text) }] });
            const statusEvent = await events.until((event) => isStatusEvent(event) && isLine(event.item, key, text));
            expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
            return statusEvent as StatusEvent;
          };

          const buildSet = await playStatusTurn("build", "1 running");
          expect(buildSet.type).toBe("item.added");
          expect(buildSet.item).toMatchObject({ type: "status", key: "build", text: "1 running", origin: { kind: "harness" } });

          const buildChanged = await playStatusTurn("build", "2 running");
          expect(buildChanged).toMatchObject({ type: "item.updated", item: { id: buildSet.item.id, text: "2 running" } });

          const lintSet = await playStatusTurn("lint", "checking");
          expect(lintSet.type).toBe("item.added");
          const lintCleared = await playStatusTurn("lint", null);
          expect(lintCleared).toMatchObject({ type: "item.updated", item: { id: lintSet.item.id, key: "lint", text: null } });

          const statusItems = (await transcriptOf(engine(), session)).filter(isStatusItem);
          expect(statusItems).toEqual([expect.objectContaining({ id: buildSet.item.id, text: "2 running" })]);

          const original = events.seen.filter(isStatusEvent);
          const before = events.seen[events.seen.indexOf(buildSet) - 1];
          if (before === undefined) throw new Error("No event came before the first status item to resume from");
          const resumed = readEvents(resumingEngine().events({ session }, before.cursor));
          try {
            await resumed.until((event) => event.cursor === lintCleared.cursor);
            expect(resumed.seen.filter(isStatusEvent)).toEqual(original);
          } finally {
            await resumed.close();
          }
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

function isStatusItem(item: TranscriptItem): item is StatusItem {
  return item.type === "status";
}

function isStatusEvent(event: EngineEvent): event is StatusEvent {
  const isItemEvent = event.type === "item.added" || event.type === "item.updated";
  return isItemEvent && isStatusItem(event.item);
}

function isLine(item: StatusItem, key: string, text: string | null): boolean {
  return item.key === key && item.text === text;
}
