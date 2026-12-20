// Conformance suite: `status` items a harness declaring `statusItems` emits, live and in the transcript.
// A key's first line arrives as `item.added`, every later change of it as `item.updated` of the same id (clearing:
// `text: null`); the transcript holds the lines set now, not the cleared ones; a resume from before the changes
// replays the same status events. Runs only when the subject's harness declares `statusItems`; the lines are set by
// the subject's `setStatus` scenario. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, Engine, EngineEvent, SessionId, TranscriptItem } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceScenarios, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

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
        const setStatus = setStatusScenario(subject);
        const created = await engine().createSession({
          agent: EMPTY_AGENT,
          harness: subject.harness,
          model: subject.model,
          workspace: await subject.workspace(),
        });
        const session = created.id;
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

/** The subject's status scenario; a harness that declares `statusItems` must provide it. */
function setStatusScenario(subject: ConformanceSubject): NonNullable<ConformanceScenarios["setStatus"]> {
  if (subject.scenarios.setStatus === undefined) {
    throw new Error(`${subject.name}: the harness declares statusItems, so scenarios.setStatus is required`);
  }
  return subject.scenarios.setStatus;
}

async function transcriptOf(engine: Engine, session: SessionId): Promise<TranscriptItem[]> {
  return (await engine.transcript(session)).items;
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

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
type EventReader = {
  seen: EngineEvent[];
  until(isWanted: (event: EngineEvent) => boolean): Promise<EngineEvent>;
  close(): Promise<void>;
};

function readEvents(stream: AsyncIterable<EngineEvent>): EventReader {
  const iterator = stream[Symbol.asyncIterator]();
  const seen: EngineEvent[] = [];
  return {
    seen,
    async until(isWanted) {
      const earlier = seen.find(isWanted);
      if (earlier !== undefined) return earlier;
      while (true) {
        const step = await iterator.next();
        if (step.done) throw new Error("The session's events ended before the awaited event");
        seen.push(step.value);
        if (isWanted(step.value)) return step.value;
      }
    },
    async close() {
      await iterator.return?.();
    },
  };
}
