// Conformance suite: a harness's own subagent shows in the spawning session as a `subagent` item, in the stored
// transcript and as an item event, and its `session` is readable: `getSession` answers it with the spawning session as
// `parent`, `transcript` holds the subagent's reply. The subagent's session is never listed: `list({ workspace })` and
// `search` hold only the spawning session. Runs only when the subject's harness declares `subagents`; the subagent is
// played by the subject's `spawnSubagent` scenario, whose text holds the reply, so a search for the reply's word
// matches the spawning session's message as well as the subagent's. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, TranscriptItem, TurnId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const SUBAGENT_REPLY = "subagent-reply-marker";

type SubagentItem = Extract<TranscriptItem, { type: "subagent" }>;

export function registerSubagentSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: subagents`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    test("a spawned subagent is a subagent item, stored and live, whose session is the subagent's", async () => {
      if (!harnessCapabilities().has("subagents")) return;
      const spawnText = spawnSubagentScenario(subject)(SUBAGENT_REPLY);
      const created = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      const session = created.id;
      const events = engine().events({ session })[Symbol.asyncIterator]();
      try {
        const turn = await engine().send(session, { message: [{ type: "text", text: spawnText }] });
        const liveSubagentItems = await subagentItemEventsUntilEnded(events, turn);
        expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });

        const { items } = await engine().transcript(session);
        const storedSubagentItems = items.filter(isSubagentItem);
        expect(storedSubagentItems).toHaveLength(1);
        const [stored] = storedSubagentItems as [SubagentItem];
        expect(stored.turn).toBe(turn);
        expect(liveSubagentItems.at(-1)).toEqual(stored);

        const child = await engine().getSession(stored.session);
        expect(child.parent).toBe(session);
        const childItems = (await engine().transcript(stored.session)).items;
        const childAssistantTexts = childItems.flatMap((item) => (item.type === "assistant" ? [item.text] : []));
        expect(childAssistantTexts).toEqual([SUBAGENT_REPLY]);
      } finally {
        await events.return?.();
      }
    }, TURN_TIMEOUT_MS);

    test("a subagent's session is not listed or found, yet stays readable by id", async () => {
      if (!harnessCapabilities().has("subagents")) return;
      const subagentReply = uniqueWord();
      const workspace = await subject.workspace();
      const created = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
      });
      const session = created.id;
      const turn = await engine().send(session, {
        message: [{ type: "text", text: spawnSubagentScenario(subject)(subagentReply) }],
      });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      const [subagentItem] = (await engine().transcript(session)).items.filter(isSubagentItem);
      const subagentSession = subagentItem!.session;

      const listed = await engine().list({ workspace });
      expect(listed.items.map((summary) => summary.id)).toEqual([session]);
      expect(listed.nextCursor).toBeNull();

      if (harnessCapabilities().has("search")) {
        const matchedSessions = (await engine().search(subagentReply, { workspace })).map((match) => match.session);
        expect(matchedSessions).toContain(session);
        expect(matchedSessions).not.toContain(subagentSession);
      }

      expect((await engine().getSession(subagentSession)).parent).toBe(session);
      const subagentItems = (await engine().transcript(subagentSession)).items;
      expect(subagentItems.some((item) => item.type === "assistant" && item.text === subagentReply)).toBe(true);
    }, TURN_TIMEOUT_MS);
  });
}

/** A word no other session holds, so a search for it can only match this test's sessions. */
function uniqueWord(): string {
  const letters = crypto.randomUUID().replace(/[^a-f]/g, "");
  return `wombat${letters}`;
}

function spawnSubagentScenario(subject: ConformanceSubject): (reply: string) => string {
  const build = subject.scenarios.spawnSubagent;
  if (build === undefined) {
    throw new Error(`${subject.name}: the harness declares subagents, so scenarios.spawnSubagent is required`);
  }
  return build;
}

function isSubagentItem(item: TranscriptItem): item is SubagentItem {
  return item.type === "subagent";
}

/** Every `subagent` item an item event of the session carries, up to `turn.ended` of `turn`. */
async function subagentItemEventsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<SubagentItem[]> {
  const subagentItems: SubagentItem[] = [];
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error(`The events ended before turn ${turn} did`);
    const event = step.value;
    if (event.type === "turn.ended" && event.turn === turn) return subagentItems;
    const isItemEvent = event.type === "item.added" || event.type === "item.updated";
    if (isItemEvent && isSubagentItem(event.item)) subagentItems.push(event.item);
  }
}
