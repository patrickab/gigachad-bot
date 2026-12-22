// Conformance suite: a turn's context blocks reach the harness's prompt, at a turn's start and with a steer into a
// running turn, while the `user` transcript item (stored and live) shows only the text that was sent. Runs only when
// the subject's harness declares `contextInjection`; the received prompt is seen through the subject's
// `revealPrompt` and `revealSteer` scenarios. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type {
  AgentDefinition,
  ContextBlock,
  EngineEvent,
  SessionId,
  TranscriptItem,
  TurnId,
  UserContent,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceScenarios, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const START_CONTEXT: ContextBlock = { label: "start-label-marker", text: "start-context-marker" };
const STEER_CONTEXT: ContextBlock = { label: "steer-label-marker", text: "steer-context-marker" };
const STEER_TEXT = "steer-text-marker";

type UserItem = Extract<TranscriptItem, { type: "user" }>;

export function registerContextInjectionSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: context injection`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isContextInjectionDeclared = () => harnessCapabilities().has("contextInjection");

    const createSession = async (): Promise<SessionId> => {
      const session = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      return session.id;
    };

    /** The assistant texts of `turn` once it completed, from the stored transcript. */
    const assistantTextsOf = async (session: SessionId, turn: TurnId): Promise<string[]> => {
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      const { items } = await engine().transcript(session);
      return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
    };

    const storedUserTextsOf = async (session: SessionId): Promise<string[]> => {
      const { items } = await engine().transcript(session);
      return items.filter((item): item is UserItem => item.type === "user").map(textOf);
    };

    test("a context block reaches the prompt at the start of a turn; the user item shows only the sent text", async () => {
      if (!isContextInjectionDeclared()) return;
      const sentText = scenario(subject, "revealPrompt")();
      const session = await createSession();
      const events = engine().events({ session })[Symbol.asyncIterator]();
      try {
        const turn = await engine().send(session, { message: textMessage(sentText), context: [START_CONTEXT] });
        const liveUserTexts = await liveUserTextsUntilEnded(events, turn);

        const [prompt] = await assistantTextsOf(session, turn);
        expect(prompt).toContain(START_CONTEXT.label);
        expect(prompt).toContain(START_CONTEXT.text);
        expect(await storedUserTextsOf(session)).toEqual([sentText]);
        expect(liveUserTexts.length).toBeGreaterThan(0);
        expect(new Set(liveUserTexts)).toEqual(new Set([sentText]));
      } finally {
        await events.return?.();
      }
    }, TURN_TIMEOUT_MS);

    test("a context block reaches the prompt with a steer into a running turn", async () => {
      if (!isContextInjectionDeclared()) return;
      const startText = scenario(subject, "revealSteer")();
      const session = await createSession();
      const turn = await engine().send(session, { message: textMessage(startText) });
      await engine().send(session, { message: textMessage(STEER_TEXT), delivery: "steer", context: [STEER_CONTEXT] });

      const [steer] = await assistantTextsOf(session, turn);
      expect(steer).toContain(STEER_TEXT);
      expect(steer).toContain(STEER_CONTEXT.label);
      expect(steer).toContain(STEER_CONTEXT.text);
      expect(await storedUserTextsOf(session)).toEqual([startText, STEER_TEXT]);
    }, TURN_TIMEOUT_MS);
  });
}

/** The subject's scenario `name`; a harness that declares `contextInjection` must provide it. */
function scenario(subject: ConformanceSubject, name: "revealPrompt" | "revealSteer"): () => string {
  const build: ConformanceScenarios[typeof name] = subject.scenarios[name];
  if (build === undefined) {
    throw new Error(`${subject.name}: the harness declares contextInjection, so scenarios.${name} is required`);
  }
  return build;
}

function textMessage(text: string): UserContent[] {
  return [{ type: "text", text }];
}

function textOf(item: UserItem): string {
  return item.content.map((part) => (part.type === "text" ? part.text : "")).join("");
}

/** The text of every `user` item event of the session up to `turn.ended` of `turn`. */
async function liveUserTextsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<string[]> {
  const userTexts: string[] = [];
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error(`The events ended before turn ${turn} did`);
    const event = step.value;
    if (event.type === "turn.ended" && event.turn === turn) return userTexts;
    const isUserItemEvent = (event.type === "item.added" || event.type === "item.updated") && event.item.type === "user";
    if (isUserItemEvent) userTexts.push(textOf(event.item as UserItem));
  }
}
