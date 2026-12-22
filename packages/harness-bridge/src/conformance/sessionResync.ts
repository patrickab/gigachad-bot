// Conformance suite: `resyncNative` appends to an idle session made by `importNative` the exchanges written to its
// original native file since the import, as transcript items after all earlier ones and as context of the next turn;
// it is idempotent, never writes the original, and refuses a running session (`conflict` / `running`), a session
// continued in the engine (`conflict` / `diverged`), a session that is no import or whose original is gone
// (`invalid_input`) and an unknown session (`not_found`), each leaving the session unchanged.
// Runs only when the subject's harness declares `resyncSessions`; native files and appended exchanges come from the
// subject's `nativeSession`, the next turn's context from scenario `revealConversation`. Uses the `Engine` contract
// and the subject only.
import { describe, expect, test } from "bun:test";
import { readFile, rm } from "node:fs/promises";

import { EngineError, type AgentDefinition, type SessionId, type SessionSummary, type TranscriptItem } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TEST_TIMEOUT_MS = 60_000;
const UNKNOWN_SESSION = "unknown-session" as SessionId;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
/** The exchange `nativeSession.write` puts in every file it writes. */
const WRITTEN_CONVERSATION = ["What is in this workspace?", "Nothing yet."];
const APPENDED_EXCHANGE = { user: "What changed outside the engine?", assistant: "One exchange was appended." };

type NativeSession = NonNullable<ConformanceSubject["nativeSession"]>;
type ResyncSubject = {
  nativeSession: NativeSession & Required<Pick<NativeSession, "appendExchange">>;
  revealConversation: () => string;
};

/** An imported session with the paths of its original and of the copy the engine continues it on. */
type ImportedSession = { summary: SessionSummary; originalPath: string; continuedPath: string };

export function registerSessionResyncSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: session resync`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isResyncDeclared = () => harnessCapabilities().has("resyncSessions");

    const importNew = async (): Promise<ImportedSession> => {
      const { nativeSession } = resyncSubjectOf(subject);
      const originalPath = await nativeSession.write(await subject.workspace());
      const summary = await engine().importNative({ harness: subject.harness, path: originalPath });
      return { summary, originalPath, continuedPath: await nativeSession.continuedFile(summary.id) };
    };

    const transcriptOf = async (session: SessionId): Promise<TranscriptItem[]> =>
      (await engine().transcript(session)).items;

    /** Runs one turn with `prompt` and answers its assistant texts. */
    const assistantTextsOfTurn = async (session: SessionId, prompt: string): Promise<string[]> => {
      const turn = await engine().send(session, { message: [{ type: "text", text: prompt }] });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      const items = await transcriptOf(session);
      return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
    };

    /** Expects `operation` to reject with an `EngineError` matching `expected`, leaving transcript and copy unchanged. */
    const expectRefusalLeavingSessionUnchanged = async (
      imported: ImportedSession,
      operation: () => Promise<unknown>,
      expected: Partial<EngineError>,
    ): Promise<void> => {
      const transcriptBefore = await transcriptOf(imported.summary.id);
      const continuedBefore = await readFile(imported.continuedPath);

      const error = await rejectionOf(operation());

      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject(expected);
      expect(await transcriptOf(imported.summary.id)).toEqual(transcriptBefore);
      expect(await readFile(imported.continuedPath)).toEqual(continuedBefore);
    };

    test(
      "a resync appends the exchange written to the original since the import, after all earlier transcript items",
      async () => {
        if (!isResyncDeclared()) return;
        const { nativeSession } = resyncSubjectOf(subject);
        const imported = await importNew();
        const transcriptBefore = await transcriptOf(imported.summary.id);
        await nativeSession.appendExchange(imported.originalPath, APPENDED_EXCHANGE);
        const originalBytes = await readFile(imported.originalPath);

        const result = await engine().resyncNative(imported.summary.id);

        expect(result.appendedEntries).toBeGreaterThan(0);
        const transcriptAfter = await transcriptOf(imported.summary.id);
        expect(transcriptAfter.slice(0, transcriptBefore.length)).toEqual(transcriptBefore);
        expect(transcriptAfter.slice(transcriptBefore.length).map(messageOf)).toEqual([
          { type: "user", text: APPENDED_EXCHANGE.user },
          { type: "assistant", text: APPENDED_EXCHANGE.assistant },
        ]);
        expect(await readFile(imported.originalPath)).toEqual(originalBytes);
        const { id, harness, workspace } = imported.summary;
        expect(await engine().getSession(id)).toMatchObject({ id, harness, workspace, status: "idle" });
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "the next turn's context holds the resynced exchange after the file's earlier messages",
      async () => {
        if (!isResyncDeclared()) return;
        const { nativeSession, revealConversation } = resyncSubjectOf(subject);
        const imported = await importNew();
        await nativeSession.appendExchange(imported.originalPath, APPENDED_EXCHANGE);
        await engine().resyncNative(imported.summary.id);

        const replies = await assistantTextsOfTurn(imported.summary.id, revealConversation());

        expect(replies).toHaveLength(1);
        expect(JSON.parse(replies[0]!)).toEqual([
          ...WRITTEN_CONVERSATION,
          APPENDED_EXCHANGE.user,
          APPENDED_EXCHANGE.assistant,
        ]);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "a second resync with nothing new answers 0 and changes neither transcript nor copy",
      async () => {
        if (!isResyncDeclared()) return;
        const { nativeSession } = resyncSubjectOf(subject);
        const imported = await importNew();
        await nativeSession.appendExchange(imported.originalPath, APPENDED_EXCHANGE);
        await engine().resyncNative(imported.summary.id);
        const transcriptBefore = await transcriptOf(imported.summary.id);
        const continuedBefore = await readFile(imported.continuedPath);

        expect(await engine().resyncNative(imported.summary.id)).toEqual({ appendedEntries: 0 });

        expect(await transcriptOf(imported.summary.id)).toEqual(transcriptBefore);
        expect(await readFile(imported.continuedPath)).toEqual(continuedBefore);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "a resync while a turn runs rejects conflict running and leaves the session unchanged",
      async () => {
        if (!isResyncDeclared()) return;
        const { nativeSession } = resyncSubjectOf(subject);
        const imported = await importNew();
        await nativeSession.appendExchange(imported.originalPath, APPENDED_EXCHANGE);
        const session = imported.summary.id;
        const busyTurn = await engine().send(session, { message: [{ type: "text", text: subject.scenarios.busy() }] });
        try {
          await expectRefusalLeavingSessionUnchanged(imported, () => engine().resyncNative(session), {
            code: "conflict",
            conflict: "running",
          });
        } finally {
          await engine().interrupt(session);
        }
        expect(await engine().awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "a resync of a session continued in the engine rejects conflict diverged and leaves it unchanged",
      async () => {
        if (!isResyncDeclared()) return;
        const { nativeSession } = resyncSubjectOf(subject);
        const imported = await importNew();
        await assistantTextsOfTurn(imported.summary.id, subject.scenarios.reply("continued in the engine"));
        await nativeSession.appendExchange(imported.originalPath, APPENDED_EXCHANGE);

        await expectRefusalLeavingSessionUnchanged(imported, () => engine().resyncNative(imported.summary.id), {
          code: "conflict",
          conflict: "diverged",
        });
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "a resync of a session whose original was removed rejects invalid_input and leaves it unchanged",
      async () => {
        if (!isResyncDeclared()) return;
        const imported = await importNew();
        await rm(imported.originalPath);

        await expectRefusalLeavingSessionUnchanged(imported, () => engine().resyncNative(imported.summary.id), {
          code: "invalid_input",
        });
      },
      TEST_TIMEOUT_MS,
    );

    test("a resync of a session not made by importNative rejects invalid_input", async () => {
      if (!isResyncDeclared()) return;
      const session = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });

      const error = await rejectionOf(engine().resyncNative(session.id));

      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "invalid_input" });
    });

    test("a resync of an unknown session rejects not_found", async () => {
      if (!isResyncDeclared()) return;
      const error = await rejectionOf(engine().resyncNative(UNKNOWN_SESSION));

      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "not_found" });
    });
  });
}

/** The subject's parts a harness that declares `resyncSessions` must provide. */
function resyncSubjectOf(subject: ConformanceSubject): ResyncSubject {
  const { nativeSession, scenarios } = subject;
  const isProvided = nativeSession?.appendExchange !== undefined && scenarios.revealConversation !== undefined;
  if (!isProvided) {
    throw new Error(
      `${subject.name}: the harness declares resyncSessions, so nativeSession with appendExchange and scenario revealConversation are required`,
    );
  }
  return {
    nativeSession: nativeSession as ResyncSubject["nativeSession"],
    revealConversation: () => scenarios.revealConversation!(),
  };
}

/** A user or assistant item's type and text; other items keep only their type. */
function messageOf(item: TranscriptItem): { type: TranscriptItem["type"]; text?: string } {
  if (item.type === "assistant") return { type: item.type, text: item.text };
  if (item.type !== "user") return { type: item.type };
  const text = item.content.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("");
  return { type: item.type, text };
}

/** The rejection of `operation`; fails the test when it resolves. */
async function rejectionOf(operation: Promise<unknown>): Promise<unknown> {
  return operation.then(
    (value) => {
      throw new Error(`Expected a rejection, the operation resolved with ${JSON.stringify(value)}`);
    },
    (rejection: unknown) => rejection,
  );
}
