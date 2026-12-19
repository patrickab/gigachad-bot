// Conformance suite: `importNative` turns a native session file of the subject's harness into an idle session that
// continues the file's conversation on a file of the engine's own, while the given file never changes. Importing
// one file again (also over another connection, by a non-normalised path) answers the same session; an `agent`
// given with the import is what the harness starts with, checked as the definitions suite checks a created session.
// Runs only when the subject's harness declares `importSessions`; native files come from the subject's
// `nativeSession`. Uses the `Engine` contract and the subject only.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";

import { EngineError, type AgentDefinition, type SessionId, type SessionSummary } from "harness-bridge";

import { expectLoadedDefinition, writeMarkedDefinition } from "./definitions";
import { useEngine, useHarnessCapabilities, type ConformanceSubject, type LoadedDefinition } from "./subject";

const TEST_TIMEOUT_MS = 60_000;
const CONTINUED_REPLY = "continued after the import";

export function registerSessionImportSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: session import`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isImportDeclared = () => harnessCapabilities().has("importSessions");
    let definitionFiles: string;

    beforeAll(async () => {
      definitionFiles = await mkdtemp(join(tmpdir(), "harness-bridge-import-definitions-"));
    });
    afterAll(async () => {
      if (definitionFiles) await rm(definitionFiles, { recursive: true, force: true });
    });

    const importFile = (path: string, agent?: AgentDefinition): Promise<SessionSummary> =>
      engine().importNative({ harness: subject.harness, path, ...(agent === undefined ? {} : { agent }) });

    /** Runs the subject's `loadedDefinition()` turn and parses its one assistant message. */
    const loadedDefinitionOf = async (session: SessionId): Promise<LoadedDefinition> => {
      const message = [{ type: "text" as const, text: subject.scenarios.loadedDefinition() }];
      const turn = await engine().send(session, { message });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      const { items } = await engine().transcript(session);
      const replies = items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
      expect(replies).toHaveLength(1);
      return JSON.parse(replies[0]!) as LoadedDefinition;
    };

    test(
      "an imported file answers an idle session in the file's workspace, held by getSession and list",
      async () => {
        if (!isImportDeclared()) return;
        const workspace = await subject.workspace();
        const session = await importFile(await nativeSessionOf(subject).write(workspace));

        expect(session).toMatchObject({ harness: subject.harness, workspace, status: "idle" });
        expect(await engine().getSession(session.id)).toEqual(session);
        const listed = await engine().list({ workspace });
        expect(listed.items.map((item) => item.id)).toContain(session.id);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "a turn continues on the engine's own file, and the given file keeps its bytes",
      async () => {
        if (!isImportDeclared()) return;
        const nativeSession = nativeSessionOf(subject);
        const givenPath = await nativeSession.write(await subject.workspace());
        const givenBytes = await readFile(givenPath);
        const session = await importFile(givenPath);
        const continuedPath = await nativeSession.continuedFile(session.id);
        const continuedBeforeTurn = await readFile(continuedPath, "utf8");

        const message = [{ type: "text" as const, text: subject.scenarios.reply(CONTINUED_REPLY) }];
        const turn = await engine().send(session.id, { message });
        expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });

        const { items } = await engine().transcript(session.id);
        const assistantTexts = items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
        expect(assistantTexts).toEqual([CONTINUED_REPLY]);
        expect(continuedPath).not.toBe(givenPath);
        const continuedAfterTurn = await readFile(continuedPath, "utf8");
        expect(continuedAfterTurn.startsWith(continuedBeforeTurn)).toBe(true);
        expect(continuedAfterTurn.length).toBeGreaterThan(continuedBeforeTurn.length);
        expect(await readFile(givenPath)).toEqual(givenBytes);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "the same file imported again answers the same session, also over another connection by another path form",
      async () => {
        if (!isImportDeclared()) return;
        const workspace = await subject.workspace();
        const givenPath = await nativeSessionOf(subject).write(workspace);
        const nonNormalisedPath = `${dirname(givenPath)}/./${basename(givenPath)}`;

        const first = await importFile(givenPath);
        const again = await importFile(givenPath);
        const otherEngine = await subject.connect();
        const overOtherConnection = await otherEngine
          .importNative({ harness: subject.harness, path: nonNormalisedPath })
          .finally(() => otherEngine.close());

        expect(again.id).toBe(first.id);
        expect(overOtherConnection.id).toBe(first.id);
        const listed = await engine().list({ workspace });
        expect(listed.items.map((item) => item.id)).toEqual([first.id]);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "two different files give two sessions on two files",
      async () => {
        if (!isImportDeclared()) return;
        const nativeSession = nativeSessionOf(subject);
        const workspace = await subject.workspace();

        const first = await importFile(await nativeSession.write(workspace));
        const second = await importFile(await nativeSession.write(workspace));
        expect(second.id).not.toBe(first.id);
        const firstFile = await nativeSession.continuedFile(first.id);
        const secondFile = await nativeSession.continuedFile(second.id);
        expect(secondFile).not.toBe(firstFile);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "a file imported with an agent starts the harness with that definition",
      async () => {
        if (!isImportDeclared()) return;
        const definition = await writeMarkedDefinition(subject, definitionFiles);
        const session = await importFile(await nativeSessionOf(subject).write(await subject.workspace()), definition.agent);

        expectLoadedDefinition(await loadedDefinitionOf(session.id), definition);
      },
      TEST_TIMEOUT_MS,
    );

    test("a file that is no native session rejects invalid_input", async () => {
      if (!isImportDeclared()) return;
      const path = join(await subject.workspace(), "not-a-session.txt");
      await writeFile(path, "no native session\n");

      const error = await rejectionOf(importFile(path));
      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "invalid_input" });
    });

    test(
      "a file whose workspace was removed imports, or rejects invalid_input naming the workspace",
      async () => {
        if (!isImportDeclared()) return;
        const workspace = await subject.workspace();
        const path = await nativeSessionOf(subject).write(workspace);
        await rm(workspace, { recursive: true, force: true });

        const outcome = await importFile(path).then(
          (session) => ({ session }),
          (rejection: unknown) => ({ rejection }),
        );
        if ("session" in outcome) {
          expect(outcome.session.workspace).toBe(workspace);
          return;
        }
        expect(outcome.rejection).toBeInstanceOf(EngineError);
        expect(outcome.rejection).toMatchObject({ code: "invalid_input" });
        expect((outcome.rejection as EngineError).message).toContain(workspace);
      },
      TEST_TIMEOUT_MS,
    );
  });
}

/** The subject's native session files; a harness that declares `importSessions` must provide them. */
function nativeSessionOf(subject: ConformanceSubject): NonNullable<ConformanceSubject["nativeSession"]> {
  if (subject.nativeSession === undefined) {
    throw new Error(`${subject.name}: the harness declares importSessions, so nativeSession is required`);
  }
  return subject.nativeSession;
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
