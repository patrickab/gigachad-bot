// Conformance suite: replacing a session's agent definition (`setAgent`).
// - A definition set before a session's first turn is the one its harness loads; with the subject's
//   `closeIdleProcess`, so is the one set on a session that already ran, once its idle process ended. Without it that
//   check is skipped: the contract leaves a running (also an idle) process its setup until it ends
// - A definition `createSession` refuses for the harness is refused by `setAgent` with the same code, field, harness
//   and capability, and the session's next start still loads the old one; an unknown session rejects `not_found`
// - With the harness's capability `fork`, a fork made after `setAgent` loads the new definition; with `contextUsage`,
//   `contextBreakdown` names the new context files; with `toolHooks`, a session created with `beforeTool` still has
//   its tool calls decided after `setAgent`
// Reuses the marked definitions and their check of `definitions.ts`. Uses the `Engine` contract only.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Json,
  type RunHooks,
  type SessionId,
  type ToolCallRequest,
} from "harness-bridge";

import {
  BUILTIN_TOOLS,
  EMPTY_AGENT,
  expectLoadedDefinition,
  INVALID_AGENT_DIR_ENTRIES,
  INVALID_AGENT_DIR_FILES_EXTRAS,
  runLoadedDefinitionTurn,
  UNTAKEN_EXTRAS,
  writeMarkedDefinition,
  type MarkedDefinition,
} from "./definitions";
import { useEngine, useHarnessCapabilities, type ConformanceSubject, type LoadedDefinition } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const UNKNOWN_SESSION = "unknown-session" as SessionId;

/** What a rejection says beyond its message: the parts `setAgent` must share with `createSession`'s. */
type Refusal = Pick<EngineError, "code" | "field" | "harness" | "capability">;

/** A definition `createSession` refuses for the harness, with the code the contract names for it. */
type RefusedDefinition = { agent: AgentDefinition; code: EngineError["code"] };

export function registerSetAgentSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: setAgent`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    let definitionFiles: string;

    beforeAll(async () => {
      definitionFiles = await mkdtemp(join(tmpdir(), "harness-bridge-set-agent-"));
    });
    afterAll(async () => {
      if (definitionFiles) await rm(definitionFiles, { recursive: true, force: true });
    });

    const createSession = async (agent: AgentDefinition, opts: { workspace?: string; hooks?: RunHooks } = {}) => {
      const session = await engine().createSession({
        agent,
        harness: subject.harness,
        model: subject.model,
        workspace: opts.workspace ?? (await subject.workspace()),
        hooks: opts.hooks,
      });
      return session.id;
    };
    const markedDefinition = () => writeMarkedDefinition(subject, definitionFiles);
    const loadedDefinitionOf = (session: SessionId) => runLoadedDefinitionTurn(engine(), subject, session);

    /** The definitions `createSession` refuses for the subject's harness. */
    const refusedDefinitions = (): RefusedDefinition[] => {
      const unnamedTools = BUILTIN_TOOLS.filter((tool) => subject.toolNames[tool] === undefined);
      const piExtrasWith = (fields: { [key: string]: Json }) => ({
        ...EMPTY_AGENT,
        extras: { ...(subject.extras as { [key: string]: Json }), ...fields },
      });
      return [
        ...unnamedTools.map((tool) => ({ agent: { ...EMPTY_AGENT, tools: [tool] }, code: "unsupported" as const })),
        ...(subject.extras === undefined
          ? [{ agent: { ...EMPTY_AGENT, extras: UNTAKEN_EXTRAS }, code: "unsupported" as const }]
          : []),
        { agent: { ...EMPTY_AGENT, contextFiles: [{ path: "relative/context.md" }] }, code: "invalid_input" },
        { agent: { ...EMPTY_AGENT, contextFiles: [{ path: join(definitionFiles, "missing.md") }] }, code: "invalid_input" },
        ...(subject.readsPiExtras
          ? [
              ...INVALID_AGENT_DIR_ENTRIES.map((entry) => piExtrasWith({ agentDirEntries: [entry] })),
              ...INVALID_AGENT_DIR_FILES_EXTRAS.map(piExtrasWith),
            ].map((agent) => ({ agent, code: "invalid_input" as const }))
          : []),
      ];
    };

    test("a definition set before a session's first turn is the one its harness loads", async () => {
      const [created, replacement] = [await markedDefinition(), await markedDefinition()];
      const session = await createSession(created.agent);

      await engine().setAgent(session, replacement.agent);

      expectOnlyLoaded(await loadedDefinitionOf(session), replacement, created);
    }, TURN_TIMEOUT_MS);

    test("the next process of a session that ran loads the new definition once its idle process ended", async () => {
      const closeIdleProcess = subject.closeIdleProcess;
      if (closeIdleProcess === undefined) return;
      const [created, replacement] = [await markedDefinition(), await markedDefinition()];
      const session = await createSession(created.agent);
      expectLoadedDefinition(await loadedDefinitionOf(session), created);

      await engine().setAgent(session, replacement.agent);
      await closeIdleProcess(session);

      expectOnlyLoaded(await loadedDefinitionOf(session), replacement, created);
    }, TURN_TIMEOUT_MS);

    test("a definition createSession refuses is refused the same way and the old one stays", async () => {
      const created = await markedDefinition();
      const session = await createSession(created.agent);
      const workspace = await subject.workspace();

      for (const { agent, code } of refusedDefinitions()) {
        const creationRefusal = refusalOf(await rejectionOf(createSession(agent, { workspace })));
        const replacementRefusal = refusalOf(await rejectionOf(engine().setAgent(session, agent)));
        expect(creationRefusal.code).toBe(code);
        expect(replacementRefusal).toEqual(creationRefusal);
      }

      expectLoadedDefinition(await loadedDefinitionOf(session), created);
    }, TURN_TIMEOUT_MS);

    test("an unknown session rejects not_found", async () => {
      const refusal = refusalOf(await rejectionOf(engine().setAgent(UNKNOWN_SESSION, EMPTY_AGENT)));
      expect(refusal.code).toBe("not_found");
    });

    test("a fork made after setAgent loads the new definition", async () => {
      if (!harnessCapabilities().has("fork")) return;
      const [created, replacement] = [await markedDefinition(), await markedDefinition()];
      const source = await createSession(created.agent);
      expectLoadedDefinition(await loadedDefinitionOf(source), created);

      await engine().setAgent(source, replacement.agent);
      const forked = await engine().fork(source);

      expectOnlyLoaded(await loadedDefinitionOf(forked.id), replacement, created);
    }, TURN_TIMEOUT_MS);

    test("contextBreakdown names the new definition's context files", async () => {
      if (!harnessCapabilities().has("contextUsage")) return;
      const [created, replacement] = [await markedDefinition(), await markedDefinition()];
      const session = await createSession(created.agent);

      await engine().setAgent(session, replacement.agent);
      const breakdown = await engine().contextBreakdown(session);

      expect(breakdown.contextFiles.map((file) => file.path)).toEqual(
        replacement.agent.contextFiles.map((file) => file.path),
      );
    });

    test("a session created with beforeTool still has its tool calls decided after setAgent", async () => {
      if (!harnessCapabilities().has("toolHooks")) return;
      const workspace = await subject.workspace();
      const calls: ToolCallRequest[] = [];
      const decide = (call: ToolCallRequest) => {
        calls.push(call);
        return { allow: true as const };
      };
      const session = await createSession(EMPTY_AGENT, { workspace, hooks: { beforeTool: { decide } } });

      await engine().setAgent(session, (await markedDefinition()).agent);
      const message = [{ type: "text" as const, text: subject.scenarios.writeFile("inside.txt", "landed") }];
      const turn = await engine().send(session, { message });

      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      expect(calls).toEqual([expect.objectContaining({ session, turn, writes: [join(workspace, "inside.txt")] })]);
      expect(await readFile(join(workspace, "inside.txt"), "utf8")).toBe("landed");
    }, TURN_TIMEOUT_MS);
  });
}

/** Expects the harness to have loaded `loadedOne` and none of the markers of `replacedOne`. */
function expectOnlyLoaded(loaded: LoadedDefinition, loadedOne: MarkedDefinition, replacedOne: MarkedDefinition): void {
  expectLoadedDefinition(loaded, loadedOne);
  for (const marker of replacedOne.markers) expect(loaded.instructions).not.toContain(marker);
}

async function rejectionOf(operation: Promise<unknown>): Promise<EngineError> {
  const rejection = await operation.then(
    () => undefined,
    (error: unknown) => error,
  );
  expect(rejection).toBeInstanceOf(EngineError);
  return rejection as EngineError;
}

function refusalOf(error: EngineError): Refusal {
  return { code: error.code, field: error.field, harness: error.harness, capability: error.capability };
}
