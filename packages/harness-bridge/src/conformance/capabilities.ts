// Conformance suite: a capability the subject's harness does not declare (as `harnesses()` lists it) makes every
// operation it gates reject `unsupported` with that capability on a session of that harness.
// The table below names, for each `Capability`, the calls it gates; a declared capability is left to its group's
// suite. The calls run on one session of the subject, created for this suite.
import { beforeAll, describe, expect, test } from "bun:test";
import {
  type AgentDefinition,
  type Capability,
  type CheckpointId,
  type Engine,
  type ImageId,
  type InjectedContext,
  type SessionId,
  type TurnId,
  type UserContent,
} from "harness-bridge";

import { CONNECT_TIMEOUT_MS, rejectionOf, useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TEXT_MESSAGE: UserContent[] = [{ type: "text", text: "Capability check." }];
const IMAGE_MESSAGE: UserContent[] = [{ type: "image", mimeType: "image/png", data: new Uint8Array([0]) }];
const UNKNOWN_CHECKPOINT = "unknown-checkpoint" as CheckpointId;
const UNKNOWN_IMAGE = "unknown-image" as ImageId;
const UNKNOWN_TURN = "unknown-turn" as TurnId;
const UNKNOWN_COMMAND = "unknown-command";
const INJECTED_CONTEXT: InjectedContext = {
  text: "Injected context.",
  summary: "Capability check",
  outcome: "info",
  source: { kind: "consumer", name: "conformance" },
  react: true,
};

/** What a gated call runs on. */
type GatedCallContext = { engine: Engine; session: SessionId; subject: ConformanceSubject; workspace: string };
type GatedCall = (context: GatedCallContext) => Promise<unknown>;

/**
 * Every operation a capability gates; `statusItems`, `contextFold` and `contextPrune` gate transcript item kinds and
 * `liveProgress` event kinds, no operation.
 * `idleContext` gates one case of `injectContext`.
 * `fileRestore` gates the file-restoring case of `rewind` and `removeTurn` (checked by their suites, so the
 * `checkpoints` rewind here restores no files).
 * `pendingMessages` is gated by `steer` and `queue` together, so it is in no list.
 */
const CALLS_GATED_BY: Record<Capability, GatedCall[]> = {
  steer: [({ engine, session }) => engine.send(session, { message: TEXT_MESSAGE, delivery: "steer" })],
  queue: [({ engine, session }) => engine.send(session, { message: TEXT_MESSAGE, delivery: "queue" })],
  search: [({ engine }) => engine.search("capability check")],
  archive: [({ engine, session }) => engine.archive(session, true)],
  pin: [({ engine, session }) => engine.pin(session, true)],
  visibility: [
    ({ engine, session }) => engine.setVisibility(session, "hidden"),
    ({ engine, subject, workspace }) =>
      engine.createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
        visibility: "hidden",
      }),
  ],
  rename: [({ engine, session }) => engine.rename(session, "Capability check")],
  checkpoints: [
    ({ engine, session }) => engine.checkpoints(session),
    ({ engine, session }) => engine.rewind(session, UNKNOWN_CHECKPOINT, { restoreFiles: false }),
    ({ engine, session }) => engine.removeTurn(session, UNKNOWN_TURN, { dryRun: true }),
  ],
  fileRestore: [],
  fork: [({ engine, session }) => engine.fork(session)],
  contextUsage: [
    ({ engine, session }) => engine.contextUsage(session),
    ({ engine, session }) => engine.contextBreakdown(session),
  ],
  images: [
    ({ engine, session }) => engine.send(session, { message: IMAGE_MESSAGE }),
    ({ engine }) => engine.image(UNKNOWN_IMAGE),
  ],
  structuredOutput: [
    ({ engine, session }) =>
      engine.send(session, { message: TEXT_MESSAGE, outputSchema: { type: "object", properties: {} } }),
  ],
  btw: [({ engine, session }) => engine.btw(session, { message: TEXT_MESSAGE })],
  handoff: [({ engine, session }) => engine.handoff(session, { schema: { type: "object", properties: {} } })],
  modelSwitch: [({ engine, session, subject }) => engine.setModel(session, { model: subject.model })],
  commands: [
    ({ engine, session }) => engine.commands(session),
    ({ engine, session }) => engine.runCommand(session, { name: UNKNOWN_COMMAND }),
  ],
  // `answerDialog` names no session, so an unknown request may answer `not_found` instead.
  dialogs: [({ engine, session }) => engine.pendingDialogs(session)],
  delete: [
    ({ engine, session }) => engine.deleteSession(session),
    ({ engine, session }) => engine.requireDeletable(session),
  ],
  statusItems: [],
  contextFold: [],
  contextPrune: [],
  toolHooks: [
    ({ engine, subject, workspace }) =>
      engine.createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
        hooks: { beforeTool: { decide: () => ({ allow: true }) } },
      }),
  ],
  injectContext: [({ engine, session }) => engine.injectContext(session, INJECTED_CONTEXT)],
  idleContext: [],
  liveProgress: [],
  modelRequests: [({ engine, session }) => engine.modelRequests(session)],
  resourceUsage: [({ engine, session }) => engine.resourceUsage(session)],
  stepHooks: [
    ({ engine, subject, workspace }) =>
      engine.createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
        hooks: { afterStep: () => ({ action: "continue" }) },
      }),
  ],
  toolLimit: [
    ({ engine, subject, workspace }) =>
      engine.createSession({
        agent: { ...EMPTY_AGENT, toolLimit: { only: [] } },
        harness: subject.harness,
        model: subject.model,
        workspace,
      }),
    ({ engine, session }) => engine.setAgent(session, { ...EMPTY_AGENT, toolLimit: { only: [] } }),
  ],
};

export function registerCapabilitySuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: capabilities`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    let context: GatedCallContext;

    beforeAll(async () => {
      const workspace = await subject.workspace();
      const session = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
      });
      context = { engine: engine(), session: session.id, subject, workspace };
    }, CONNECT_TIMEOUT_MS);

    for (const [capability, gatedCalls] of Object.entries(CALLS_GATED_BY) as [Capability, GatedCall[]][]) {
      test(`without "${capability}", each operation it gates rejects unsupported`, async () => {
        if (harnessCapabilities().has(capability)) return;
        for (const call of gatedCalls) {
          const error = await rejectionOf(call(context));
          expect(error).toMatchObject({ code: "unsupported", capability });
        }
      });
    }
  });
}
