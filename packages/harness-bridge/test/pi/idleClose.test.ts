// What closes or keeps a session's idle Pi process: a changed setup from `setAgent` and a move to another workspace,
// on the fake Pi. A running turn keeps its process.
import { expect, test } from "bun:test";
import { mkdir, readFile, readlink, realpath, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { AgentDefinition, EngineEvent, SessionId } from "harness-bridge";

import { assistantTextsOf, completeTurn, EMPTY_AGENT, textMessage } from "../../src/conformance/subject";
import { sessionLaunchPaths } from "../../src/pi/launch";
import { fakePiPrompt, loadedDefinition, streamedText } from "../support/fakePi";
import { commandLineOf, createFakeSession, pidsMatching } from "../support/piSessions";
import { usePi } from "../support/quietService";

const TURN_TIMEOUT_MS = 30_000;

const home = usePi();

function markedDefinition(): AgentDefinition {
  return { ...EMPTY_AGENT, systemPrompt: `marker-${crypto.randomUUID().slice(0, 8)}` };
}

async function newSession(agent = markedDefinition()): Promise<SessionId> {
  return createFakeSession(home.engine, { agent, workspace: home.workspace });
}

async function loadedInstructionsOf(session: SessionId): Promise<string> {
  const turn = await completeTurn(home.engine, session, loadedDefinition());
  const [reply] = await assistantTextsOf(home.engine, session, turn);
  return (JSON.parse(reply!) as { instructions: string }).instructions;
}

async function isAlive(pid: number): Promise<boolean> {
  return (await commandLineOf(pid)) !== "";
}

async function turnStarted(session: SessionId): Promise<void> {
  const isTurnStarted = (event: EngineEvent) => event.type === "turn.started";
  for await (const event of home.engine.events({ session })) if (isTurnStarted(event)) return;
}

test(
  "setAgent closes an idle session's Pi process, and the next turn runs on a process of the new setup",
  async () => {
    const session = await newSession();
    await loadedInstructionsOf(session);
    const [idlePid] = await pidsMatching(session);
    expect(idlePid).toBeDefined();

    const agent = markedDefinition();
    await home.engine.setAgent(session, agent);
    expect(await isAlive(idlePid!)).toBe(false);

    expect(await loadedInstructionsOf(session)).toContain(agent.systemPrompt);
    const [nextPid] = await pidsMatching(session);
    expect(nextPid).not.toBe(idlePid!);
  },
  TURN_TIMEOUT_MS,
);

test(
  "setAgent keeps the idle process when only copied files changed, which the next process start loads",
  async () => {
    const agent = markedDefinition();
    const withCopy = (content: string, isCodemodeEnabled = false) => {
      const extras = { extensions: [], agentDirFiles: { "copied.json": content }, codemode: isCodemodeEnabled };
      return { ...agent, extras };
    };
    const session = await newSession(withCopy("old"));
    const copiedFile = join(sessionLaunchPaths(home.stateDir, session).agentDir, "copied.json");
    await loadedInstructionsOf(session);
    const [idlePid] = await pidsMatching(session);

    await home.engine.setAgent(session, withCopy("new"));
    expect(await isAlive(idlePid!)).toBe(true);
    expect(await readFile(copiedFile, "utf8")).toBe("old");

    // Ends the idle process without a new setup
    await home.engine.moveSession(session, home.root);
    await loadedInstructionsOf(session);
    expect(await readFile(copiedFile, "utf8")).toBe("new");

    const [nextPid] = await pidsMatching(session);
    await home.engine.setAgent(session, withCopy("newer", true));
    expect(await isAlive(nextPid!)).toBe(false);
  },
  TURN_TIMEOUT_MS,
);

test(
  "setAgent with an equal definition closes the idle process only when a context file's text changed",
  async () => {
    const contextFile = join(home.root, "context.md");
    await writeFile(contextFile, "context-v1");
    const agent = { ...markedDefinition(), contextFiles: [{ path: contextFile }] };
    const session = await newSession(agent);
    await loadedInstructionsOf(session);
    const [idlePid] = await pidsMatching(session);

    await home.engine.setAgent(session, agent);
    expect(await isAlive(idlePid!)).toBe(true);

    await writeFile(contextFile, "context-v2");
    await home.engine.setAgent(session, agent);
    expect(await loadedInstructionsOf(session)).toContain("context-v2");
  },
  TURN_TIMEOUT_MS,
);

test(
  "setAgent during a running turn leaves that turn's Pi process alive",
  async () => {
    const session = await newSession();
    const started = turnStarted(session);
    const slowReply = fakePiPrompt(streamedText(["a slow", " reply"], { pauseMs: 300 }));
    const turn = await home.engine.send(session, { message: textMessage(slowReply) });
    await started;
    const [runningPid] = await pidsMatching(session);
    expect(runningPid).toBeDefined();

    await home.engine.setAgent(session, markedDefinition());
    expect(await isAlive(runningPid!)).toBe(true);
    expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    expect(await pidsMatching(session)).toEqual([runningPid!]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "moveSession continues the conversation in the new workspace, also once the old one is gone",
  async () => {
    const oldWorkspace = join(home.root, "landed");
    const newWorkspace = join(home.root, "fresh");
    await Promise.all([mkdir(oldWorkspace), mkdir(newWorkspace)]);
    const agent = markedDefinition();
    const id = await createFakeSession(home.engine, { agent, workspace: oldWorkspace });
    await loadedInstructionsOf(id);
    const { items: itemsBefore } = await home.engine.transcript(id);
    await rm(oldWorkspace, { recursive: true });

    expect(await home.engine.moveSession(id, newWorkspace)).toMatchObject({ id, workspace: newWorkspace });

    expect((await home.engine.transcript(id)).items).toEqual(itemsBefore);
    expect(await loadedInstructionsOf(id)).toContain(agent.systemPrompt);
    const [pid] = await pidsMatching(id);
    expect(await readlink(`/proc/${pid}/cwd`)).toBe(await realpath(newWorkspace));
    const { items: itemsAfter } = await home.engine.transcript(id);
    expect(itemsAfter.slice(0, itemsBefore.length)).toEqual(itemsBefore);
    expect(itemsAfter).toHaveLength(2 * itemsBefore.length);
  },
  TURN_TIMEOUT_MS,
);

test(
  "moveSession is refused during a running turn and for a folder that does not exist",
  async () => {
    const session = await newSession();
    await expect(home.engine.moveSession(session, join(home.root, "absent"))).rejects.toMatchObject({ code: "invalid_input" });

    const started = turnStarted(session);
    const slowReply = fakePiPrompt(streamedText(["a slow", " reply"], { pauseMs: 300 }));
    const turn = await home.engine.send(session, { message: textMessage(slowReply) });
    await started;
    await expect(home.engine.moveSession(session, home.root)).rejects.toMatchObject({ code: "conflict" });
    expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    expect(await home.engine.getSession(session)).toMatchObject({ workspace: home.workspace });
  },
  TURN_TIMEOUT_MS,
);
