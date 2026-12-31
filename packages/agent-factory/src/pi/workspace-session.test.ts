/**
 * The hooks of a session in a workspace, called in Pi's order against a throwaway repo: the turn lock, how it and a
 * landing or release keep each other out, and what the end of a step hands the agent. The detached runners do their work
 * in this process (`runner-test-kit.ts`); the catch-up of an aborted turn keeps the real one.
 */
import { expect, mock, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { ExtensionAPI, ExtensionContext, TurnEndEvent } from "@earendil-works/pi-coding-agent";
import { callAction } from "../actions/namespaces.ts";
import { registerRepo } from "../base/home.ts";
import { git, until } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { syncMovedTarget } from "../workspace/target-moved-runner.ts";
import { landWorkspace } from "../workspace/workspace-land.ts";
import { findWorkspace, isTurnRunning, updateWorkspace } from "../workspace/workspaces.ts";
import { commit } from "../wave/wave-test-kit.ts";
import { createWorkspaceSession } from "./workspace-session.ts";
import workspaceTurnExtension from "./workspace-turn-extension.ts";

const runners = useInProcessRunners();
useCoreFixture();

const contextIn = (cwd: string) => ({ cwd, sessionManager: { getSessionId: () => "session" } }) as unknown as ExtensionContext;
const stepEnd = { type: "turn_end", outcome: "completed", entries: [], toolResults: [] } as unknown as TurnEndEvent;

async function openWorkspace(): Promise<{ repo: string; id: string; path: string }> {
  const repo = makeRepo();
  await registerRepo(repo);
  const { id, path } = await callAction("workspaces.open", { repo, title: "work" });
  return { repo, id, path: path! };
}

test("a running turn keeps outside syncs away, syncs at its step, and lets them in again once it rests", async () => {
  const { repo, path } = await openWorkspace();
  const ctx = contextIn(path);
  const session = createWorkspaceSession();
  await session.sessionStart(ctx);
  await session.agentStart(ctx);

  commit(repo, "b.txt", "b\n", "edit b");
  await syncMovedTarget(repo, "main");
  expect(existsSync(join(path, "b.txt"))).toBe(false);
  expect(await session.turnEnd(stepEnd, ctx)).toBeUndefined();
  expect(existsSync(join(path, "b.txt"))).toBe(true);

  await session.rest();
  commit(repo, "c.txt", "c\n", "edit c");
  await syncMovedTarget(repo, "main");
  expect(existsSync(join(path, "c.txt"))).toBe(true);
});

test("a subagent's turn keeps the target's syncs and its parent's step from changing the worktree", async () => {
  const { repo, path } = await openWorkspace();
  const hooks = new Map<string, (event: unknown, ctx: ExtensionContext) => Promise<void>>();
  workspaceTurnExtension({ on: (event: string, hook: never) => void hooks.set(event, hook) } as unknown as ExtensionAPI);
  const subagentContext = { cwd: path, sessionManager: { getSessionId: () => "subagent" } } as unknown as ExtensionContext;
  const parent = createWorkspaceSession();
  await parent.agentStart(contextIn(path));
  await hooks.get("agent_start")!({}, subagentContext);
  commit(repo, "b.txt", "b\n", "edit b");

  await parent.turnEnd(stepEnd, contextIn(path));
  await parent.rest();
  await syncMovedTarget(repo, "main");
  expect(existsSync(join(path, "b.txt"))).toBe(false);

  await hooks.get("agent_settled")!({}, subagentContext);
  // The catch-up is a runner of its own: a sync beside it would return at once while it still waits.
  await runners.ended();
  expect(existsSync(join(path, "b.txt"))).toBe(true);
});

test("a conflict at the last step carries the run on", async () => {
  const { repo, path } = await openWorkspace();
  const ctx = contextIn(path);
  const session = createWorkspaceSession();
  await session.agentStart(ctx);
  writeFileSync(join(path, "a.txt"), "workspace a\n");
  commit(repo, "a.txt", "target a\n", "edit a");

  const result = await session.turnEnd(stepEnd, ctx);
  await session.rest();

  expect(result).toMatchObject({ continue: true, entries: [{ type: "custom_message", display: true }] });
});

test.each(["workspaces.land", "workspaces.release"] as const)("%s is busy and changes nothing while a turn runs, and works once it rests", async (action) => {
  const { id, path } = await openWorkspace();
  await callAction("workspaces.commitMessage", { id, message: "edit a" });
  const session = createWorkspaceSession();
  await session.agentStart(contextIn(path));
  writeFileSync(join(path, "a.txt"), "uncommitted\n");
  const tip = git(path, "rev-parse", "HEAD");

  await expect(callAction(action, { id })).rejects.toMatchObject({ code: "busy" });

  expect(await findWorkspace(id)).toMatchObject({ state: "open", path });
  expect(readFileSync(join(path, "a.txt"), "utf8")).toBe("uncommitted\n");
  expect(git(path, "rev-parse", "HEAD")).toBe(tip);

  await session.rest();
  await callAction(action, { id });
  await until(async () => (await findWorkspace(id)).path === null, 60_000);
  expect((await findWorkspace(id)).state).toBe(action === "workspaces.land" ? "landed" : "released");
}, 90_000);

test.each(["landing", "landed"] as const)("a run that starts in a %s workspace whose folder is not freed is ended and holds no turn lock", async (state) => {
  const { id, path } = await openWorkspace();
  await updateWorkspace(id, (record) => ({ ...record, state }));
  const abort = mock();

  await createWorkspaceSession().agentStart({ ...contextIn(path), abort });

  expect(abort).toHaveBeenCalledTimes(1);
  expect(await isTurnRunning(id, null)).toBe(false);
});

test("after a landing that failed a run starts normally", async () => {
  const { id, path } = await openWorkspace();
  const abort = mock();
  const ctx = { ...contextIn(path), abort };
  const session = createWorkspaceSession();
  await updateWorkspace(id, (record) => ({ ...record, state: "landing" }));
  await session.agentStart(ctx);
  await landWorkspace(id, process.env);
  expect((await findWorkspace(id)).lastLand).toMatchObject({ ok: false, reason: "empty" });
  abort.mockClear();

  await session.agentStart(ctx);

  expect(abort).not.toHaveBeenCalled();
  expect(await isTurnRunning(id, null)).toBe(true);
  await session.rest();
});

test("a session outside every workspace has no turn to hold", async () => {
  const ctx = contextIn(makeRepo());
  const session = createWorkspaceSession();
  await session.sessionStart(ctx);
  await session.agentStart(ctx);
  expect(await session.turnEnd(stepEnd, ctx)).toBeUndefined();
  await session.rest();
});

test("the last of two sessions to rest catches up with a move both turns kept away", async () => {
  const { repo, path } = await openWorkspace();
  const contextOf = (id: string) => ({ cwd: path, sessionManager: { getSessionId: () => id } }) as unknown as ExtensionContext;
  const [origin, fork] = [createWorkspaceSession(), createWorkspaceSession()];
  await origin.agentStart(contextOf("origin"));
  await fork.agentStart(contextOf("fork"));
  commit(repo, "b.txt", "b\n", "edit b");
  await origin.turnEnd(stepEnd, contextOf("origin"));
  await fork.turnEnd(stepEnd, contextOf("fork"));
  expect(existsSync(join(path, "b.txt"))).toBe(false);

  await origin.rest();
  await fork.rest();

  await until(() => existsSync(join(path, "b.txt")));
}, 30_000);

test("a turn that ended aborted catches up once it rests", async () => {
  runners.isolated();
  const { repo, path } = await openWorkspace();
  const ctx = contextIn(path);
  const session = createWorkspaceSession();
  await session.agentStart(ctx);
  commit(repo, "b.txt", "b\n", "edit b");
  await session.turnEnd({ ...stepEnd, outcome: "aborted" } as unknown as TurnEndEvent, ctx);

  await session.rest();

  await until(() => existsSync(join(path, "b.txt")));
}, 30_000);
