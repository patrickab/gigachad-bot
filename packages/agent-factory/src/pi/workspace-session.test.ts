/**
 * The hooks of a session in a workspace, called in Pi's order against a throwaway repo: the turn lock and what the
 * end of a step hands the agent.
 */
import { expect, test } from "bun:test";
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionContext, TurnEndEvent } from "@earendil-works/pi-coding-agent";
import { callAction } from "../actions/namespaces.ts";
import { registerRepo } from "../base/settings.ts";
import { git, makeRepo, until, useCoreFixture } from "../task/core-test-kit.ts";
import { syncDependents } from "../workspace/sync-dependents.ts";
import { createWorkspaceSession } from "./workspace-session.ts";

useCoreFixture();

const contextIn = (cwd: string) => ({ cwd, sessionManager: { getSessionId: () => "session" } }) as unknown as ExtensionContext;
const stepEnd = { type: "turn_end", outcome: "completed", entries: [], toolResults: [] } as unknown as TurnEndEvent;

async function openWorkspace(): Promise<{ repo: string; path: string }> {
  const repo = makeRepo();
  await registerRepo(repo);
  return { repo, path: (await callAction("workspaces.open", { repo, title: "work" })).path! };
}

function commitTo(repo: string, file: string, text: string): void {
  writeFileSync(join(repo, file), text);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", `edit ${file}`);
}

test("a running turn keeps outside syncs away, syncs at its step, and lets them in again once it rests", async () => {
  const { repo, path } = await openWorkspace();
  const ctx = contextIn(path);
  const session = createWorkspaceSession();
  await session.sessionStart(ctx);
  await session.agentStart(ctx);

  commitTo(repo, "b.txt", "b\n");
  await syncDependents(repo, "main", process.env);
  expect(existsSync(join(path, "b.txt"))).toBe(false);
  expect(await session.turnEnd(stepEnd, ctx)).toBeUndefined();
  expect(existsSync(join(path, "b.txt"))).toBe(true);

  await session.rest();
  commitTo(repo, "c.txt", "c\n");
  await syncDependents(repo, "main", process.env);
  expect(existsSync(join(path, "c.txt"))).toBe(true);
});

test("a conflict at the last step carries the run on", async () => {
  const { repo, path } = await openWorkspace();
  const ctx = contextIn(path);
  const session = createWorkspaceSession();
  await session.agentStart(ctx);
  writeFileSync(join(path, "a.txt"), "workspace a\n");
  commitTo(repo, "a.txt", "target a\n");

  const result = await session.turnEnd(stepEnd, ctx);
  await session.rest();

  expect(result).toMatchObject({ continue: true, entries: [{ type: "custom_message", display: true }] });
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
  commitTo(repo, "b.txt", "b\n");
  await origin.turnEnd(stepEnd, contextOf("origin"));
  await fork.turnEnd(stepEnd, contextOf("fork"));
  expect(existsSync(join(path, "b.txt"))).toBe(false);

  await origin.rest();
  await fork.rest();

  await until(() => existsSync(join(path, "b.txt")));
}, 30_000);

test("a turn that ended aborted catches up once it rests", async () => {
  const { repo, path } = await openWorkspace();
  const ctx = contextIn(path);
  const session = createWorkspaceSession();
  await session.agentStart(ctx);
  commitTo(repo, "b.txt", "b\n");
  await session.turnEnd({ ...stepEnd, outcome: "aborted" } as unknown as TurnEndEvent, ctx);

  await session.rest();

  await until(() => existsSync(join(path, "b.txt")));
}, 30_000);
