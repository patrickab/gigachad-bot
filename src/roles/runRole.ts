// `runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract `role-files`).
// - Harness and capabilities are checked through `engine.harnesses()` before `createSession`, so a refused run leaves
//   no session behind
// - The `AgentDefinition` is built from the role alone (prefix stays cacheable); task, briefing and context travel only
//   in the first turn's `send`; its context files are the global ones followed by the run harness's own, and only the
//   run harness's extras reach it (contract `role-files-per-harness`)
// - Tool servers (contract `tool-server`): one grant per server the role's `serverTools` names, issued before
//   `createSession` (its MCP entry joins the definition after the role's own), bound to the session before the first
//   `send`, revoked when `createSession` rejects; a server is used only through its `ToolServer` type
// - `handoff` is marked handled at creation: a rejection the caller awaits late raises no unhandled rejection
// Works with `role.ts` (types, `RoleRunError`) and the engine contract; never validates the output again.
import { resolve } from "node:path";
import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type Engine,
  type Harness,
  type HarnessId,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
  type TurnId,
  type UserContent,
} from "../contract";
import type { ToolGrant, ToolServer } from "../tools/types";
import { RoleRunError, type Role, type RoleRun, type RoleRunInput } from "./role";

export async function runRole<H>(engine: Engine, role: Role<H>, run: RoleRunInput): Promise<RoleRun<H>> {
  const harness = run.harness ?? role.defaults.harness;
  const model = run.model ?? role.defaults.model;
  const thinking = run.thinking ?? role.defaults.thinking;
  const hasContext = (run.context?.length ?? 0) > 0;

  await requireHarness(engine, harness, role.hasHandoff, hasContext);
  const grants = issueGrants(role, run.toolServers ?? []);
  const agent = await buildAgentDefinition(role, harness, run.workspace, grants);
  const session = await createSessionOrRevoke(grants, () =>
    engine.createSession({
      agent,
      harness,
      model,
      workspace: run.workspace,
      ...(thinking === undefined ? {} : { thinking }),
      ...(run.title === undefined ? {} : { title: run.title }),
      ...(run.hooks === undefined ? {} : { hooks: run.hooks }),
    }),
  );
  await Promise.all(grants.map((grant) => grant.bind(session.id)));
  const turn = await engine.send(session.id, {
    message: firstTurnMessage(run),
    ...(run.context === undefined ? {} : { context: run.context }),
    ...(role.handoffSchema === null ? {} : { outputSchema: role.handoffSchema }),
  });

  const handoff = settleHandoff<H>(engine, session.id, turn, role.hasHandoff);
  handoff.catch(() => {});
  return { session, handoff };
}

async function requireHarness(
  engine: Engine,
  harnessId: HarnessId,
  needsStructuredOutput: boolean,
  needsContextInjection: boolean,
): Promise<void> {
  const harnesses = await engine.harnesses();
  const harness = harnesses.find((candidate) => candidate.id === harnessId);
  if (harness === undefined) {
    throw new EngineError("invalid_input", `Unknown harness ${harnessId}`);
  }
  if (needsStructuredOutput) requireCapability(harness, "structuredOutput");
  if (needsContextInjection) requireCapability(harness, "contextInjection");
}

function requireCapability(harness: Harness, capability: Capability): void {
  if (!harness.capabilities.has(capability)) {
    throw new EngineError("unsupported", `Harness ${harness.id} does not support ${capability}`, capability);
  }
}

/** One grant per server of `role.serverTools`, in the order of the file; a server missing from `toolServers` rejects. */
function issueGrants(role: Role<unknown>, toolServers: readonly ToolServer[]): ToolGrant[] {
  const servedTools = Object.entries(role.serverTools).map(([serverName, tools]) => {
    const server = toolServers.find((candidate) => candidate.name === serverName);
    if (server === undefined) {
      throw new EngineError("invalid_input", `Role ${role.name} names tool server ${serverName}, which is not running`);
    }
    return { server, tools };
  });
  return servedTools.map(({ server, tools }) => server.issue({ role: role.name, tools }));
}

/** Revoke every grant when `createSession` rejects, then pass its rejection on unchanged. */
async function createSessionOrRevoke(
  grants: readonly ToolGrant[],
  createSession: () => Promise<SessionSummary>,
): Promise<SessionSummary> {
  try {
    return await createSession();
  } catch (error) {
    await Promise.all(grants.map((grant) => grant.revoke()));
    throw error;
  }
}

async function buildAgentDefinition(
  role: Role<unknown>,
  harness: HarnessId,
  workspace: string,
  grants: readonly ToolGrant[],
): Promise<AgentDefinition> {
  const hasExtras = Object.hasOwn(role.harnessExtras, harness);
  return {
    systemPrompt: role.systemPrompt,
    tools: [...role.tools],
    mcpServers: [...role.mcpServers, ...grants.map((grant) => grant.mcpServer)],
    skills: role.skills.map((skill) => ({ ...skill })),
    contextFiles: await resolveContextFiles(role, harness, workspace),
    ...(hasExtras ? { extras: role.harnessExtras[harness] } : {}),
  };
}

/** The global context files, then the harness's own; a `workspace:` file absent from the run's workspace is left out. */
async function resolveContextFiles(
  role: Role<unknown>,
  harness: HarnessId,
  workspace: string,
): Promise<{ path: string }[]> {
  const harnessContextFiles = role.harnessContextFiles?.[harness] ?? [];
  const contextFiles: { path: string }[] = [];
  for (const contextFile of [...role.contextFiles, ...harnessContextFiles]) {
    if (contextFile.root === "role") {
      contextFiles.push({ path: contextFile.path });
      continue;
    }
    const absolutePath = resolve(workspace, contextFile.path);
    if (await Bun.file(absolutePath).exists()) contextFiles.push({ path: absolutePath });
  }
  return contextFiles;
}

function firstTurnMessage(run: RoleRunInput): UserContent[] {
  const texts = run.briefing === undefined ? [run.task] : [run.briefing, run.task];
  return texts.map((text) => ({ type: "text", text }));
}

async function settleHandoff<H>(engine: Engine, session: SessionId, turn: TurnId, hasHandoff: boolean): Promise<H> {
  const result = await engine.awaitTurn(turn);
  if (result.status === "interrupted") {
    throw new RoleRunError("interrupted", session, `Turn ${turn} was interrupted`);
  }
  if (result.status === "failed") {
    const code = result.reason === "error" ? "failed" : "handoff_invalid";
    throw new RoleRunError(code, session, result.message);
  }
  // The handoff schema types the output as `H`; without a schema `H` is the role's text answer.
  if (hasHandoff) return result.output as H;
  return (await lastAssistantText(engine, session, turn)) as H;
}

async function lastAssistantText(engine: Engine, session: SessionId, turn: TurnId): Promise<string> {
  let lastText = "";
  let page = await engine.transcript(session);
  while (true) {
    for (const item of page.items) {
      if (isAssistantItemOf(item, turn)) lastText = item.text;
    }
    if (page.nextCursor === null) return lastText;
    page = await engine.transcript(session, { cursor: page.nextCursor });
  }
}

function isAssistantItemOf(item: TranscriptItem, turn: TurnId): item is TranscriptItem & { type: "assistant" } {
  return item.type === "assistant" && item.turn === turn;
}
