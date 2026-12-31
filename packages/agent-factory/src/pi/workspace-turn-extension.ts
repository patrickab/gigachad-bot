/**
 * Pi extension of a session that works in a workspace without the rest of the factory (genai-host's subagents,
 * `roles/subagent.role.md`): it holds the workspace's turn lock while it runs, so that nothing syncs, lands or releases
 * the worktree under it. It registers no tool and never syncs at a step: that is left to the session that started it.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { createWorkspaceSession } from "./workspace-session.ts";

export default function workspaceTurnExtension(pi: ExtensionAPI): void {
  const workspace = createWorkspaceSession();
  pi.on("session_start", (_event, ctx) => workspace.sessionStart(ctx));
  pi.on("agent_start", (_event, ctx) => workspace.agentStart(ctx));
  pi.on("agent_settled", () => workspace.rest());
  pi.on("session_shutdown", () => workspace.rest());
}
