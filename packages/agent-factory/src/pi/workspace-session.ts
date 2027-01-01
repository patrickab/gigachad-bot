/**
 * A session working in a workspace (`pi/index.ts` runs its hooks beside the supervisor's): its worktree follows the
 * branch it lands on while a turn runs, and the factory may sync it while none does (contract target-sync).
 * - Its turn lock is held from a run's start until Pi settled: no sync from outside changes files under its tools
 * - At the end of a step, when no tool runs, it syncs itself (`syncAtStep`). A conflict carries the run on, so the agent
 *   resolves it; changed files its work touches are told with the next step
 * - Once it rests it catches up on what the turn missed (`catchUp`): an aborted step syncs nothing, nor does one beside
 *   another session's turn. The sync is a detached runner's, so settling does not wait for it
 * - A run that starts while the workspace lands, or before the landed folder is freed, is ended before its first model
 *   request: its files would be merged and deleted under it
 * - Whose turn it is (`workspace-turns.ts`) is imported only for a session at the root of a linked worktree, which every
 *   workspace's folder is; the sync brings most of the factory with it and is imported at the end of a turn's first step
 * - Any other failure is logged and leaves the turn as it is
 */
import { realpathSync, statSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionContext, TurnEndEvent, TurnEndEventResult } from "@earendil-works/pi-coding-agent";
import { errorText, FactoryError } from "../base/util.ts";
import { tellUser } from "./session-messages.ts";

export interface WorkspaceSession {
  sessionStart(ctx: ExtensionContext): Promise<void>;
  agentStart(ctx: ExtensionContext): Promise<void>;
  turnEnd(event: TurnEndEvent, ctx: ExtensionContext): Promise<TurnEndEventResult | undefined>;
  /** The run settled or the session goes. */
  rest(): Promise<void>;
}

const importTurns = () => import("../workspace/workspace-turns.ts");
const importSync = () => import("../workspace/workspace-sync.ts");

/** The workspace whose worktree is `cwd`, undefined when it is none. */
async function workspaceAt(cwd: string) {
  // A linked worktree has a `.git` file, a primary checkout a folder.
  const isLinkedWorktree = statSync(join(cwd, ".git"), { throwIfNoEntry: false })?.isFile() === true;
  if (!isLinkedWorktree) return undefined;
  const { workspaceOfRoot } = await importTurns();
  return workspaceOfRoot(realpathSync(cwd));
}

/** Pi awaits `agent_start` before the first request, so the abort comes before any tool call. */
function endRefusedRun(ctx: ExtensionContext, refusal: FactoryError): void {
  ctx.abort();
  tellUser(ctx, `factory: this run was ended: ${refusal.message}`, "warning");
}

export function createWorkspaceSession(): WorkspaceSession {
  /** The turn whose lock this session holds. */
  let turn: { workspace: string; session: string } | undefined;

  const quietly = async <T>(act: () => Promise<T>): Promise<T | undefined> => {
    try {
      return await act();
    } catch (error) {
      console.error(`factory: keeping the workspace up to its target failed: ${errorText(error)}`);
    }
  };

  return {
    async sessionStart(ctx) {
      await quietly(async () => {
        const workspace = await workspaceAt(ctx.cwd);
        if (workspace !== undefined) await (await importTurns()).announceSession(workspace);
      });
    },

    async agentStart(ctx) {
      if (turn !== undefined) return;
      await quietly(async () => {
        const workspace = await workspaceAt(ctx.cwd);
        if (workspace === undefined) return;
        const { announceSession, beginTurn } = await importTurns();
        const session = ctx.sessionManager.getSessionId();
        try {
          await beginTurn(workspace.id, session);
        } catch (error) {
          if (!(error instanceof FactoryError && error.code === "refused")) throw error;
          return endRefusedRun(ctx, error);
        }
        turn = { workspace: workspace.id, session };
        await announceSession(workspace);
      });
    },

    async turnEnd(event, _ctx) {
      const current = turn;
      if (current === undefined || event.outcome !== "completed") return;
      const sync = await quietly(async () => (await importSync()).syncAtStep(current.workspace, current.session, process.env));
      if (sync === undefined || sync === null) return;
      const { syncDraft } = await import("../task/worktree-sync.ts");
      const entry = syncDraft(sync.text);
      const goesOn = sync.isConflict || event.toolResults.length > 0;
      return { entries: [...event.entries, entry], ...(goesOn ? { continue: true } : {}) };
    },

    async rest() {
      const ended = turn;
      turn = undefined;
      if (ended === undefined) return;
      await quietly(async () => {
        await (await importTurns()).endTurn(ended.workspace, ended.session);
        await (await importSync()).catchUp(ended.workspace, process.env);
      });
    },
  };
}
