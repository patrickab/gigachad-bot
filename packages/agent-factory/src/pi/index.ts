/**
 * Agent factory's Pi extension: chooses the session's kind and runs the hooks of that kind only.
 * - Task (`task-session.ts`): a session whose branch holds a task, or one `/factory start` gave a task
 * - Supervisor (`supervisor-session.ts`): every other session; it ends for good once `/factory start` gives it a task
 * - Workspace (`workspace-session.ts`): beside the supervisor, while the session works in a workspace's central worktree; it
 *   ends a run that starts while that workspace lands
 * - Each Pi event is registered once here and runs the current kind's handler; `/factory` goes by its verb
 * - What serves both kinds stays here: the card renderers and the `factory` tool with the scout tracker
 * - A supervisor session hides the `factory` tool, `factory_message` and its own `map_read` until the user asks for the factory with
 *   `/skill:factory` (or `/skill:brainstorm`, whose approved plans land in the factory); from then on they stay.
 *   gigachad sends such a call already expanded, as a text opening with `<skill name="factory" ...>`: it counts too
 * - Every session of the user pays for what this module imports: the task session and the supervisor's `map_read` bring most
 *   of the factory with them and are imported when first needed. Pi resolves the extension's path when it loads it, so a
 *   late import comes from the release the session started with, also after a promotion
 * - Loading it marks the release it was loaded from as used by this process (`base/release-users.ts`), so no promotion
 *   deletes it; a mark that cannot be written is shown at the session's start and stops nothing
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { markReleaseUse } from "../base/release-users.ts";
import { errorText } from "../base/util.ts";
import { registerCardRenderers } from "./cards-tui.ts";
import { registerPoolTool } from "./pool-tool.ts";
import { registerFactoryTool } from "./register-factory-tool.ts";
import { withoutRepeat } from "./session-messages.ts";
import { createSupervisorSession, SUPERVISOR_VERBS } from "./supervisor-session.ts";
import type { TaskSession } from "./task-session.ts";
import { isTaskSession } from "../actions/factory-call.ts";
import type { ScoutTracker } from "../actions/spawn-subagent-tool.ts";
import { createWorkspaceSession } from "./workspace-session.ts";

/** A message calling a skill that needs the factory: as typed, or expanded to the skill's block by the sender. */
const FACTORY_SKILL_CALL = /^(?:\/skill:(?:factory|brainstorm)(?=\s|$)|<skill name="(?:factory|brainstorm)")/;

/** Shows a problem to the user, on stderr in a session without a UI. */
function warn(ctx: ExtensionContext, text: string): void {
  if (ctx.hasUI) ctx.ui.notify(text, "warning");
  else console.error(text);
}

export default function (pi: ExtensionAPI) {
  const releaseMarkError: Promise<string | null> = markReleaseUse(import.meta.dirname).then(() => null, errorText);
  /** The task part of the extension, once something needed it; also a supervisor session may have it. */
  let loadedTask: Promise<TaskSession> | undefined;
  /** The task part while the session holds a task, else undefined: a supervisor session. */
  let task: TaskSession | undefined;
  /** The tools a supervisor session hides, on their way to the model's set or there. */
  let offeredTools: Promise<void> | undefined;

  const importTask = async (): Promise<TaskSession> => {
    const { createTaskSession } = await import("./task-session.ts");
    const taskPart = createTaskSession(pi, () => {
      if (task !== undefined) return;
      task = taskPart;
      supervisor.end();
      // The session now works its task: the factory tool joins the model's set.
      registerFactoryTool(pi, scouts, cards);
    });
    scouts.waiting = taskPart.scouts.waiting;
    return taskPart;
  };
  const loadTask = () => (loadedTask ??= importTask());
  /** The scout tracker, which is the task part's: a scout belongs to the coder once the session holds a task. */
  const scouts: Pick<ScoutTracker, "call" | "waiting"> = {
    waiting: new Set(),
    call: async (...call) => (await loadTask()).scouts.call(...call),
  };
  const offerHiddenTools = async (): Promise<void> => {
    const { registerSupervisorMapRead } = await import("./map-tools.ts");
    registerFactoryTool(pi, scouts, cards);
    registerSupervisorMapRead(pi);
    registerPoolTool(pi);
  };

  const cards = registerCardRenderers(pi);
  // Hidden until the user asks for the factory or the session holds a task.
  registerFactoryTool(pi, scouts, cards, "hidden");
  const supervisor = createSupervisorSession(pi, scouts);
  const workspace = createWorkspaceSession();

  pi.registerCommand("factory", {
    description: "Agent factory: init (draft factory.yaml) | models [add|remove|set ...] | waves (open all rows of the waves widget, close all, back to the default) | show <task id> (its brief, final message and messages) | show orchestrator [wave id] (what it wrote and answered) | show reviewer <wave id> (its reviews and findings) | show architect <plan store> (its turns, decisions and contracts per wave) | task: start <json> | retry | cancel",
    handler: async (args, ctx) => {
      const [verb = ""] = args.trim().split(/\s+/, 1);
      if (SUPERVISOR_VERBS.includes(verb)) return supervisor.command(verb, args.trim().slice(verb.length).trim(), ctx);
      await (await loadTask()).command(args, ctx);
    },
  });

  pi.on("session_start", async (_event, ctx) => {
    const markError = await releaseMarkError;
    if (markError !== null) warn(ctx, `factory: a promotion may delete the release this session runs, marking it failed: ${markError}`);
    task = isTaskSession(ctx.sessionManager.getBranch()) ? await loadTask() : undefined;
    // Pi may switch sessions in process: the other kind's notifier and widget go, the task follows the new branch.
    if (task !== undefined) {
      // A session holding a task works it through the tool, so a hidden registration turns visible.
      registerFactoryTool(pi, scouts, cards);
      supervisor.end();
    } else {
      await supervisor.sessionStart(ctx);
      await workspace.sessionStart(ctx);
    }
    await (await loadedTask)?.sessionStart(ctx);
  });
  pi.on("session_shutdown", async () => {
    await workspace.rest();
    if (task !== undefined) await task.shutdown();
    else await supervisor.shutdown();
  });
  pi.on("turn_end", async (event, ctx) => {
    if (task !== undefined) return task.turnEnd(event, ctx);
    await supervisor.turnEnd(ctx);
    return workspace.turnEnd(event, ctx);
  });
  pi.on("tool_call", async (event, ctx) => (task !== undefined ? ((await task.refuseBeforePause()) ?? task.toolCall(event, ctx)) : undefined));
  pi.on("before_agent_start", (event, ctx) => (task !== undefined ? task.beforeAgentStart(event, ctx) : supervisor.beforeAgentStart(event, ctx)));
  pi.on("session_tree", (_event, ctx) => task?.sessionTree(ctx));
  pi.on("input", async (event, ctx) => {
    if (task !== undefined) return task.input(event, ctx);
    // `/skill:factory` (or `/skill:brainstorm`, whose approved plans land in the factory) is the user asking for
    // the factory: the tool, `factory_message` and the supervisor's `map_read` join the model's set for the rest of the session.
    if (FACTORY_SKILL_CALL.test(String(event.text ?? "").trim())) {
      offeredTools ??= offerHiddenTools().catch((error) => {
        offeredTools = undefined; // the next skill call tries again
        throw error;
      });
    }
    // Pi starts the turn once this resolves, so its first request has them.
    await offeredTools;
  });
  pi.on("agent_start", (_event, ctx) => (task !== undefined ? task.agentStart(ctx) : workspace.agentStart(ctx)));
  pi.on("agent_before_settle", (event, ctx) => task?.beforeSettle(event, ctx));
  pi.on("agent_settled", (event, ctx) => {
    if (task !== undefined) return task.settled(event, ctx);
    supervisor.settled(event);
    return workspace.rest();
  });
  pi.on("message_end", withoutRepeat);
}
