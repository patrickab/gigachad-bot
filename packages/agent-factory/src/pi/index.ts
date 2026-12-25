/**
 * Agent factory's Pi extension: chooses the session's kind and runs the hooks of that kind only.
 * - Task (`task-session.ts`): a factory pi, a session whose branch holds a task, or one `/factory start` gave a task
 * - Supervisor (`supervisor-session.ts`): every other session; it ends for good once `/factory start` gives it a task
 * - Workspace (`workspace-session.ts`): beside the supervisor, while the session works in a workspace's central worktree; it
 *   ends a run that starts while that workspace lands
 * - Each Pi event is registered once here and runs the current kind's handler; `/factory` goes by its verb
 * - What serves both kinds stays here: the card renderers and the `factory` tool with the scout tracker
 * - A supervisor session hides the `factory` tool and its own `map_read` until the user asks for the factory with
 *   `/skill:factory` (or `/skill:brainstorm`, whose approved plans land in the factory); from then on they stay.
 *   gigachad sends such a call already expanded, as a text opening with `<skill name="factory" ...>`: it counts too
 * - Loading it marks the release it was loaded from as used by this process (`base/release-users.ts`), so no promotion
 *   deletes it; a mark that cannot be written is shown at the session's start and stops nothing
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { markReleaseUse } from "../base/release-users.ts";
import { errorText } from "../base/util.ts";
import { registerCardRenderers } from "./cards-tui.ts";
import { registerAgentTools } from "./agent-tools.ts";
import { isFactoryPi } from "./agent-values.ts";
import { registerSupervisorMapRead } from "./map-tools.ts";
import { registerFactoryTool } from "./register-factory-tool.ts";
import { createSupervisorSession, SUPERVISOR_VERBS } from "./supervisor-session.ts";
import { createTaskSession } from "./task-session.ts";
import { isTaskSession } from "./tool.ts";
import { createWorkspaceSession } from "./workspace-session.ts";

type SessionKind = "task" | "supervisor";

/** A message calling a skill that needs the factory: as typed, or expanded to the skill's block by the sender. */
const FACTORY_SKILL_CALL = /^(?:\/skill:(?:factory|brainstorm)(?=\s|$)|<skill name="(?:factory|brainstorm)")/;

/** Shows a problem to the user, on stderr in a session without a UI. */
function warn(ctx: ExtensionContext, text: string): void {
  if (ctx.hasUI) ctx.ui.notify(text, "warning");
  else console.error(text);
}

export default function (pi: ExtensionAPI) {
  const releaseMarkError: Promise<string | null> = markReleaseUse(import.meta.dirname).then(() => null, errorText);
  let kind: SessionKind = isFactoryPi() ? "task" : "supervisor";
  let factorySkillSeen = false;
  const task = createTaskSession(pi, () => {
    if (kind === "task") return;
    kind = "task";
    supervisor.end();
    // The session now works its task: the factory tool joins the model's set.
    registerFactoryTool(pi, task.scouts, cards);
  });
  const cards = registerCardRenderers(pi);
  // A factory pi or a runner's Pi serves a task from the start; every other session hides the tool until asked.
  registerFactoryTool(pi, task.scouts, cards, isFactoryPi() || isTaskSession([]) ? "direct" : "hidden");
  const supervisor = createSupervisorSession(pi, task.scouts);
  const workspace = createWorkspaceSession();
  task.registerTools();
  // The holder of an app is its agent's pi-slot or reading folder, which only a factory pi has.
  if (isFactoryPi()) registerAgentTools(pi, ["app", "browser"]);

  pi.registerCommand("factory", {
    description: "Agent factory: init (draft factory.yaml) | models [add|remove|set ...] | waves (open all rows of the waves widget, close all, back to the default) | show <task id> (its brief, final message and messages) | show orchestrator [wave id] (what it wrote and answered) | show reviewer <wave id> (its reviews and findings) | show architect <plan store> (its turns, decisions and contracts per wave) | task: start <json> | retry | cancel",
    handler: async (args, ctx) => {
      const [verb = ""] = args.trim().split(/\s+/, 1);
      if (SUPERVISOR_VERBS.includes(verb)) return supervisor.command(verb, args.trim().slice(verb.length).trim(), ctx);
      await task.command(args, ctx);
    },
  });

  pi.on("session_start", async (_event, ctx) => {
    const markError = await releaseMarkError;
    if (markError !== null) warn(ctx, `factory: a promotion may delete the release this session runs, marking it failed: ${markError}`);
    // A runner's Pi is a task's own session from the start.
    kind = isFactoryPi() || isTaskSession(ctx.sessionManager.getBranch()) ? "task" : "supervisor";
    // A factory pi serves the next agent (the tool's schema follows the assigned role); a session holding a task
    // works it through the tool, so a hidden registration turns visible.
    if (kind === "task") registerFactoryTool(pi, task.scouts, cards);
    // Pi may switch sessions in process: the other kind's notifier and widget go, the task follows the new branch.
    if (kind === "task") supervisor.end();
    else {
      await supervisor.sessionStart(ctx);
      await workspace.sessionStart(ctx);
    }
    await task.sessionStart(ctx);
  });
  pi.on("session_shutdown", async () => {
    await workspace.rest();
    if (kind === "task") task.shutdown();
    else await supervisor.shutdown();
  });
  pi.on("turn_end", async (event, ctx) => {
    if (kind === "task") return task.turnEnd(event, ctx);
    await supervisor.turnEnd(ctx);
    return workspace.turnEnd(event, ctx);
  });
  pi.on("tool_call", (event, ctx) => (kind === "task" ? task.toolCall(event, ctx) : undefined));
  pi.on("before_agent_start", (event, ctx) => (kind === "task" ? task.beforeAgentStart(event, ctx) : supervisor.beforeAgentStart(event, ctx)));
  pi.on("session_tree", (_event, ctx) => (kind === "task" ? task.sessionTree(ctx) : undefined));
  pi.on("input", (event, ctx) => {
    if (kind === "task") return task.input(event, ctx);
    // `/skill:factory` (or `/skill:brainstorm`, whose approved plans land in the factory) is the user asking for
    // the factory: the tool and the supervisor's `map_read` join the model's set for the rest of the session.
    if (factorySkillSeen || !FACTORY_SKILL_CALL.test(String(event.text ?? "").trim())) return;
    factorySkillSeen = true;
    registerFactoryTool(pi, task.scouts, cards);
    registerSupervisorMapRead(pi);
  });
  pi.on("agent_start", (_event, ctx) => (kind === "task" ? task.agentStart(ctx) : workspace.agentStart(ctx)));
  pi.on("agent_before_settle", (event, ctx) => (kind === "task" ? task.beforeSettle(event, ctx) : undefined));
  pi.on("agent_settled", (event, ctx) => (kind === "task" ? task.settled(event, ctx) : workspace.rest()));
}
