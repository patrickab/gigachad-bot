// The `schedule_task`, `list_scheduled_tasks` and `delete_scheduled_task` tools of gigachad's MCP tool server: an agent
// manages the user's scheduled tasks when asked to in the chat.
// - Only the agents' way in: the backend (`src/lib/threads/scheduled_tasks.py`) keeps the tasks and its `task_scheduler.py` runs
//   them, so they come due whether or not a session is open; the user manages the same tasks in the app
// - A refusal of the backend is a text the agent can act on
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError, threadPath } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";

/** What an agent asks of a scheduled task; a part left out stays, or is the default of a new task. */
type TaskRequest = {
  title?: string;
  prompt?: string;
  schedule?: { cron?: string; biweekly?: boolean; everyMinutes?: number; runAt?: string; timezone?: string };
  target?: "this_session" | "new_sessions";
  cwd?: string;
  enabled?: boolean;
};

/** A scheduled task as the backend answers it, as far as the tools read it. */
export type ScheduledTask = {
  id: string;
  title: string;
  prompt: string;
  scheduleText: string;
  schedule: { cron: string | null; runAt: string | null; timezone: string };
  cwd: string | null;
  threadId: string | null;
  nextRunAt: string | null;
  lastRun: { status: string; startedAt: string; error: string | null } | null;
};

const HOST_TIMEZONE = Intl.DateTimeFormat().resolvedOptions().timeZone;

async function answered(ask: () => Promise<string>): Promise<ToolResult> {
  try {
    return { text: await ask() };
  } catch (error) {
    if (error instanceof BackendError) return { text: error.message, isError: true };
    throw error;
  }
}

/** The route of the scheduled tasks of the session's user, or of one of them. */
const tasksPath = (session: string, id?: string) => threadPath(session, id === undefined ? "scheduled-tasks" : `scheduled-tasks/${encodeURIComponent(id)}`);

export const scheduleTools: ToolFactory = ({ requestBackend }) => {
  const scheduleTask: Tool = {
    name: "schedule_task",
    description:
      "Create a scheduled task of the user, or change the one named by `id` (fields left out stay). gigachad sends `prompt` " +
      "to an agent session whenever the task comes due. Only when the user asks for something at a later time or repeatedly; " +
      "never to wait for a process or another session. Give exactly one of `cron`, `every_minutes` and `run_at`.",
    inputSchema: {
      type: "object",
      properties: {
        id: { type: "string", description: "The task to change; omit to create one" },
        title: { type: "string", description: "A few words the user recognizes the task by; required for a new task" },
        prompt: {
          type: "string",
          description:
            "What the agent of a run is told; required for a new task. Unless `target` is this_session it knows nothing of this " +
            "conversation: name goal, paths and what to report.",
        },
        cron: { type: "string", description: "Five fields, e.g. `0 8 * * 1-5`" },
        biweekly: { type: "boolean", description: "With a `cron` of one weekday and time like `0 9 * * 1`, the day a digit from 0 (Sunday) to 6: only every other week, from the next such day on. Repeat it when you change the `cron`" },
        every_minutes: { type: "integer", minimum: 5 },
        run_at: { type: "string", description: "A single run: ISO time, e.g. 2030-05-01T08:00, local to `timezone` without an offset" },
        timezone: { type: "string", description: `IANA name, default the task's, for a new task ${HOST_TIMEZONE}` },
        target: {
          type: "string",
          enum: ["new_sessions", "this_session"],
          description: "new_sessions (default): each run starts a fresh session. this_session: runs continue this conversation, for follow-ups that need it.",
        },
        folder: { type: "string", description: "Absolute folder new sessions start in, default the task's, for a new task this session's repository" },
        enabled: { type: "boolean", description: "false pauses the task, true resumes it" },
      },
      additionalProperties: false,
    },
    call: async (input, { session }) => {
      const text = (name: string) => (typeof input[name] === "string" ? input[name] : undefined);
      const id = text("id");
      const everyMinutes = typeof input.every_minutes === "number" ? input.every_minutes : undefined;
      const [cron, runAt, timezone, target] = [text("cron"), text("run_at"), text("timezone"), text("target")];
      if (runAt !== undefined && Number.isNaN(Date.parse(runAt))) return { text: "`run_at` must be an ISO time like 2030-05-01T08:00.", isError: true };
      const biweekly = input.biweekly === true;
      const hasSchedule = cron !== undefined || everyMinutes !== undefined || runAt !== undefined;
      const isBiweeklyAlone = input.biweekly !== undefined && !hasSchedule;
      if (isBiweeklyAlone || (biweekly && cron === undefined)) return { text: "`biweekly` needs the `cron` it belongs to.", isError: true };
      if (timezone !== undefined && !hasSchedule) return { text: "`timezone` needs the schedule it belongs to.", isError: true };
      const request: TaskRequest = {
        title: text("title"),
        prompt: text("prompt"),
        schedule: hasSchedule ? { cron, biweekly: biweekly || undefined, everyMinutes, runAt, timezone: timezone ?? (id === undefined ? HOST_TIMEZONE : undefined) } : undefined,
        target: target === "this_session" || target === "new_sessions" ? target : undefined,
        cwd: text("folder"),
        enabled: typeof input.enabled === "boolean" ? input.enabled : undefined,
      };
      return answered(async () => {
        const task = await requestBackend<ScheduledTask>("POST", tasksPath(session, id), { body: request });
        return `${id === undefined ? "Created" : "Changed"}: ${described(task, session)}`;
      });
    },
  };
  const listScheduledTasks: Tool = {
    name: "list_scheduled_tasks",
    description: "List all scheduled tasks of the user with their ids, next and last runs.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    call: (_input, { session }) =>
      answered(async () => {
        const tasks = await requestBackend<ScheduledTask[]>("GET", tasksPath(session));
        return tasks.map((task) => `- ${described(task, session)}\n  Prompt: ${task.prompt.replace(/\s+/g, " ")}`).join("\n") || "There are no scheduled tasks.";
      }),
  };
  const deleteScheduledTask: Tool = {
    name: "delete_scheduled_task",
    description: "Delete a scheduled task for good, when the user asks for it. `schedule_task` with `enabled` false only pauses it.",
    inputSchema: { type: "object", properties: { id: { type: "string" } }, required: ["id"], additionalProperties: false },
    call: async (input, { session }) => {
      const id = typeof input.id === "string" ? input.id : "";
      if (!id) return { text: "Pass the task's `id`.", isError: true };
      return answered(async () => {
        await requestBackend("POST", `${tasksPath(session, id)}/delete`);
        return "Deleted.";
      });
    },
  };
  return [scheduleTask, listScheduledTasks, deleteScheduledTask];
};

function described(task: ScheduledTask, session: string): string {
  const { cron, timezone } = task.schedule;
  const localTime = (iso: string) => `${new Date(iso).toLocaleString("sv-SE", { timeZone: timezone, dateStyle: "short", timeStyle: "short" })} ${timezone}`;
  const lastRun = task.lastRun;
  const isOver = task.schedule.runAt !== null && Date.parse(task.schedule.runAt) <= Date.now();
  return [
    `"${task.title}" (id ${task.id})`,
    `${task.scheduleText}${cron && cron !== task.scheduleText ? ` (${cron})` : ""}`,
    task.nextRunAt ? `next run ${localTime(task.nextRunAt)}` : isOver ? "no further run" : "paused",
    task.threadId === null ? `new sessions in ${task.cwd}` : task.threadId === session ? "in this session" : `in session ${task.threadId}`,
    ...(lastRun ? [`last run ${lastRun.status} ${localTime(lastRun.startedAt)}${lastRun.error ? `: ${lastRun.error}` : ""}`] : []),
  ].join(", ");
}
