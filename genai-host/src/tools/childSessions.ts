// The tools with which a session starts child sessions, messages and lists them; the backend runs them and wakes the parent.
import type { Tool } from "harness-bridge/tools";
import { threadPath } from "./backend.ts";
import { answerUnlessRefused, refusal, type ToolFactory } from "./deps.ts";

export type ChildSession = { threadId: string; title: string; status: string; isAwaited: boolean };

const childrenPath = (session: string) => threadPath(session, "children");

export const childSessionTools: ToolFactory = ({ requestBackend }) => {
  const startChildSession: Tool = {
    name: "start_child_session",
    description:
      "Start another agent session that works for you in its own worktree, beside you and other children. The user sees it as a " +
      "session and can steer it. Use it when the user wants work done in parallel or by other agents; a small or sequential step " +
      "you do yourself, and a question `spawn_subagent` answers. Give parallel children separate files. Returns at once: end your " +
      "turn when nothing else is left, you are woken with each child's last message and branch. Then check the work and " +
      "merge that branch into yours with git.",
    inputSchema: {
      type: "object",
      properties: {
        title: { type: "string", description: "A few words the user recognizes the task by" },
        task: {
          type: "string",
          description: "The whole task. The child knows nothing of this conversation: name goal, files, what must not change, known facts and what to report",
        },
        model: { type: "string", description: "Like `anthropic/claude-sonnet-5-6`; default this session's" },
      },
      required: ["title", "task"],
      additionalProperties: false,
    },
    call: async (input, { session }) => {
      const { title, task, model } = input;
      if (typeof title !== "string" || typeof task !== "string") return refusal("Pass `title` and `task`.");
      return answerUnlessRefused(async () => {
        const threadId = await requestBackend<string>("POST", childrenPath(session), { body: { title, task, model } });
        return `Started "${title}" (id ${threadId}). You are woken once it stops.`;
      });
    },
  };
  const messageChildSession: Tool = {
    name: "message_child_session",
    description: "Send a child session a further message: an answer, a correction or more work. One at work gets it after its turn. You are woken once it stops.",
    inputSchema: {
      type: "object",
      properties: { id: { type: "string" }, text: { type: "string" } },
      required: ["id", "text"],
      additionalProperties: false,
    },
    call: async (input, { session }) => {
      const { id, text } = input;
      if (typeof id !== "string" || typeof text !== "string") return refusal("Pass `id` and `text`.");
      return answerUnlessRefused(async () => {
        await requestBackend("POST", `${childrenPath(session)}/${encodeURIComponent(id)}/messages`, { body: { text } });
        return "Sent. You are woken once it stops.";
      });
    },
  };
  const listChildSessions: Tool = {
    name: "list_child_sessions",
    description: "List the child sessions of this session with their ids and states. Never poll it: you are woken.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    call: (_input, { session }) =>
      answerUnlessRefused(async () => {
        const children = await requestBackend<ChildSession[]>("GET", childrenPath(session));
        return children.map(described).join("\n") || "This session has no child sessions.";
      }),
  };
  return [startChildSession, messageChildSession, listChildSessions];
};

function described({ title, threadId, status, isAwaited }: ChildSession): string {
  return `- "${title}" (id ${threadId}), ${status}${isAwaited ? ", you are woken with its result" : ""}`;
}
