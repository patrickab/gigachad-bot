// The `plugin_list` and `plugin_call` tools of gigachad's MCP tool server: an agent runs the same actions as the pages of
// its project's plugins (backend `src/lib/host_programs/plugins.py`).
// - Two fixed tools instead of one per action: a thread's tools are fixed by its grant, so a new action needs no new grant
// - Only threads of a project with a plugin are granted them (`../engine/roleDefinition.ts`)
// - Plugins are found by the thread's workspace, a worktree counts as its main checkout
import { isRecord } from "../json.ts";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError } from "./backend.ts";
import type { ToolDeps, ToolFactory } from "./deps.ts";

/** A plugin of a project with its actions; `error` says why they cannot be listed. */
type WorkspacePlugin = {
  plugin: string;
  title: string;
  description: string;
  actions: { name: string; signature: string; description: string }[];
  error: string | null;
};

export const PLUGIN_TOOLS: readonly string[] = ["plugin_list", "plugin_call"];

/** Beyond it the answer is cut: a whole table would push everything else out of the model's context. */
const MAX_RESULT_CHARS = 50_000;

function clipped(text: string): string {
  if (text.length <= MAX_RESULT_CHARS) return text;
  return `${text.slice(0, MAX_RESULT_CHARS)}\n[cut: ${text.length} characters in total, narrow the input]`;
}

export const pluginTools: ToolFactory = (deps) => {
  /** Run `use` in the thread's workspace; a refusal of the backend is the tool's error. */
  async function inWorkspace(session: Parameters<ToolDeps["sessionWorkspace"]>[0], use: (workspace: string) => Promise<string>): Promise<ToolResult> {
    const workspace = await deps.sessionWorkspace(session);
    if (workspace === undefined) return { text: "Plugins belong to a project: this session has no working directory here.", isError: true };
    try {
      return { text: clipped(await use(workspace)) };
    } catch (error) {
      if (error instanceof BackendError) return { text: error.message, isError: true };
      throw error;
    }
  }

  const list: Tool = {
    name: "plugin_list",
    description: "List this project's gigachad plugins and the actions each offers, with their parameters.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    call: (_input, { session }) =>
      inWorkspace(session, async (workspace) => {
        const path = `/plugins/actions?${new URLSearchParams({ workspace })}`;
        const { plugins } = await deps.requestBackend<{ plugins: WorkspacePlugin[] }>("GET", path);
        if (plugins.length === 0) return "This project has no plugins.";
        return plugins
          .map(({ plugin, title, description, actions, error }) => {
            const lines = actions.map((action) => `  ${action.signature}${action.description ? `: ${action.description.replaceAll("\n", "\n    ")}` : ""}`);
            return [`${plugin} (${title})${description ? `: ${description}` : ""}`, ...lines, ...(error ? [`  error: ${error}`] : [])].join("\n");
          })
          .join("\n\n");
      }),
  };
  const call: Tool = {
    name: "plugin_call",
    description: "Run one action of a plugin of this project and return its result as JSON. The user's open plugin page shows the same data. See plugin_list for the actions.",
    inputSchema: {
      type: "object",
      properties: {
        plugin: { type: "string", description: "The plugin's name, as plugin_list shows it" },
        action: { type: "string" },
        input: { type: "object", description: "The action's parameters by name" },
      },
      required: ["plugin", "action"],
      additionalProperties: false,
    },
    call: async (input, { session, signal }) => {
      const { plugin, action, input: parameters = {} } = isRecord(input) ? input : {};
      if (typeof plugin !== "string" || typeof action !== "string" || !isRecord(parameters)) {
        return { text: "`plugin` and `action` must be texts, `input` an object.", isError: true };
      }
      return inWorkspace(session, async (workspace) => {
        const body = { workspace, plugin, action, input: parameters };
        const { result } = await deps.requestBackend<{ result: unknown }>("POST", "/plugins/call", { body, signal });
        return JSON.stringify(result);
      });
    },
  };
  return [list, call];
};
