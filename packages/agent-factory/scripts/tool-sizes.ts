/**
 * Prints a markdown report of the size of every factory tool, per agent role and for the supervisor.
 * - Size of a tool = characters of `name` + `description` + `JSON.stringify(parameters)`
 * - A role's tools are read from the agent tool table, the supervisor's through a stand-in pi; no model
 * - `report_finding` is measured with the default categories; a repository's own ones change its size
 * - Runs in a temp HOME, agent dir and repo it removes at the end
 * - `brainstorm` is left out: it registers only with a brainstorm store or a marked session
 * Run: `bun scripts/tool-sizes.ts`; the report goes to stdout, no file is written (redirect it to keep one)
 */
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import type { AgentRole } from "../src/agents/agent-roles.ts";

interface RegisteredTool {
  name: string;
  description?: string;
  parameters?: unknown;
}

interface ToolSize {
  name: string;
  chars: number | null;
}

interface RoleReport {
  role: string;
  tools: ToolSize[];
}

type Handler = (event: unknown, ctx: unknown) => unknown;

const EXCLUDED_TOOL = "brainstorm";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-tool-sizes-")));
const repo = join(scratch, "repo");
mkdirSync(join(scratch, "agent", "factory"), { recursive: true });
mkdirSync(repo);
execFileSync("git", ["init", "-q", repo]);
// Set before the factory modules load: some read the home at import.
// Without a transpiler cache: bun would still write it into this home after its removal.
Object.assign(process.env, { HOME: scratch, PI_CODING_AGENT_DIR: join(scratch, "agent"), BUN_RUNTIME_TRANSPILER_CACHE_PATH: "0" });
delete process.env.FACTORY_PI_SLOT_ASSIGNMENT;
process.chdir(repo);

function sizeOf(tool: RegisteredTool): number {
  return tool.name.length + (tool.description ?? "").length + JSON.stringify(tool.parameters ?? {}).length;
}

/** A stand-in pi: keeps registered tools by name, runs handlers on `fire`. */
function standInPi() {
  const tools = new Map<string, RegisteredTool>();
  const handlers = new Map<string, Handler[]>();
  const noop = () => {};
  const pi = {
    registerTool: (tool: RegisteredTool) => tools.set(tool.name, tool),
    on: (event: string, handler: Handler) => handlers.set(event, [...(handlers.get(event) ?? []), handler]),
    getAllTools: () => [...tools.values()],
    setActiveTools: noop,
    registerCommand: noop,
    registerMessageRenderer: noop,
    registerEntryRenderer: noop,
    registerShortcut: noop,
  };
  const ctx = { cwd: repo, mode: "rpc", sessionManager: { getBranch: () => [], getSessionId: () => "session", getEntries: () => [] }, ui: { setWidget: noop, setStatus: noop } };
  const fire = async (event: string, payload: object = { reason: "startup" }) => {
    for (const handler of handlers.get(event) ?? []) await handler(payload, ctx);
  };
  // SAFETY: the factory's extensions call only the members this stand-in defines.
  return { api: pi as unknown as ExtensionAPI, tools, fire };
}

function measure(names: readonly string[], tools: Map<string, RegisteredTool>): ToolSize[] {
  return names
    .filter((name) => name !== EXCLUDED_TOOL)
    .map((name) => {
      const tool = tools.get(name);
      return { name, chars: tool === undefined ? null : sizeOf(tool) };
    });
}

/** Each role's tools as the factory's tool server lists them to its threads. */
async function measureRoles(): Promise<RoleReport[]> {
  const { AGENT_ROLES, threadServerTools } = await import("../src/agents/agent-roles.ts");
  const { AGENT_TOOLS } = await import("../src/actions/agent-tools.ts");
  const { MESSAGE_TOOL_NAME } = await import("../src/agents/session-figures.ts");
  const { poolToolListing } = await import("harness-bridge/message-pools");
  // Served beside the table, by the message host.
  const { name, description, inputSchema } = poolToolListing(MESSAGE_TOOL_NAME);
  const roleReport = async (role: AgentRole): Promise<RoleReport> => {
    const listed = new Map<string, RegisteredTool>([[name, { name, description, parameters: inputSchema }]]);
    for (const tool of AGENT_TOOLS.filter((candidate) => threadServerTools(role).includes(candidate.name))) {
      const { description, parameters } = (await tool.listingFor?.(role, undefined)) ?? tool;
      listed.set(tool.name, { name: tool.name, description, parameters });
    }
    return { role, tools: measure(threadServerTools(role), listed) };
  };
  return Promise.all(AGENT_ROLES.map(roleReport));
}

async function measureSupervisor(): Promise<RoleReport> {
  const { default: plugin } = await import("../src/pi/index.ts");
  const pi = standInPi();
  await plugin(pi.api);
  await pi.fire("session_start");
  // Until the user asks for the factory a stand-in holds the names of the hidden tools.
  await pi.fire("input", { text: "/skill:factory" });
  return { role: "supervisor", tools: measure([...pi.tools.keys()], pi.tools) };
}

async function measureFactoryTool(): Promise<RoleReport[]> {
  const { factoryToolDescription, factoryToolParameters, offeredActions } = await import("../src/actions/factory-tool.ts");
  const factoryTool = (role: "coder" | "supervisor") => {
    const actions = offeredActions(role);
    return sizeOf({ name: "factory", description: factoryToolDescription(actions), parameters: factoryToolParameters(actions) });
  };
  return [
    { role: "factory (task session)", tools: [{ name: "factory", chars: factoryTool("coder") }] },
    { role: "factory (not a task session)", tools: [{ name: "factory", chars: factoryTool("supervisor") }] },
  ];
}

const total = (report: RoleReport) => report.tools.reduce((sum, tool) => sum + (tool.chars ?? 0), 0);

function render(reports: RoleReport[]): string {
  const lines = [
    "# Tool sizes",
    "",
    "Characters of `name` + `description` + `JSON.stringify(parameters)` of every factory tool, per role; printed by `bun scripts/tool-sizes.ts`.",
    "",
    "## Totals",
    "",
    "| role | tools | chars |",
    "| --- | --- | --- |",
  ];
  for (const report of reports) lines.push(`| ${report.role} | ${report.tools.filter((tool) => tool.chars !== null).length} | ${total(report)} |`);
  for (const report of reports) {
    lines.push("", `## ${report.role}`, "", "| tool | chars |", "| --- | --- |");
    for (const tool of report.tools) lines.push(`| ${tool.name} | ${tool.chars ?? "not measured"} |`);
  }
  lines.push("", `Note: \`${EXCLUDED_TOOL}\` is excluded everywhere: it registers only with a brainstorm store or a marked session.`);
  return lines.join("\n");
}

try {
  const reports = [...(await measureRoles()), await measureSupervisor(), ...(await measureFactoryTool())];
  console.log(render(reports));
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
process.exit(0);
