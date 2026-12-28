/** The role table: which loaded tools each role sees, which roles are launched with the writer instructions, and that its contexts name no map tool it is not offered. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AGENT_ROLES, type ContextRole, ROLES, roleTools, threadServerTools, visibleTools } from "./agent-roles.ts";
import { AGENT_TOOLS, isToolOfRole } from "../actions/agent-tools.ts";
import { compose } from "./context-launcher.ts";
import { MESSAGE_TOOL_NAME } from "./message-host.ts";
import { restoreEnv } from "../base/base-test-kit.ts";

const READING_TOOLS = ["symbol_search", "module_report", "read_symbol", "read_enclosing", "project_report"];
const HIDDEN_TOOLS = ["pi_lens_activate_tools", "agent_browser_web_search"];
const TODAYS_TOOLS: Record<string, string[]> = {
  reviewer: ["read", "grep", "find", "ls", "bash", "read_diff", "app", "browser", "report_finding", "notify_supervisor", "submit_verdict"],
  scout: ["read", "grep", "find", "ls", "bash", "git", "map_read", "map_write", "report_finding"],
  orchestrator: ["read", "grep", "find", "ls", "bash", "factory", "spawn_subagent", "report_finding", "contract_write", "map_read", "factory_message", "app", "browser", "orchestration_done", "wave_changelog"],
  architect: ["read", "grep", "find", "ls", "bash", "factory", "map_read", "contract_write", "report_finding", "architect_done"],
  planner: ["read", "grep", "find", "ls", "bash", "factory", "map_read", "factory_message", "planner_done"],
  committer: ["read", "grep", "find", "ls", "commit_message"],
  explainer: ["read", "grep", "find", "ls", "bash", "git", "map_read"],
};
const EDITING_ROLES = ["coder", "documenter"];
const EDITING_FACTORY_TOOLS = ["factory", "report_finding", "map_read", "map_write", "factory_message", "app", "browser", "coder_done", "commit_message"];
const OTHER_ROLES_FACTORY_TOOLS = ["submit_verdict", "orchestration_done", "wave_changelog", "git", "read_diff", "contract_write"];
const PI_TOOLS = ["read", "grep", "find", "ls", "bash", "edit", "write", "hashline_edit", "codemode", "tool_search", "lens_diagnostics", "agent_browser", ...READING_TOOLS];
const NEVER_FOR_READERS = ["edit", "write", "hashline_edit", "codemode", "tool_search", "lens_diagnostics", ...HIDDEN_TOOLS, "agent_browser"];
const LOADED = [...new Set([...Object.values(TODAYS_TOOLS).flat(), ...EDITING_FACTORY_TOOLS, ...PI_TOOLS, ...HIDDEN_TOOLS, "user_tool"])];

let agentDir: string;
const savedEnv = { ...process.env };

beforeEach(async () => {
  agentDir = await mkdtemp(join(tmpdir(), "factory-agent-roles-"));
  process.env.PI_CODING_AGENT_DIR = agentDir;
});

afterEach(async () => {
  restoreEnv(savedEnv);
  await rm(agentDir, { recursive: true, force: true });
});

async function writeMachineConfig(config: Record<string, unknown>): Promise<void> {
  await mkdir(join(agentDir, "factory"), { recursive: true });
  await writeFile(join(agentDir, "factory", "agents.yaml"), Bun.YAML.stringify(config));
}

test.each([...AGENT_ROLES])("visibleTools(%s) with configured reading and hidden tools", async (role) => {
  await writeMachineConfig({ readingTools: READING_TOOLS, hiddenTools: HIDDEN_TOOLS });
  const visible = visibleTools(role, LOADED);
  if (EDITING_ROLES.includes(role)) {
    expect(new Set(visible)).toEqual(new Set([...EDITING_FACTORY_TOOLS, ...PI_TOOLS, "user_tool"]));
    expect(visible.filter((name) => OTHER_ROLES_FACTORY_TOOLS.includes(name))).toEqual([]);
    return;
  }
  expect(visible).toEqual(expect.arrayContaining([...TODAYS_TOOLS[role]!, ...READING_TOOLS]));
  expect(visible.filter((name) => NEVER_FOR_READERS.includes(name) || name === "user_tool")).toEqual([]);
  expect(visible).not.toContain("brainstorm");
});

test.each([...AGENT_ROLES].filter((role) => !EDITING_ROLES.includes(role)))("visibleTools(%s) without a machine file shows no extension tool", (role) => {
  const visible = visibleTools(role, LOADED);
  expect(new Set(visible)).toEqual(new Set(TODAYS_TOOLS[role]));
});

test.each([
  { role: "coder", isGiven: false },
  { role: "documenter", isGiven: false },
  { role: "scout", isGiven: true },
] as const)("the first message of $role holds the repository's instructions for file notes: $isGiven", async ({ role, isGiven }) => {
  const { first } = await compose(role, { root: agentDir, writerInstructions: "OWNER-RULES" });
  expect(first.includes("OWNER-RULES")).toBe(isGiven);
});

test.each(["planner.start", "planner.get"])("%s is the supervisor's action alone", (action) => {
  const rolesWith = [...AGENT_ROLES, "supervisor" as const].filter((role) => (roleTools(role).actions as readonly string[]).includes(action));
  expect(rolesWith).toEqual(["supervisor"]);
});

test.each([
  { tool: "coder_done", roles: ["coder", "documenter"] },
  { tool: "commit_message", roles: ["coder", "committer", "documenter"] },
])("$tool is granted to $roles alone", ({ tool, roles }) => {
  expect(AGENT_ROLES.filter((role) => threadServerTools(role).includes(tool)).sort()).toEqual([...roles]);
});

test("the explainer is granted neither report_finding nor map_write", () => {
  expect(threadServerTools("explainer")).not.toContain("report_finding");
  expect(threadServerTools("explainer")).not.toContain("map_write");
});

test("every role but the committer, the explainer and the planner is granted report_finding, none feedback", () => {
  const rolesWith = (tool: string) => AGENT_ROLES.filter((role) => threadServerTools(role).includes(tool));
  expect(rolesWith("report_finding").sort()).toEqual(["architect", "coder", "documenter", "orchestrator", "reviewer", "scout"]);
  expect(rolesWith("feedback")).toEqual([]);
});

test("coder, documenter, orchestrator, planner and supervisor are granted factory_message, no role ask_supervisor", () => {
  const rolesWith = (tool: string) => [...AGENT_ROLES, "supervisor" as const].filter((role) => roleTools(role).factoryTools.includes(tool));
  expect(rolesWith(MESSAGE_TOOL_NAME)).toEqual(["coder", "documenter", "orchestrator", "planner", "supervisor"]);
  expect(rolesWith("ask_supervisor")).toEqual([]);
});

test("only orchestrator and supervisor list spawn_subagent, no role scout", () => {
  const rolesWith = (tool: string) => [...AGENT_ROLES, "supervisor" as const].filter((role) => roleTools(role).factoryTools.includes(tool));
  expect(rolesWith("spawn_subagent")).toEqual(["orchestrator", "supervisor"]);
  expect(rolesWith("scout")).toEqual([]);
});

test.each(["factory_ask_supervisor", "factory_note"])("%s is granted to no new thread; the coders and documenters that have it can still call it", (tool) => {
  expect(AGENT_ROLES.filter((role) => threadServerTools(role).includes(tool))).toEqual([]);
  expect(AGENT_TOOLS.map(({ name }) => name)).toContain(tool);
  expect([...AGENT_ROLES, "supervisor"].filter((role) => isToolOfRole(role, tool))).toEqual(["coder", "documenter"]);
});

test.each([...AGENT_ROLES])("no context of %s names map_read unless the role is offered it", async (role) => {
  const isOffered = roleTools(role).factoryTools.includes("map_read");
  for (const contextRole of Object.keys(ROLES[role].firstMessages) as ContextRole[]) {
    const { system, first } = await compose(contextRole, { root: agentDir });
    if (!isOffered) expect(system + first).not.toContain("map_read");
  }
});

test.each([...AGENT_ROLES])("a thread of %s is granted its factory tools but the turn endings without a contract, each one served", (role) => {
  const endingsWithoutContract = ["submit_verdict", "architect_done"];
  const granted = threadServerTools(role);
  expect(granted).toEqual(ROLES[role].tools.factoryTools.filter((name) => !endingsWithoutContract.includes(name)));
  expect([...AGENT_TOOLS.map((tool) => tool.name), MESSAGE_TOOL_NAME]).toEqual(expect.arrayContaining(granted));
});

test.each(["orchestration_done", "wave_changelog"])("%s is granted to the orchestrator's thread alone", (tool) => {
  expect(AGENT_ROLES.filter((role) => threadServerTools(role).includes(tool))).toEqual(["orchestrator"]);
});

test.each([...AGENT_ROLES])("visibleTools(%s) shows pi-context-prune's tools to the orchestrator only", (role) => {
  const pruning = ["context_prune", "context_fold", "context_tree_query"];
  const visible = visibleTools(role, [...LOADED, ...pruning]);
  if (role === "orchestrator") expect(visible).toEqual(expect.arrayContaining(pruning));
  else expect(visible.filter((name) => pruning.includes(name))).toEqual([]);
});
