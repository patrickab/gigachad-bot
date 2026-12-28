/** Every role's initial context (`context-launcher.ts`) from a temp root and a temp agent dir. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { compose } from "./context-launcher.ts";
import { AGENT_ROLES, ROLES, type AgentRole, type ContextRole, type RoleRow } from "./agent-roles.ts";
import { PROMPT_CODER, PROMPT_HAND_OVER, PROMPT_NO_FULL_SUITES, PROMPT_ORCHESTRATOR, SCOUT_BRIEF_INSTRUCTION } from "./prompts.ts";
import { agentDefinition, agentDefinitionPath } from "./agent-definitions.ts";
import { agentConfigPath } from "../base/settings.ts";

let root: string;
const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "context-launcher-"));
  process.env.PI_CODING_AGENT_DIR = join(root, "agent");
});
afterEach(() => {
  process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  rmSync(root, { recursive: true, force: true });
});

/** Writes the machine's agent configuration: `prompts` and `fastPrompts` of role -> fragment file names under root. */
function configureFragments(prompts: Record<string, string[]>, fastPrompts: Record<string, string[]> = {}): void {
  const absolute = (fragments: Record<string, string[]>) =>
    Object.fromEntries(Object.entries(fragments).map(([role, names]) => [role, names.map((name) => join(root, name))]));
  mkdirSync(join(root, "agent", "factory"), { recursive: true });
  writeFileSync(agentConfigPath(), JSON.stringify({ prompts: absolute(prompts), fastPrompts: absolute(fastPrompts) }));
}

const fragmentRecords = (parts: { name: string; source: string; stable: boolean }[]) =>
  parts.filter((part) => part.source.startsWith(root)).map(({ name, source, stable }) => ({ name, source, stable }));

test("configured fragments lead the system prompt in order, per lane and per row; none without configuration", async () => {
  writeRoot({ "core.md": "CORE\n", "quality.md": "QUALITY", "review.md": "REVIEW" });
  expect(fragmentRecords((await compose("coder", { root })).parts)).toEqual([]);
  configureFragments({ coder: ["quality.md", "core.md"], reviewer: ["review.md"] }, { coder: ["core.md"] });
  const coder = await compose("coder", { root });
  expect(coder.system.startsWith("QUALITY\n\nCORE\n\n")).toBe(true);
  expect(fragmentRecords(coder.parts)).toEqual([
    { name: "quality.md", source: join(root, "quality.md"), stable: true },
    { name: "core.md", source: join(root, "core.md"), stable: true },
  ]);
  const fastCoder = await compose("coder", { root, lane: "fast" });
  expect(fragmentRecords(fastCoder.parts).map((part) => part.name)).toEqual(["core.md"]);
  const fit = await compose("reviewer-fit", { root });
  expect(fit.system.startsWith("REVIEW\n\n")).toBe(true);
  expect(fragmentRecords((await compose("scout", { root })).parts)).toEqual([]);
});

test("compose fails naming a missing fragment file or a fragment key that names no role", async () => {
  const cases: [Record<string, string[]>, Record<string, string[]>, string][] = [
    [{ coder: ["absent.md"] }, {}, "absent.md"],
    [{ nobody: [] }, {}, "prompts.nobody"],
    [{}, { reviewer: [] }, "fastPrompts.reviewer"],
  ];
  for (const [prompts, fastPrompts, named] of cases) {
    configureFragments(prompts, fastPrompts);
    await expect(compose("coder", { root })).rejects.toThrow(named);
  }
});

function writeRoot(files: Record<string, string>): void {
  for (const [path, text] of Object.entries(files)) {
    mkdirSync(join(root, path, ".."), { recursive: true });
    writeFileSync(join(root, path), text);
  }
}
test("compose's parts: stable ones join to system, volatile ones to first, named by export, file or input", async () => {
  writeRoot({ "AGENTS.md": "AGENTS-RULES" });
  const joined = (parts: { text: string }[]): string => parts.map((part) => part.text).join("\n\n");
  for (const role of ["orchestrator", "scout"] as const) {
    const context = await compose(role, { root, rolePrompt: "ROLE", mapViews: "", concern: "CONCERN", tasks: "", header: "HEADER" });
    expect(joined(context.parts.filter((part) => part.stable))).toBe(context.system);
    expect(joined(context.parts.filter((part) => !part.stable))).toBe(context.first);
    expect(context.parts.some((part) => part.name === "mapViews" || part.name === "tasks")).toBe(false);
    expect(context.parts.find((part) => part.name === "AGENTS.md")?.source).toBe(join(root, "AGENTS.md"));
    expect(context.parts.find((part) => part.name === (role === "scout" ? "concern" : "header"))?.source).toBe("input");
    for (const part of context.parts) expect(part.tokens).toBe(Math.ceil(part.chars / 4));
  }
  const orchestrator = await compose("orchestrator", { root, rolePrompt: "ROLE" });
  expect(orchestrator.parts.find((part) => part.text === PROMPT_ORCHESTRATOR)).toMatchObject({ name: "PROMPT_ORCHESTRATOR", source: "src/agents/prompts.ts" });
  const scout = await compose("scout", { root, concern: "CONCERN" });
  expect(scout.parts.at(-1)).toMatchObject({ name: "SCOUT_BRIEF_INSTRUCTION", text: SCOUT_BRIEF_INSTRUCTION });
});

test("the role's definition leads its protocol, below the configured fragments; the fast lane has none", async () => {
  writeRoot({ "core.md": "CORE" });
  configureFragments({ coder: ["core.md"] });
  const definition = agentDefinition("coder").prompt;
  const { system, parts } = await compose("coder", { root });
  expect(system.startsWith(`CORE\n\n${definition}\n\n${PROMPT_CODER}`)).toBe(true);
  expect(parts[1]).toMatchObject({ name: "coder.md", source: agentDefinitionPath("coder"), stable: true });
  expect((await compose("coder", { root, lane: "fast" })).parts.map((part) => part.name)).not.toContain("coder.md");
});

test("the roles that write files get the rule against shell writes, a reader role does not", async () => {
  const writingFilesRule = "**Writing files**";
  for (const role of ["coder", "documenter"] as const) expect((await compose(role, { root })).system).toContain(writingFilesRule);
  expect((await compose("reviewer-fit", { root })).system).not.toContain(writingFilesRule);
});

const occurrencesOf = (text: string, system: string): number => system.split(text).length - 1;

/** Every launch context's system prompt, the fast lane's too. */
async function everySystemPrompt(): Promise<{ role: AgentRole; contextRole: ContextRole; lane: "fast" | undefined; system: string }[]> {
  const contexts = AGENT_ROLES.flatMap((role) => {
    const { firstMessages, fastSystem }: RoleRow = ROLES[role];
    const lanes = fastSystem === undefined ? [undefined] : [undefined, "fast" as const];
    return (Object.keys(firstMessages) as ContextRole[]).flatMap((contextRole) => lanes.map((lane) => ({ role, contextRole, lane })));
  });
  return Promise.all(contexts.map(async (context) => ({ ...context, system: (await compose(context.contextRole, { root, lane: context.lane })).system })));
}

test("every role with a shell is told once to run no full test suites, in both lanes; a role without one is not", async () => {
  for (const { role, contextRole, lane, system } of await everySystemPrompt()) {
    const { otherTools }: RoleRow["tools"] = ROLES[role].tools;
    const hasShell = otherTools === "every-loaded" || otherTools.includes("bash");
    expect({ contextRole, lane, occurrences: occurrencesOf(PROMPT_NO_FULL_SUITES, system) }).toEqual({ contextRole, lane, occurrences: hasShell ? 1 : 0 });
  }
});

test("the orchestrator, the architect and the coder get the escalation line, no other role does", async () => {
  const escalationLine = "- A requirement that needs enormous effort for a benefit out of proportion to it: before building it, tell whoever gave you the work";
  const occurrences: Partial<Record<ContextRole, number>> = {};
  for (const role of AGENT_ROLES) occurrences[role] = (await compose(role, { root })).system.split(escalationLine).length - 1;
  expect(occurrences).toEqual({ coder: 1, documenter: 0, reviewer: 0, scout: 0, explainer: 0, orchestrator: 1, architect: 1, planner: 0, committer: 0 });
});

test("storyFormat answers the file's text, and null when the file is missing", () => {
  // Bun reads HOME once, at startup: each case asks a process of its own.
  const script = `import { storyFormat } from ${JSON.stringify(join(import.meta.dir, "context-launcher.ts"))}; console.log(JSON.stringify(await storyFormat()));`;
  const asked = (): unknown => JSON.parse(execFileSync(process.execPath, ["-e", script], { env: { ...process.env, HOME: root }, encoding: "utf8" }));
  expect(asked()).toBeNull();
  writeRoot({ ".agents/prompts/story-format.md": "STORY\n" });
  expect(asked()).toBe("STORY\n");
});

test("every role, in both lanes, is given the shared hand-over rule exactly once", async () => {
  for (const { contextRole, lane, system } of await everySystemPrompt()) {
    expect({ contextRole, lane, occurrences: occurrencesOf(PROMPT_HAND_OVER, system) }).toEqual({ contextRole, lane, occurrences: 1 });
  }
});

test("both reviews judge whether an improvement is worth its complexity; the coder reports its figures and removes what is not", async () => {
  for (const role of ["reviewer", "reviewer-fit"] as const) expect((await compose(role, { root })).system).toContain("must justify the complexity it adds");
  const coder = (await compose("coder", { root })).system;
  expect(coder).toContain("Report before, after, how you measured and the added lines of code");
  expect(coder).toContain("**A finding that something is not worth its complexity**: remove it");
});
