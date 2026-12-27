/** The agents' definitions (`agents/<role>.md`): each one's format and freedom from the factory, and what one faulty file stops. */
import { afterAll, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { tmpdir } from "node:os";
import { agentRole } from "harness-bridge";
import { makeCurrentRelease } from "../base/base-test-kit.ts";
import { agentDefinition, agentDefinitionPath } from "./agent-definitions.ts";
import { AGENT_ROLES, FACTORY_TOOLS } from "./agent-roles.ts";

const RELEASE_COMMIT = "d".repeat(40);
const scratch = mkdtempSync(join(tmpdir(), "agent-definitions-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

/** What only the factory gives an agent; its single-word tools (`git`, `app`) are also plain words. */
const factoryToolNames = [...FACTORY_TOOLS].filter((name) => name.includes("_"));
const FACTORY_WORDS = [...factoryToolNames, "contract_write", "memory-store", "FACTORY_", "`factory", "factory_", "factory.yaml", "`ask`", "`reply`", "`send`"];

test.each([...AGENT_ROLES])("the definition of %s is the role's, names built-in tools only and nothing of the factory", (role) => {
  const definition = agentDefinition(role);
  expect(definition.name).toBe(role);
  // Refuses a tool that is not built in and any key but `tools`
  const { tools } = agentRole(definition, { path: agentDefinitionPath(role), defaults: { harness: "pi-bare", model: "test/model" } as never });
  expect(tools.length).toBeGreaterThan(0);
  expect(FACTORY_WORDS.filter((word) => `${definition.description}\n${definition.prompt}`.includes(word))).toEqual([]);
});

test("every definition file is a role's", () => {
  const files = readdirSync(join(agentDefinitionPath("scout"), "..")).filter((name) => name.endsWith(".md"));
  expect(files.sort()).toEqual(AGENT_ROLES.map((role) => basename(agentDefinitionPath(role))).sort());
});

const FAULTS = [
  { fault: "another name", change: (text: string) => text.replace("name: scout", "name: spy"), named: "name: " },
  { fault: "no tools", change: (text: string) => text.replace(/^tools: .*\n/m, ""), named: "tools: " },
  { fault: "no frontmatter", change: () => "no agent\n", named: "frontmatter" },
];
test.each(FAULTS)("a definition with $fault fails its own role's run, neither a Pi session's start nor another role", ({ change, named }) => {
  const root = makeCurrentRelease(RELEASE_COMMIT);
  const definitions = join(root, "..", "..", "agents");
  const faulty = join(definitions, "scout.md");
  writeFileSync(faulty, change(readFileSync(agentDefinitionPath("scout"), "utf8")));
  // `tasks.start` and a coder's session load these; the first is all a Pi session loads at its start
  const script = `
    await import(${JSON.stringify(join(root, "src", "pi", "index.ts"))});
    await import(${JSON.stringify(join(root, "src", "actions", "action.ts"))});
    await import(${JSON.stringify(join(root, "src", "pi", "task-session.ts"))});
    await import(${JSON.stringify(join(root, "src", "agents", "thread-agent.ts"))});
    const { agentDefinition } = await import(${JSON.stringify(join(root, "src", "agents", "agent-definitions.ts"))});
    const { runRoleChild } = await import(${JSON.stringify(join(root, "src", "agents", "role-child.ts"))});
    const { end } = await runRoleChild("scout", { log: () => {} });
    let refusal = null;
    try { agentDefinition("scout"); } catch (error) { refusal = { name: error.name, path: error.path, message: error.message }; }
    console.log(JSON.stringify({ reviewer: agentDefinition("reviewer").name, refusal, end }));
    process.exit(0);
  `;
  const scriptFile = join(scratch, "load.ts");
  writeFileSync(scriptFile, script);
  const answer = JSON.parse(execFileSync(process.execPath, [scriptFile], { encoding: "utf8" }).trim().split("\n").at(-1)!);
  expect(answer).toEqual({
    reviewer: "reviewer",
    refusal: { name: "PlaceError", path: faulty, message: expect.stringContaining(named) },
    end: { kind: "failed", error: answer.refusal.message },
  });
  rmSync(join(root, "..", ".."), { recursive: true });
});
