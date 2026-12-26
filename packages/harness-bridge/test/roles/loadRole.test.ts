// `loadRole` against the fixture role files (one per consumer kind, one with per-harness blocks) and a table of broken
// role files written to a temp dir; each broken file must reject `RoleError` with the contract's code and the file's path.
// Role include chains are written to the temp dir too: a loaded role is its chain merged, base first.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadRole } from "../../src/roles/loadRole";
import { RoleError, type Role } from "../../src/roles/role";

const FIXTURES = join(import.meta.dir, "fixtures");
const FACTORY_ROLE = join(FIXTURES, "factory", "coder.role.md");
const GIGACHAD_ROLE = join(FIXTURES, "gigachad", "workbench.role.md");
const PER_HARNESS_ROLE = join(FIXTURES, "gigachad", "coding.role.md");
const VALID_DEFAULTS = "defaults:\n  harness: pi\n  model: claude-opus\n";

let directory: string;

beforeAll(async () => {
  directory = await mkdtemp(join(tmpdir(), "load-role-"));
});
afterAll(async () => {
  await rm(directory, { recursive: true, force: true });
});

async function writeRole(fileName: string, content: string): Promise<string> {
  const path = join(directory, fileName);
  await writeFile(path, content);
  return path;
}

async function loadError(path: string): Promise<RoleError> {
  const error = await loadRole(path).then(
    () => null,
    (rejection: unknown) => rejection,
  );
  if (!(error instanceof RoleError)) throw new Error(`expected a RoleError, got ${String(error)}`);
  return error;
}

describe("fixture role files", () => {
  test("a factory-style role loads with resolved paths and the handoff schema from its file", async () => {
    const role = await loadRole(FACTORY_ROLE);
    const factoryDirectory = join(FIXTURES, "factory");
    const expected: Role = {
      name: "coder",
      path: FACTORY_ROLE,
      defaults: { harness: "pi", model: "claude-opus", thinking: "high" } as Role["defaults"],
      hasHandoff: true,
      systemPrompt:
        "You are a coder of the agent factory: you build one task in your own worktree.\n\n" +
        "Report what you changed and how you checked it.",
      tools: ["read", "write", "edit", "bash", "grep", "find", "ls"],
      mcpServers: [],
      skills: [{ name: "test-driven", path: join(factoryDirectory, "skills", "test-driven") }],
      contextFiles: [
        { root: "role", path: join(factoryDirectory, "context", "coding-guidelines.md") },
        { root: "workspace", path: "AGENTS.md" },
      ],
      handoffSchema: await Bun.file(join(factoryDirectory, "coder.handoff.json")).json(),
      harnessExtras: {},
      harnessContextFiles: {},
      serverTools: { factory: ["await_review", "report_progress"], memory: ["recall"] },
    };
    expect(role).toEqual(expected);
    expect(Object.keys(role.serverTools)).toEqual(["factory", "memory"]);
  });

  test("a gigachad-style role loads with an MCP server, harness extras and no handoff", async () => {
    const role = await loadRole(GIGACHAD_ROLE);
    const expected: Role = {
      name: "workbench",
      path: GIGACHAD_ROLE,
      defaults: { harness: "pi", model: "claude-sonnet" } as Role["defaults"],
      hasHandoff: false,
      systemPrompt: "You are the workbench assistant of gigachad: answer the user's questions about their documents.",
      tools: ["read", "web_fetch", "web_search"],
      mcpServers: [
        { name: "documents", command: "bun", args: ["run", "mcp/documents.ts"], env: { DOCUMENTS_ROOT: "/srv/documents" } },
      ],
      skills: [],
      contextFiles: [],
      handoffSchema: null,
      harnessExtras: { pi: { extensions: ["workbench-tools"], idleCommand: "/compact" } },
      harnessContextFiles: {},
      serverTools: {},
    };
    expect(role).toEqual(expected);
  });

  test("a role with per-harness context files keeps them out of the harness's extras", async () => {
    const role = await loadRole(PER_HARNESS_ROLE);
    const contextDirectory = join(FIXTURES, "gigachad", "context");

    expect(role.contextFiles).toEqual([
      { root: "role", path: join(contextDirectory, "shared.md") },
      { root: "workspace", path: "AGENTS.md" },
    ]);
    expect(role.harnessContextFiles).toEqual({
      "pi-bare": [
        { root: "role", path: join(contextDirectory, "pi.md") },
        { root: "workspace", path: "PI.md" },
      ],
      "claude-bare": [
        { root: "role", path: join(contextDirectory, "claude.md") },
        { root: "workspace", path: "CLAUDE.md" },
      ],
    });
    expect(role.harnessExtras).toEqual({
      "pi-bare": {
        extensions: ["/opt/pi/extensions/workbench.ts"],
        agentDirEntries: ["prompts", "themes/dark.json"],
        settingsKeys: ["theme", "compaction"],
      },
    });
  });
});

test("an empty harness block yields no extras", async () => {
  const path = await writeRole("empty.role.md", `---\nname: empty\n${VALID_DEFAULTS}harness:\n  pi: {}\n---\nBody`);
  const role = await loadRole(path);
  expect(role.harnessExtras).toEqual({});
});

describe("agentDirCopies", () => {
  test("a valid list stays unchanged and in order in the harness extras", async () => {
    const copies = ["themes", "context-prune/settings.json", "prompts/review.md"];
    const harnessBlocks = [
      "harness:",
      "  pi:",
      "    agentDirEntries: [factory, context-prune-extra]",
      `    agentDirCopies: [${copies.join(", ")}]`,
      "",
    ].join("\n");
    const content = `---\nname: valid-copies\n${VALID_DEFAULTS}${harnessBlocks}---\nBody\n`;
    const path = await writeRole("valid-copies.role.md", content);
    const role = await loadRole(path);
    expect(role.harnessExtras.pi).toEqual({
      agentDirEntries: ["factory", "context-prune-extra"],
      agentDirCopies: copies,
    });
  });
});

describe("a role with include loads as its merged chain", () => {
  const contextFileNames = ["base.md", "base-pi.md", "base-claude.md", "own.md", "own-pi.md"];
  const roleContext = (fileName: string) => ({ root: "role" as const, path: join(directory, fileName) });
  const baseRole = [
    "---",
    "name: base-template",
    "defaults: { harness: pi, model: base-model, thinking: high }",
    "tools: [read, bash]",
    'mcpServers: [{ name: docs, url: "http://localhost:1/mcp" }]',
    "serverTools: { factory: [await_review] }",
    "skills: [./skills/base]",
    'contextFiles: ["role:base.md", "workspace:AGENTS.md"]',
    "handoff: { type: object, required: [summary] }",
    "harness:",
    '  pi: { contextFiles: ["role:base-pi.md"], extensions: [./base.ts], idleCommand: base }',
    '  claude: { contextFiles: ["role:base-claude.md"] }',
    "---",
    "Base prompt",
  ].join("\n");
  const includingRole = (name: string, body: string) =>
    [
      "---",
      `name: ${name}`,
      "include: base-template.role.md",
      "defaults: { model: own-model }",
      "tools: [edit]",
      "hide: { tools: [bash] }",
      "serverTools: { factory: [report_progress] }",
      "skills: [./skills/own]",
      'contextFiles: ["role:own.md"]',
      "harness:",
      '  pi: { contextFiles: ["role:own-pi.md"], extensions: [./own.ts], idleCommand: own }',
      "---",
      body,
    ].join("\n");

  beforeAll(async () => {
    await Promise.all(contextFileNames.map((fileName) => writeFile(join(directory, fileName), fileName)));
    await writeRole("base-template.role.md", baseRole);
  });

  test("base items come first, own defaults and body win, a hidden base item is gone, the base's handoff is inherited", async () => {
    const path = await writeRole("templated.role.md", includingRole("templated", "Own prompt"));
    const expected: Role = {
      name: "templated",
      path,
      defaults: { harness: "pi", model: "own-model", thinking: "high" } as Role["defaults"],
      hasHandoff: true,
      systemPrompt: "Own prompt",
      tools: ["read", "edit"],
      mcpServers: [{ name: "docs", url: "http://localhost:1/mcp" }],
      skills: [
        { name: "base", path: join(directory, "skills", "base") },
        { name: "own", path: join(directory, "skills", "own") },
      ],
      contextFiles: [roleContext("base.md"), { root: "workspace", path: "AGENTS.md" }, roleContext("own.md")],
      handoffSchema: { type: "object", required: ["summary"] },
      harnessExtras: { pi: { extensions: ["./base.ts", "./own.ts"], idleCommand: "own" } },
      harnessContextFiles: {
        pi: [roleContext("base-pi.md"), roleContext("own-pi.md")],
        claude: [roleContext("base-claude.md")],
      },
      serverTools: { factory: ["await_review", "report_progress"] },
      hide: { tools: ["bash"] },
    };
    expect(await loadRole(path)).toEqual(expected);
  });

  test("an empty body takes the base's system prompt", async () => {
    const path = await writeRole("silent.role.md", includingRole("silent", ""));
    const role = await loadRole(path);
    expect(role.systemPrompt).toBe("Base prompt");
  });

  test("a three-file chain applies base first", async () => {
    const middle = "---\nname: middle\ninclude: base-template.role.md\ndefaults: { model: middle-model }\ntools: [grep]\n---\n";
    await writeRole("middle.role.md", middle);
    const top = '---\nname: top\ninclude: middle.role.md\ntools: [ls, read]\ncontextFiles: ["role:own.md"]\n---\n';
    const path = await writeRole("top.role.md", top);
    const role = await loadRole(path);
    expect(role.tools).toEqual(["read", "bash", "grep", "ls"]);
    expect(role.defaults.model).toBe("middle-model" as Role["defaults"]["model"]);
    expect(role.contextFiles).toEqual([
      roleContext("base.md"),
      { root: "workspace", path: "AGENTS.md" },
      roleContext("own.md"),
    ]);
  });

  test("a hide naming something no base has stays in the role's hide", async () => {
    const content = "---\nname: hider\ninclude: base-template.role.md\nhide: { mcpServers: [elsewhere] }\n---\n";
    const path = await writeRole("hider.role.md", content);
    const role = await loadRole(path);
    expect(role.mcpServers).toEqual([{ name: "docs", url: "http://localhost:1/mcp" }]);
    expect(role.hide).toEqual({ mcpServers: ["elsewhere"] });
  });
});

describe("the worktree setting of a chain", () => {
  const baseWith = (name: string, worktree: string) =>
    `---\nname: ${name}\n${worktree}${VALID_DEFAULTS}---\n`;
  const including = (name: string, base: string, worktree: string) =>
    `---\nname: ${name}\ninclude: ${base}.role.md\n${worktree}---\n`;

  const chains: { case: string; base: string; top: string; expected: boolean | undefined }[] = [
    { case: "the including file's false wins over the base's true", base: "worktree: true\n", top: "worktree: false\n", expected: false },
    { case: "only the base sets it", base: "worktree: true\n", top: "", expected: true },
    { case: "no file sets it", base: "", top: "", expected: undefined },
  ];

  test.each(chains.map((chain, index) => ({ ...chain, index })))("$case", async ({ base, top, expected, index }) => {
    await writeRole(`worktree-base-${index}.role.md`, baseWith(`worktree-base-${index}`, base));
    const path = await writeRole(`worktree-top-${index}.role.md`, including(`worktree-top-${index}`, `worktree-base-${index}`, top));

    const role = await loadRole(path);

    expect(role.worktree).toBe(expected);
    expect(Object.hasOwn(role, "worktree")).toBe(expected !== undefined);
  });

  test("a non-boolean value rejects invalid with a worktree issue beside the file's other issues", async () => {
    const path = await writeRole("worktree-bad.role.md", baseWith("worktree-bad", "worktree: 1\ntools: [teleport]\n"));
    const error = await loadError(path);

    expect([error.code, error.path]).toEqual(["invalid", path]);
    const issueFields = error.issues.map((issue) => issue.slice(0, issue.indexOf(":")));
    expect(issueFields.toSorted()).toEqual(["tools[0]", "worktree"]);
  });
});

describe("the additional finding categories of a chain", () => {
  const roleWith = (name: string, fields: string) => `---\nname: ${name}\n${fields}---\n`;
  const categories = (map: string) => `categories_findings_additional: ${map}\n`;

  test("a role and its include chain add up their categories", async () => {
    await writeRole("category-base.role.md", roleWith("category-base", categories("{ style: Hard to read. }") + VALID_DEFAULTS));
    const fields = `include: category-base.role.md\n${categories("{ cost: Too expensive. }")}`;
    const path = await writeRole("category-top.role.md", roleWith("category-top", fields));

    const role = await loadRole(path);

    expect(role.categoriesFindingsAdditional).toEqual({ style: "Hard to read.", cost: "Too expensive." });
  });

  test("the same name twice in the chain is refused, naming it", async () => {
    await writeRole("twice-base.role.md", roleWith("twice-base", categories("{ style: Hard to read. }") + VALID_DEFAULTS));
    const fields = `include: twice-base.role.md\n${categories("{ style: Ugly. }")}`;
    const path = await writeRole("twice-top.role.md", roleWith("twice-top", fields));

    const error = await loadError(path);

    expect([error.code, error.path]).toEqual(["invalid", path]);
    expect(error.message).toContain("categories_findings_additional.style");
  });

  const refused: { case: string; map: string; named: string }[] = [
    { case: "a blank name", map: '{ " ": Hard to read. }', named: "categories_findings_additional" },
    { case: "a blank sentence", map: '{ style: " " }', named: "categories_findings_additional.style" },
    { case: "a sentence that is no string", map: "{ style: 1 }", named: "categories_findings_additional.style" },
    { case: "a list", map: "[style]", named: "categories_findings_additional" },
    { case: "a string", map: "style", named: "categories_findings_additional" },
    { case: "an empty map", map: "{}", named: "categories_findings_additional" },
  ];

  test.each(refused.map((entry, index) => ({ ...entry, index })))("$case is refused, naming the field", async ({ map, named, index }) => {
    const name = `category-bad-${index}`;
    const path = await writeRole(`${name}.role.md`, roleWith(name, categories(map) + VALID_DEFAULTS));

    const error = await loadError(path);

    expect([error.code, error.path]).toEqual(["invalid", path]);
    expect(error.message).toContain(named);
  });
});

describe("broken role files reject RoleError", () => {
  type BrokenRole = { case: string; fileName: string; content: string };
  const frontmatter = (name: string, fields: string) => `---\nname: ${name}\n${fields}---\nBody\n`;

  const invalidRoles: BrokenRole[] = [
    { case: "no frontmatter", fileName: "plain.role.md", content: "Just a prompt\n" },
    { case: "bad YAML", fileName: "yaml.role.md", content: `---\nname: yaml\ntools: [read\n${VALID_DEFAULTS}---\n` },
    { case: "an unknown field", fileName: "unknown.role.md", content: frontmatter("unknown", `${VALID_DEFAULTS}task: build it\n`) },
    { case: "missing defaults", fileName: "nodefaults.role.md", content: frontmatter("nodefaults", "tools: [read]\n") },
    { case: "a name that differs from the file stem", fileName: "stem.role.md", content: frontmatter("other", VALID_DEFAULTS) },
    { case: "an unknown tool name", fileName: "tool.role.md", content: frontmatter("tool", `tools: [read, teleport]\n${VALID_DEFAULTS}`) },
    {
      case: "a context file entry without prefix",
      fileName: "prefix.role.md",
      content: frontmatter("prefix", `contextFiles: [notes.md]\n${VALID_DEFAULTS}`),
    },
    {
      case: "an unreadable role: context file",
      fileName: "context.role.md",
      content: frontmatter("context", `contextFiles: ["role:missing.md"]\n${VALID_DEFAULTS}`),
    },
    {
      case: "an unreadable handoff schema",
      fileName: "handoff.role.md",
      content: frontmatter("handoff", `handoff: missing.json\n${VALID_DEFAULTS}`),
    },
    {
      case: "a non-object handoff schema",
      fileName: "array.role.md",
      content: frontmatter("array", `handoff: array.json\n${VALID_DEFAULTS}`),
    },
  ];

  const invalidServerTools: { case: string; value: string }[] = [
    { case: "a list", value: "[await_review]" },
    { case: "a tool name instead of a list", value: "{ factory: await_review }" },
    { case: "an empty tool list", value: "{ factory: [] }" },
    { case: "a non-string tool name", value: "{ factory: [42] }" },
    { case: "an empty tool name", value: '{ factory: [""] }' },
  ];

  beforeAll(async () => {
    await writeFile(join(directory, "array.json"), "[1, 2]");
  });

  test("a missing file is not_found", async () => {
    const path = join(directory, "absent.role.md");
    const error = await loadError(path);
    expect([error.code, error.path]).toEqual(["not_found", path]);
  });

  test.each(invalidRoles)("$case is invalid", async ({ fileName, content }) => {
    const path = await writeRole(fileName, content);
    const error = await loadError(path);
    expect([error.code, error.path]).toEqual(["invalid", path]);
    expect(error.issues).toHaveLength(1);
  });

  test.each(invalidServerTools)("serverTools as $case is invalid naming the field", async ({ value }) => {
    const path = await writeRole("servers.role.md", frontmatter("servers", `serverTools: ${value}\n${VALID_DEFAULTS}`));
    const error = await loadError(path);
    expect(error.code).toBe("invalid");
    expect(error.issues).toHaveLength(1);
    expect(error.issues[0]).toStartWith("serverTools:");
  });

  test("invalid per-harness fields are one invalid error with one issue per problem, each naming its field", async () => {
    const harnessBlocks = [
      "harness:",
      "  pi-bare:",
      '    agentDirEntries: [../x, /abs, settings.json, prompts]',
      '    settingsKeys: [theme, ""]',
      "    contextFiles: [notes.md, \"role:missing.md\"]",
      "  claude-bare:",
      "    agentDirEntries: prompts",
      "    settingsKeys: theme",
      "",
    ].join("\n");
    const path = await writeRole("harness.role.md", frontmatter("harness", `${VALID_DEFAULTS}${harnessBlocks}`));
    const error = await loadError(path);

    expect(error.code).toBe("invalid");
    const issueFields = error.issues.map((issue) => issue.slice(0, issue.indexOf(":")));
    expect(issueFields.toSorted()).toEqual(
      [
        "harness.pi-bare.agentDirEntries[0]",
        "harness.pi-bare.agentDirEntries[1]",
        "harness.pi-bare.agentDirEntries[2]",
        "harness.pi-bare.settingsKeys",
        "harness.pi-bare.contextFiles[0]",
        "harness.pi-bare.contextFiles[1]",
        "harness.claude-bare.agentDirEntries",
        "harness.claude-bare.settingsKeys",
      ].toSorted(),
    );
  });

  test("invalid agentDirCopies are one invalid error with one issue per problem, each naming its entry", async () => {
    const harnessBlocks = [
      "harness:",
      "  pi-copies:",
      "    agentDirEntries: [context-prune]",
      "    agentDirCopies: [../x, /abs, auth.json, context-prune/settings.json, themes]",
      "  claude-copies:",
      "    agentDirCopies: themes",
      "",
    ].join("\n");
    const path = await writeRole("copies.role.md", frontmatter("copies", `${VALID_DEFAULTS}${harnessBlocks}`));
    const error = await loadError(path);

    expect(error.code).toBe("invalid");
    const issueFields = error.issues.map((issue) => issue.slice(0, issue.indexOf(":")));
    expect(issueFields.toSorted()).toEqual(
      [
        "harness.pi-copies.agentDirCopies[0]",
        "harness.pi-copies.agentDirCopies[1]",
        "harness.pi-copies.agentDirCopies[2]",
        "harness.pi-copies.agentDirCopies[3]",
        "harness.claude-copies.agentDirCopies",
      ].toSorted(),
    );
  });
});
