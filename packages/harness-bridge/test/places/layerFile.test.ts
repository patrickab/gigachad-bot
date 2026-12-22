// `parsePlaceFile` and `readRoleChain` on place and role files written to a temp dir: the layers they answer and the
// errors they reject. The home directory is never read: a `~` path is served by a `readText` fake.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";

import type { PlaceLayer } from "../../src/places/layer";
import { parsePlaceFile, readRoleChain } from "../../src/places/layerFile";
import { PlaceError } from "../../src/places/types";
import { RoleError } from "../../src/roles/role";

const VALID_DEFAULTS = "defaults:\n  harness: pi\n  model: claude-opus\n";

let directory: string;

beforeAll(async () => {
  directory = await mkdtemp(join(tmpdir(), "layer-file-"));
});
afterAll(async () => {
  await rm(directory, { recursive: true, force: true });
});

async function writeFileIn(relativePath: string, content: string): Promise<string> {
  const path = join(directory, relativePath);
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, content);
  return path;
}

function roleFile(name: string, fields: string, body = "Body"): string {
  return `---\nname: ${name}\n${fields}---\n${body}\n`;
}

async function rejection<E extends Error>(promise: Promise<unknown>, errorClass: new (...args: never[]) => E): Promise<E> {
  const error = await promise.then(
    () => null,
    (reason: unknown) => reason,
  );
  if (!(error instanceof errorClass)) throw new Error(`expected a ${errorClass.name}, got ${String(error)}`);
  return error;
}

function issueFields(error: { issues: string[] }): string[] {
  return error.issues.map((issue) => issue.slice(0, issue.indexOf(":")));
}

describe("parsePlaceFile", () => {
  test("a place file parses into its layer: paths resolved, hide resolved, no system prompt for an empty body", async () => {
    const placeDirectory = join(directory, "project", ".agents");
    const sharedContext = await writeFileIn("project/.agents/shared.md", "shared");
    const piContext = await writeFileIn("project/.agents/pi.md", "pi");
    const placeText = [
      "---",
      "role: ../roles/coder.role.md",
      "defaults:",
      "  model: claude-sonnet",
      "  thinking: low",
      "tools: [read, bash]",
      "skills: [~/skills/review, ./skills/local]",
      'contextFiles: ["role:shared.md", "workspace:AGENTS.md"]',
      "serverTools: { gigachad: [terminal] }",
      "harness:",
      "  pi-bare:",
      '    contextFiles: ["role:pi.md"]',
      "    extensions: [~/.pi/agent/extensions/x.ts]",
      "    idleCommand: /compact",
      "  claude-bare: opaque",
      "hide:",
      "  tools: [web_fetch]",
      "  serverTools: { memory: [recall] }",
      '  contextFiles: ["role:~/.claude/CLAUDE.md", "role:old.md", "workspace:NOTES.md"]',
      "  harness: { pi-bare: { agentDirEntries: [prompts] } }",
      "---",
      "",
      "",
    ].join("\n");
    const source = { place: "project", path: join(placeDirectory, "place.md"), commit: "abc123" } as const;

    const layer = await parsePlaceFile(placeText, source);

    const expected: PlaceLayer = {
      source,
      role: join(directory, "project", "roles", "coder.role.md"),
      model: "claude-sonnet" as PlaceLayer["model"],
      thinking: "low",
      tools: ["read", "bash"],
      mcpServers: [],
      serverTools: { gigachad: ["terminal"] },
      skills: [
        { name: "review", path: join(homedir(), "skills", "review") },
        { name: "local", path: join(placeDirectory, "skills", "local") },
      ],
      contextFiles: [
        { root: "role", path: sharedContext },
        { root: "workspace", path: "AGENTS.md" },
      ],
      harnessContextFiles: { "pi-bare": [{ root: "role", path: piContext }] },
      harnessExtras: {
        "pi-bare": { extensions: ["~/.pi/agent/extensions/x.ts"], idleCommand: "/compact" },
        "claude-bare": "opaque",
      },
      hide: {
        tools: ["web_fetch"],
        serverTools: { memory: ["recall"] },
        contextFiles: [join(homedir(), ".claude", "CLAUDE.md"), join(placeDirectory, "old.md"), "workspace:NOTES.md"],
        harness: { "pi-bare": { agentDirEntries: ["prompts"] } },
      },
    };
    expect(layer).toStrictEqual(expected);
  });

  test("a place file with an empty frontmatter and a body sets only the system prompt", async () => {
    const source = { place: "global", path: join(directory, "place.md") } as const;
    const layer = await parsePlaceFile("---\n---\n\nBe brief.\n", source);
    expect(layer.systemPrompt).toBe("Be brief.");
    expect(layer).toMatchObject({ tools: [], contextFiles: [], harnessExtras: {}, hide: {} });
    expect(layer.harness).toBeUndefined();
  });

  test("role-file fields and bad fields reject one PlaceError invalid with one issue per problem", async () => {
    const source = { place: "global", path: join(directory, "bad", "place.md") } as const;
    const placeText = [
      "---",
      "name: global",
      "handoff: { type: object }",
      "include: base.role.md",
      "tools: [teleport]",
      "defaults: { harness: '' }",
      "hide: { skills: review }",
      "---",
      "",
    ].join("\n");

    const error = await rejection(parsePlaceFile(placeText, source), PlaceError);

    expect([error.code, error.path]).toEqual(["invalid", source.path]);
    expect(issueFields(error).toSorted()).toEqual(
      ["name", "handoff", "include", "tools[0]", "defaults.harness", "hide.skills"].toSorted(),
    );
  });
});

describe("readRoleChain", () => {
  test("a chain answers its layers base first, the asked name, the nearest handoff and the texts read", async () => {
    const baseText = roleFile("base", `${VALID_DEFAULTS}handoff: { type: object, title: base }\ntools: [read]\n`, "Base prompt");
    const middleText = roleFile("middle", "include: ../base.role.md\nhandoff: { type: object, title: middle }\n");
    const childText = roleFile("child", "include: templates/middle.role.md\ndefaults: { thinking: high }\n", "");
    const basePath = await writeFileIn("chain/base.role.md", baseText);
    const middlePath = await writeFileIn("chain/templates/middle.role.md", middleText);
    const childPath = await writeFileIn("chain/child.role.md", childText);

    const chain = await readRoleChain(childPath);

    expect(chain.layers.map((layer) => layer.source)).toEqual([
      { place: "role", path: basePath, name: "base" },
      { place: "role", path: middlePath, name: "middle" },
      { place: "role", path: childPath, name: "child" },
    ]);
    expect([chain.name, chain.path]).toEqual(["child", childPath]);
    expect(chain.handoffSchema).toEqual({ type: "object", title: "middle" });
    expect(chain.texts).toEqual([baseText, middleText, childText]);
    const [base, middle, child] = chain.layers;
    expect([base!.harness, base!.model, base!.systemPrompt, base!.tools]).toEqual(["pi", "claude-opus", "Base prompt", ["read"]]);
    expect([child!.harness, child!.thinking, child!.systemPrompt]).toEqual([undefined, "high", undefined]);
    expect(middle!.hide).toEqual({});
  });

  test("an include with `~` resolves against the home directory and `readText` replaces every disk read", async () => {
    const childPath = join(directory, "virtual", "child.role.md");
    const basePath = join(homedir(), "templates", "base.role.md");
    const texts = new Map([
      [childPath, roleFile("child", "include: ~/templates/base.role.md\n")],
      [basePath, roleFile("base", VALID_DEFAULTS)],
    ]);
    const readText = async (path: string) => texts.get(path) ?? null;

    const chain = await readRoleChain(childPath, readText);

    expect(chain.layers.map((layer) => layer.source)).toEqual([
      { place: "role", path: basePath, name: "base" },
      { place: "role", path: childPath, name: "child" },
    ]);
  });

  test("a `null` from readText is a missing file", async () => {
    const missingPath = join(directory, "virtual", "absent.role.md");
    const error = await rejection(readRoleChain(missingPath, async () => null), RoleError);
    expect([error.code, error.path]).toEqual(["not_found", missingPath]);
  });

  test("a missing base rejects RoleError not_found naming the missing file", async () => {
    const childPath = await writeFileIn("orphan/child.role.md", roleFile("child", "include: gone.role.md\n"));
    const error = await rejection(readRoleChain(childPath), RoleError);
    expect([error.code, error.path]).toEqual(["not_found", join(directory, "orphan", "gone.role.md")]);
  });

  test("an include cycle rejects RoleError invalid with an issue starting `include:`", async () => {
    const firstPath = await writeFileIn("cycle/first.role.md", roleFile("first", "include: second.role.md\n"));
    await writeFileIn("cycle/second.role.md", roleFile("second", "include: first.role.md\n"));
    const error = await rejection(readRoleChain(firstPath), RoleError);
    expect(error.code).toBe("invalid");
    expect(error.issues).toHaveLength(1);
    expect(error.issues[0]).toStartWith("include:");
  });

  test("a chain that sets no model rejects RoleError invalid while a child inheriting both from its base loads", async () => {
    const harnessOnly = "defaults:\n  harness: pi\n";
    const unsetPath = await writeFileIn("unset/child.role.md", roleFile("child", `include: base.role.md\n${harnessOnly}`));
    const unsetBasePath = await writeFileIn("unset/base.role.md", roleFile("base", harnessOnly));
    const inheritingPath = await writeFileIn("inherit/child.role.md", roleFile("child", "include: base.role.md\n"));
    await writeFileIn("inherit/base.role.md", roleFile("base", VALID_DEFAULTS));

    const error = await rejection(readRoleChain(unsetPath), RoleError);
    const chain = await readRoleChain(inheritingPath);

    expect([error.code, error.path]).toEqual(["invalid", unsetBasePath]);
    expect(issueFields(error)).toEqual(["defaults.model"]);
    const chainDefaults: unknown[] = chain.layers.map((layer) => [layer.harness, layer.model]);
    expect(chainDefaults).toEqual([
      ["pi", "claude-opus"],
      [undefined, undefined],
    ]);
  });
});
