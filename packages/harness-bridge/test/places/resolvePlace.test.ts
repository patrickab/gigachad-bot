// Every call gives `globalFile`: without it the owner's real one would be read.
import { afterAll, describe, expect, test } from "bun:test";
import { rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import {
  EngineError,
  PlaceError,
  resolvePlace,
  type AgentId,
  type AgentIssue,
  type AgentRef,
  type AgentRegistry,
  type ConfigVersion,
  type GeneralAgent,
  type HarnessId,
  type ModelId,
  type PlaceSource,
  type ThreadDeviations,
} from "../../src/index";
import {
  git,
  removeTemporaryDirectories,
  temporaryDirectory as createTemporaryDirectory,
  writeText,
} from "../support/gitRepository";

const PLACE_FILE = ".agents/place.md";

afterAll(removeTemporaryDirectories);

const temporaryDirectory = () => createTemporaryDirectory("resolve-place");

function fileText(frontmatter: string[], body = ""): string {
  return ["---", ...frontmatter, "---", body].join("\n");
}

async function newRepository(): Promise<string> {
  const repository = await temporaryDirectory();
  git(repository, "init", "--quiet", "-b", "main");
  return repository;
}

async function commitFile(repository: string, pathInRepo: string, text: string): Promise<void> {
  await writeText(join(repository, pathInRepo), text);
  git(repository, "add", "--", pathInRepo);
  git(repository, "commit", "--quiet", "-m", `write ${pathInRepo}`);
}

async function globalPlaceFile(frontmatter: string[], body = ""): Promise<string> {
  const path = join(await temporaryDirectory(), "place.md");
  await writeText(path, fileText(frontmatter, body));
  return path;
}

/** A cwd in no repository with only a global file that sets harness and model. */
async function plainPlace(frontmatter: string[] = []): Promise<{ cwd: string; globalFile: string }> {
  const globalFile = await globalPlaceFile(["defaults: { harness: pi, model: global-model }", ...frontmatter]);
  return { cwd: await temporaryDirectory(), globalFile };
}

async function rejection(promise: Promise<unknown>): Promise<unknown> {
  try {
    await promise;
  } catch (error) {
    return error;
  }
  throw new Error("expected a rejection");
}

describe("merge across places", () => {
  test("nearest wins across global, role, project and thread", async () => {
    const roles = await temporaryDirectory();
    await writeText(
      join(roles, "coder.role.md"),
      fileText(["name: coder", "defaults: { harness: pi, model: role-model, thinking: medium }"], "role prompt"),
    );
    const globalFile = await globalPlaceFile(
      [`role: ${join(roles, "coder.role.md")}`, "defaults: { harness: codex, model: global-model, thinking: low }"],
      "global prompt",
    );
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["defaults: { model: project-model }"], "project prompt"));

    const place = await resolvePlace(repository, { thinking: "high" }, { globalFile });

    expect(place).toMatchObject({ harness: "pi", model: "project-model", thinking: "high" });
    expect(place.definition.systemPrompt).toBe("project prompt");
  });

  test("a picked role's include chain applies base first between global and project", async () => {
    const roles = await temporaryDirectory();
    const basePath = join(roles, "base.role.md");
    const coderPath = join(roles, "coder.role.md");
    await writeText(basePath, fileText(["name: base", "tools: [read]", "defaults: { harness: pi, model: m }"]));
    await writeText(coderPath, fileText(["name: coder", "include: base.role.md", "tools: [edit]"]));
    const globalFile = await globalPlaceFile([`role: ${coderPath}`, "tools: [ls]"]);
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["tools: [grep]"]));
    const commit = git(repository, "rev-parse", "HEAD");

    const place = await resolvePlace(repository, undefined, { globalFile });

    expect(place.definition.tools).toEqual(["ls", "read", "edit", "grep"]);
    expect(place.layers).toEqual([
      { place: "global", path: globalFile },
      { place: "role", path: basePath, name: "base" },
      { place: "role", path: coderPath, name: "coder" },
      { place: "project", path: join(repository, PLACE_FILE), commit },
    ]);
  });

  type RolePickCase = { picking: PlaceSource["place"][]; expected: PlaceSource["place"] };
  const rolePickCases: RolePickCase[] = [
    { picking: ["global", "project"], expected: "project" },
    { picking: ["global", "thread"], expected: "thread" },
    { picking: ["project", "thread"], expected: "thread" },
    { picking: ["global", "project", "thread"], expected: "thread" },
  ];

  test.each(rolePickCases)("of the roles picked by $picking the one of $expected applies alone", async ({ picking, expected }) => {
    const roles = await temporaryDirectory();
    const rolePath = (place: string) => join(roles, `${place}.role.md`);
    for (const place of picking) {
      const roleFields = [`name: ${place}`, "defaults: { harness: pi, model: m }"];
      await writeText(rolePath(place), fileText(roleFields, `${place} role prompt`));
    }
    const pickOf = (place: PlaceSource["place"]) => (picking.includes(place) ? [`role: ${rolePath(place)}`] : []);
    const globalFile = await globalPlaceFile(pickOf("global"));
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(pickOf("project")));
    const deviations: ThreadDeviations = picking.includes("thread") ? { role: rolePath("thread") } : {};

    const place = await resolvePlace(repository, deviations, { globalFile });

    expect(place.definition.systemPrompt).toBe(`${expected} role prompt`);
    const roleLayers = place.layers.filter((layer) => layer.place === "role");
    expect(roleLayers).toEqual([{ place: "role", path: rolePath(expected), name: expected }]);
  });

  test("a thread's harnessBlocks reach the definition for the resolved harness only", async () => {
    const { cwd, globalFile } = await plainPlace();
    const ownGuide = join(cwd, "own.md");
    const workspaceGuide = join(cwd, "PI.md");
    const codexGuide = join(cwd, "codex.md");
    for (const guide of [ownGuide, workspaceGuide, codexGuide]) await writeText(guide, "rules");
    const harnessBlocks: ThreadDeviations["harnessBlocks"] = {
      pi: { contextFiles: [ownGuide, "workspace:PI.md"], extras: { extensions: ["factory"] } },
      codex: { contextFiles: [codexGuide], extras: { profile: "other" } },
    };

    const { definition } = await resolvePlace(cwd, { harnessBlocks }, { globalFile });

    expect(definition.contextFiles).toEqual([{ path: ownGuide }, { path: workspaceGuide }]);
    expect(definition.extras).toEqual({ extensions: ["factory"] });
  });

  test.each([["../outside"], ["/etc/passwd"], [42]])("a thread's agentDirCopies entry %p is refused", async (entry) => {
    const { cwd, globalFile } = await plainPlace();
    const deviations = { harnessBlocks: { pi: { extras: { agentDirCopies: ["prune", entry] } } } };

    const error = await rejection(resolvePlace(cwd, deviations, { globalFile }));

    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ code: "invalid_input" });
  });

  test("provenance names the place of a nearest-wins value, an additive item and a hidden item", async () => {
    const globalFile = await globalPlaceFile(["defaults: { harness: pi, model: m }", "tools: [read, bash]"]);
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["hide: { tools: [bash] }"]));
    const commit = git(repository, "rev-parse", "HEAD");
    const global: PlaceSource = { place: "global", path: globalFile };
    const project: PlaceSource = { place: "project", path: join(repository, PLACE_FILE), commit };

    const place = await resolvePlace(repository, { model: "thread-model" as ModelId }, { globalFile });

    expect(place.provenance).toContainEqual({ field: "model", from: { place: "thread" } });
    expect(place.provenance).toContainEqual({ field: "tools", item: "read", from: global });
    expect(place.provenance).toContainEqual({ field: "tools", item: "bash", from: global, hiddenBy: project });
  });
});

describe("the worktree setting", () => {
  type WorktreeCase = {
    name: string;
    global?: boolean;
    role?: boolean;
    project?: boolean;
    thread?: ThreadDeviations;
    expected: boolean;
    setBy: PlaceSource["place"][];
  };
  const cases: WorktreeCase[] = [
    { name: "a project place's `false` wins over the picked role's `true`", role: true, project: false, expected: false, setBy: ["project"] },
    { name: "a picked role's `true` reaches the result when no higher layer sets it", role: true, expected: true, setBy: ["role"] },
    { name: "no layer setting it resolves to false without a provenance entry", thread: {}, expected: false, setBy: [] },
    { name: "a thread deviation wins over the files", global: false, thread: { worktree: true }, expected: true, setBy: ["thread"] },
  ];

  test.each(cases)("$name", async ({ global, role, project, thread, expected, setBy }) => {
    const globalFields = global === undefined ? [] : [`worktree: ${global}`];
    if (role !== undefined) {
      const rolePath = join(await temporaryDirectory(), "coder.role.md");
      await writeText(rolePath, fileText(["name: coder", `worktree: ${role}`, "defaults: { harness: pi, model: m }"]));
      globalFields.push(`role: ${rolePath}`);
    }
    const { globalFile } = await plainPlace(globalFields);
    const repository = await newRepository();
    if (project !== undefined) await commitFile(repository, PLACE_FILE, fileText([`worktree: ${project}`]));

    const place = await resolvePlace(repository, thread, { globalFile });

    expect(place.worktree).toBe(expected);
    const worktreeEntries = place.provenance.filter((entry) => entry.field === "worktree");
    expect(worktreeEntries.map((entry) => entry.from.place)).toEqual(setBy);
  });
});

describe("the project place", () => {
  test("an uncommitted edit of the project file changes neither the definition nor the version", async () => {
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["defaults: { harness: pi, model: m }", "tools: [read]"]));
    const before = await resolvePlace(repository, undefined, { globalFile: null });

    await writeText(join(repository, PLACE_FILE), fileText(["defaults: { harness: pi, model: edited }", "tools: [bash]"]));
    const after = await resolvePlace(repository, undefined, { globalFile: null });

    expect(after.definition).toEqual(before.definition);
    expect(after.model).toBe(before.model);
    expect(after.version).toBe(before.version);
  });

  test("a new commit of the project file on the default branch changes the version", async () => {
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["defaults: { harness: pi, model: m }"]));
    const before = await resolvePlace(repository, undefined, { globalFile: null });

    await commitFile(repository, PLACE_FILE, fileText(["defaults: { harness: pi, model: next }"]));
    const after = await resolvePlace(repository, undefined, { globalFile: null });

    expect(after.model).toBe("next" as ModelId);
    expect(after.version).not.toBe(before.version);
  });

  test("a linked worktree gives the version of its main checkout", async () => {
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["defaults: { harness: pi, model: m }"]));
    const worktree = join(await temporaryDirectory(), "worktree");
    git(repository, "worktree", "add", "--quiet", "-b", "feature", worktree);
    await writeText(join(worktree, PLACE_FILE), fileText(["defaults: { harness: pi, model: on-feature }"]));

    const inMain = await resolvePlace(repository, undefined, { globalFile: null });
    const inWorktree = await resolvePlace(worktree, undefined, { globalFile: null });

    expect(inWorktree.version).toBe(inMain.version);
    expect(inWorktree.layers).toMatchObject([{ place: "project", path: join(worktree, PLACE_FILE) }]);
  });

  test("a role picked by the project file is read as committed", async () => {
    const repository = await newRepository();
    const rolePath = join(repository, "roles", "coder.role.md");
    await commitFile(repository, "roles/coder.role.md", fileText(["name: coder", "defaults: { harness: pi, model: m }"], "committed"));
    await commitFile(repository, PLACE_FILE, fileText(["role: ../roles/coder.role.md"]));
    await writeText(rolePath, fileText(["name: coder", "defaults: { harness: pi, model: m }"], "uncommitted"));

    const place = await resolvePlace(repository, undefined, { globalFile: null });

    expect(place.definition.systemPrompt).toBe("committed");
    expect(place.layers).toContainEqual({ place: "role", path: rolePath, name: "coder" });
  });
});

describe("the config version", () => {
  test("the same deviations in another key order give the same version, changed deviations another", async () => {
    const { cwd, globalFile } = await plainPlace();
    const deviations: ThreadDeviations = { model: "x" as ModelId, tools: ["read"], hide: { tools: ["bash"], skills: ["s"] } };
    const reordered: ThreadDeviations = { hide: { skills: ["s"], tools: ["bash"] }, tools: ["read"], model: "x" as ModelId };

    const version = (thread: ThreadDeviations) => resolvePlace(cwd, thread, { globalFile }).then((place) => place.version);

    expect(await version(reordered)).toBe(await version(deviations));
    expect(await version({ ...deviations, tools: ["edit"] })).not.toBe(await version(deviations));
  });

  test("a changed global file changes the version, a changed context file's content does not", async () => {
    const { cwd, globalFile } = await plainPlace(["contextFiles: [role:guide.md]"]);
    const guide = join(dirname(globalFile), "guide.md");
    await writeText(guide, "first");
    const first = await resolvePlace(cwd, undefined, { globalFile });

    await writeText(guide, "second");
    const afterGuideEdit = await resolvePlace(cwd, undefined, { globalFile });
    await writeText(globalFile, fileText(["defaults: { harness: pi, model: other }", "contextFiles: [role:guide.md]"]));
    const afterGlobalEdit = await resolvePlace(cwd, undefined, { globalFile });

    expect(afterGuideEdit.version).toBe(first.version);
    expect(afterGlobalEdit.version).not.toBe(first.version);
  });
});

describe("the agent", () => {
  const OWN_REVIEWER: AgentRef = { id: "own:reviewer" as AgentId, version: null };
  const REVIEWER_PLACE: PlaceSource = { place: "agent", ...OWN_REVIEWER };

  /** Knows one agent and answers `layers` and `issues` for it. */
  function fakeAgentRegistry(layers: ThreadDeviations[], issues: AgentIssue[] = [], prompt = ""): AgentRegistry {
    const agent: GeneralAgent = { name: "Reviewer", description: "Reads a change", prompt, layers: {} };
    return {
      list: async () => [],
      current: async () => OWN_REVIEWER,
      resolve: async () => ({ agent, layers, issues }),
    };
  }

  const withAgent = (...registry: Parameters<typeof fakeAgentRegistry>) => ({
    agent: { ref: OWN_REVIEWER, registry: fakeAgentRegistry(...registry) },
  });

  test("wins over the project and loses to the thread, all its layers being one place", async () => {
    const globalFile = await globalPlaceFile(["defaults: { harness: pi, model: global-model }"]);
    const repository = await newRepository();
    await commitFile(
      repository,
      PLACE_FILE,
      fileText(["defaults: { model: project-model, thinking: low }", "tools: [read, bash]"], "project prompt"),
    );
    const agentLayers: ThreadDeviations[] = [
      { systemPrompt: "agent prompt" },
      { model: "agent-model" as ModelId, thinking: "high" },
      { tools: ["grep", "edit"], hide: { tools: ["*"] } },
    ];
    const deviations: ThreadDeviations = { model: "thread-model" as ModelId, hide: { tools: ["edit"] } };

    const place = await resolvePlace(repository, deviations, { globalFile, ...withAgent(agentLayers) });

    expect(place).toMatchObject({ model: "thread-model", thinking: "high", issues: [] });
    expect(place.definition).toMatchObject({ systemPrompt: "agent prompt", tools: ["grep"] });
    expect(place.layers.map((layer) => layer.place)).toEqual(["global", "project", "agent", "thread"]);
    expect(place.provenance).toContainEqual({ field: "systemPrompt", from: REVIEWER_PLACE });
    expect(place.provenance).toContainEqual({
      field: "tools",
      item: "read",
      from: expect.objectContaining({ place: "project" }),
      hiddenBy: REVIEWER_PLACE,
    });
  });

  const listing: ThreadDeviations = { tools: ["grep", "read"], skills: ["/agent/review"] };
  const hiding: ThreadDeviations = { tools: ["edit"], hide: { tools: ["*", "grep"], skills: ["*"] } };
  const layerOrders: { order: string; agentLayers: ThreadDeviations[] }[] = [
    { order: "below", agentLayers: [hiding, listing] },
    { order: "above", agentLayers: [listing, hiding] },
  ];
  test.each(layerOrders)("a hiding layer $order another of the same agent removes only what lower places brought", async ({ agentLayers }) => {
    const { cwd, globalFile } = await plainPlace(["tools: [read, bash]"]);

    const place = await resolvePlace(cwd, undefined, { globalFile, ...withAgent(agentLayers) });

    expect(place.definition.tools.toSorted()).toEqual(["edit", "grep", "read"]);
    expect(place.definition.skills).toEqual([{ name: "review", path: "/agent/review" }]);
    const hiddenItems = place.provenance.filter((entry) => entry.hiddenBy !== undefined).map((entry) => entry.item);
    expect(hiddenItems).toEqual(["bash"]);
  });

  test("is resolved for the harness the thread runs on", async () => {
    const { cwd, globalFile } = await plainPlace();
    const registry = fakeAgentRegistry([]);
    const askedHarnesses: string[] = [];
    const resolve: AgentRegistry["resolve"] = (ref, harness) => {
      askedHarnesses.push(harness);
      return registry.resolve(ref, harness);
    };
    const agent = { ref: OWN_REVIEWER, registry: { ...registry, resolve } };

    await resolvePlace(cwd, undefined, { globalFile, agent });
    await resolvePlace(cwd, { harness: "codex" as HarnessId }, { globalFile, agent });

    expect(askedHarnesses).toEqual(["pi", "codex"]);
  });

  test("the version changes with the agent and with the text of a prompt it names", async () => {
    const { cwd, globalFile } = await plainPlace();
    const promptFile = join(cwd, "core.md");
    await writeText(promptFile, "first");
    const version = async (prompt: string) => {
      const agent = withAgent([{ systemPrompt: prompt }, { contextFiles: [promptFile] }], [], prompt);
      return (await resolvePlace(cwd, undefined, { globalFile, ...agent })).version;
    };

    const first = await version("Look at the diff");
    expect(await version("Look at the diff")).toBe(first);
    expect(await version("Look at the tests")).not.toBe(first);
    await writeText(promptFile, "second");
    expect(await version("Look at the diff")).not.toBe(first);
  });

  test("a prompt file that is gone rejects PlaceError invalid naming the agent", async () => {
    const { cwd, globalFile } = await plainPlace();
    const agent = withAgent([{ contextFiles: [join(cwd, "gone.md")] }]);

    const error = await rejection(resolvePlace(cwd, undefined, { globalFile, ...agent }));

    expect(error).toBeInstanceOf(PlaceError);
    expect(error).toMatchObject({ code: "invalid", path: OWN_REVIEWER.id });
  });

  test("its issues are answered, with one for tools of a server the thread does not have", async () => {
    const { cwd, globalFile } = await plainPlace(["mcpServers: [{ name: linear, url: 'http://linear' }]"]);
    const missingSkill: AgentIssue = { kind: "missing", layer: "skills", name: "de-slop", text: "No skill de-slop." };
    const agent = withAgent([{ mcpTools: { linear: ["list_issues"], notion: ["search"] } }], [missingSkill]);

    const place = await resolvePlace(cwd, undefined, { globalFile, ...agent });

    expect(place.issues).toEqual([
      missingSkill,
      { kind: "unapplied", field: "tools", text: expect.stringContaining("notion") },
    ]);
    expect(place.definition.mcpServers).toEqual([{ name: "linear", url: "http://linear", tools: ["list_issues"] }]);
  });

  test("its tool limit holds for a server whose name it writes with `-` for `_`", async () => {
    const { cwd, globalFile } = await plainPlace(["mcpServers: [{ name: mail_box, url: 'http://mail' }]"]);
    const agent = withAgent([{ mcpTools: { "mail-box": ["read_mail"] } }]);

    const place = await resolvePlace(cwd, undefined, { globalFile, ...agent });

    expect(place.issues).toEqual([]);
    expect(place.definition.mcpServers).toEqual([{ name: "mail_box", url: "http://mail", tools: ["read_mail"] }]);
  });

  test("without one there are no issues and the version stays the one running threads already have", async () => {
    const globalFile = await globalPlaceFile(["role: coder.role.md", "tools: [read]"], "global prompt");
    await writeText(
      join(dirname(globalFile), "coder.role.md"),
      fileText(["name: coder", "defaults: { harness: pi, model: m }"], "role prompt"),
    );
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["tools: [bash]"], "project prompt"));

    const place = await resolvePlace(repository, { thinking: "high", hide: { tools: ["bash"] } }, { globalFile });

    expect(place).not.toHaveProperty("issues");
    expect(place.version).toBe("bc93baebe27e6517cd30e238f9de96d66639c4bfdfa7e09b871ca8537d0ebe4d" as ConfigVersion);
  });
});

describe("errors and options", () => {
  test("a picked role that is missing rejects PlaceError not_found", async () => {
    const { cwd, globalFile } = await plainPlace(["role: missing.role.md"]);
    const missingRole = join(dirname(globalFile), "missing.role.md");

    const error = await rejection(resolvePlace(cwd, undefined, { globalFile }));

    expect(error).toBeInstanceOf(PlaceError);
    expect(error).toMatchObject({ code: "not_found", path: missingRole });
  });

  test("an invalid place file rejects PlaceError invalid with its issues", async () => {
    const { cwd, globalFile } = await plainPlace(["tools: [nope]", "bogus: 1"]);

    const error = await rejection(resolvePlace(cwd, undefined, { globalFile }));

    expect(error).toBeInstanceOf(PlaceError);
    expect(error).toMatchObject({ code: "invalid", path: globalFile });
    const issueFields = (error as PlaceError).issues.map((issue) => issue.split(":")[0]);
    expect(issueFields.toSorted()).toEqual(["bogus", "tools[0]"]);
  });

  test("a global file that exists but cannot be read rejects PlaceError unreadable", async () => {
    const directoryAsGlobalFile = await temporaryDirectory();

    const error = await rejection(resolvePlace(await temporaryDirectory(), undefined, { globalFile: directoryAsGlobalFile }));

    expect(error).toBeInstanceOf(PlaceError);
    expect(error).toMatchObject({ code: "unreadable", path: directoryAsGlobalFile });
  });

  const damagedRepositories: { name: string; damage: (gitDirectory: string, commit: string) => Promise<void> }[] = [
    { name: "a malformed git config", damage: (gitDirectory) => writeText(join(gitDirectory, "config"), "[broken") },
    { name: "an empty default branch ref", damage: (gitDirectory) => writeText(join(gitDirectory, "refs/heads/main"), "") },
    {
      name: "a missing default branch commit",
      damage: (gitDirectory, commit) => rm(join(gitDirectory, "objects", commit.slice(0, 2), commit.slice(2))),
    },
  ];
  test.each(damagedRepositories)("$name rejects PlaceError unreadable instead of dropping the project place", async ({ damage }) => {
    const { globalFile } = await plainPlace();
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["tools: [read]"]));
    await damage(join(repository, ".git"), git(repository, "rev-parse", "HEAD"));

    const error = await rejection(resolvePlace(repository, undefined, { globalFile }));

    expect(error).toBeInstanceOf(PlaceError);
    expect(error).toMatchObject({ code: "unreadable", path: repository });
  });

  test("`globalFile: null` and `project: false` leave their layers out", async () => {
    const globalFile = await globalPlaceFile(["defaults: { harness: pi, model: m }"]);
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["defaults: { harness: pi, model: m }"]));

    const withoutGlobal = await resolvePlace(repository, undefined, { globalFile: null });
    const withoutProject = await resolvePlace(repository, undefined, { globalFile, project: false });

    expect(withoutGlobal.layers.map((layer) => layer.place)).toEqual(["project"]);
    expect(withoutProject.layers.map((layer) => layer.place)).toEqual(["global"]);
  });
});
