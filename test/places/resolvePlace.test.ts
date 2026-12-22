// Tests `resolvePlace` (contract `places`) end to end on temp dirs and temp git repositories: which layers apply, how
// they merge, what the config version follows and which errors surface. `globalFile` is always given, so the owner's
// real global place file is never read; every git command of the tests gives its identity and ignores global config.
import { afterAll, describe, expect, test } from "bun:test";
import { mkdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import { PlaceError, resolvePlace, type ModelId, type PlaceSource, type ThreadDeviations } from "../../src/index";
import {
  git,
  removeTemporaryDirectories,
  temporaryDirectory as createTemporaryDirectory,
  writeText,
} from "../support/gitRepository";

const PLACE_FILE = ".agents/place.md";

afterAll(removeTemporaryDirectories);

const temporaryDirectory = () => createTemporaryDirectory("resolve-place");

/** A place or role file: `frontmatter` lines as written, then the body. */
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

/** A global place file in a fresh temp dir outside any repository; answers its path. */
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

  test("additive lists keep every place's items except one a higher place hides", async () => {
    const globalFile = await globalPlaceFile(["defaults: { harness: pi, model: m }", "tools: [read, bash]"]);
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["tools: [edit]", "hide: { tools: [bash] }"]));

    const place = await resolvePlace(repository, { tools: ["grep"] }, { globalFile });

    expect(place.definition.tools).toEqual(["read", "edit", "grep"]);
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
  test("a project place's `worktree: false` wins over the picked role's `worktree: true`", async () => {
    const roles = await temporaryDirectory();
    const coderPath = join(roles, "coder.role.md");
    await writeText(coderPath, fileText(["name: coder", "worktree: true", "defaults: { harness: pi, model: m }"]));
    const globalFile = await globalPlaceFile([`role: ${coderPath}`]);
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["worktree: false"]));

    const place = await resolvePlace(repository, undefined, { globalFile });

    expect(place.worktree).toBe(false);
    const worktreeEntries = place.provenance.filter((entry) => entry.field === "worktree");
    expect(worktreeEntries.map((entry) => entry.from.place)).toEqual(["project"]);
  });

  test("a picked role's `worktree: true` reaches the result when no higher layer sets it", async () => {
    const roles = await temporaryDirectory();
    const coderPath = join(roles, "coder.role.md");
    await writeText(coderPath, fileText(["name: coder", "worktree: true", "defaults: { harness: pi, model: m }"]));
    const globalFile = await globalPlaceFile([`role: ${coderPath}`]);
    const repository = await newRepository();

    const place = await resolvePlace(repository, undefined, { globalFile });

    expect(place.worktree).toBe(true);
    const worktreeEntries = place.provenance.filter((entry) => entry.field === "worktree");
    expect(worktreeEntries.map((entry) => entry.from.place)).toEqual(["role"]);
  });

  test("no layer setting it resolves to false without a provenance entry", async () => {
    const { cwd, globalFile } = await plainPlace();

    const place = await resolvePlace(cwd, {}, { globalFile });

    expect(place.worktree).toBe(false);
    expect(place.provenance.some((entry) => entry.field === "worktree")).toBe(false);
  });

  test("a thread deviation wins over the files", async () => {
    const { cwd, globalFile } = await plainPlace(["worktree: false"]);

    const place = await resolvePlace(cwd, { worktree: true }, { globalFile });

    expect(place.worktree).toBe(true);
    expect(place.provenance).toContainEqual({ field: "worktree", from: { place: "thread" } });
  });
});

describe("the project place", () => {
  test("the place file of the nearest folder upward is the one applied", async () => {
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, fileText(["defaults: { harness: pi, model: root-model }"]));
    await commitFile(repository, `a/${PLACE_FILE}`, fileText(["defaults: { harness: pi, model: a-model }"]));
    const cwd = join(repository, "a", "b");
    await mkdir(cwd, { recursive: true });

    const place = await resolvePlace(cwd, undefined, { globalFile: null });

    expect(place.model).toBe("a-model" as ModelId);
    expect(place.layers).toMatchObject([{ place: "project", path: join(repository, "a", PLACE_FILE) }]);
  });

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

  test("a non-boolean `worktree` rejects PlaceError invalid beside the file's other issues", async () => {
    const { cwd, globalFile } = await plainPlace(["worktree: yes please", "tools: [nope]"]);

    const error = await rejection(resolvePlace(cwd, undefined, { globalFile }));

    expect(error).toBeInstanceOf(PlaceError);
    expect(error).toMatchObject({ code: "invalid", path: globalFile });
    const issueFields = (error as PlaceError).issues.map((issue) => issue.split(":")[0]);
    expect(issueFields.toSorted()).toEqual(["tools[0]", "worktree"]);
  });

  test("no layer setting a harness rejects PlaceError invalid", async () => {
    const globalFile = await globalPlaceFile(["defaults: { model: m }"]);
    const cwd = await temporaryDirectory();

    const error = await rejection(resolvePlace(cwd, undefined, { globalFile }));

    expect(error).toBeInstanceOf(PlaceError);
    expect(error).toMatchObject({ code: "invalid", path: cwd });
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
