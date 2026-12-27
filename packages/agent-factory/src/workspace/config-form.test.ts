import { expect, test } from "bun:test";
import { readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../actions/namespaces.ts";
import { git } from "../base/base-test-kit.ts";
import { KEYS, parseFactoryYaml } from "../base/config.ts";
import { registeredRepos } from "../base/home.ts";
import { SETTINGS } from "../base/settings.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { changedText, readForm } from "./config-form.ts";

useCoreFixture();

/** A repository without a factory.yaml. */
function plainRepo(): string {
  const repo = makeRepo();
  git(repo, "rm", "-q", "factory.yaml");
  git(repo, "commit", "-qm", "chore: no factory");
  return repo;
}

const committedFile = (repo: string, branch = "main") => git(repo, "show", `${branch}:factory.yaml`);

test("the form holds every key of factory.yaml and every setting of a repository", async () => {
  const { fields } = await callAction("config.form", { repo: plainRepo() });
  const keys = new Set(fields.map(({ path }) => path[0]));
  const settings = new Set(fields.filter(({ path }) => path[0] === "settings").map(({ path }) => path[1]));
  expect([...keys].sort()).toEqual(Object.keys(KEYS).sort());
  expect([...settings].sort()).toEqual(Object.keys(SETTINGS).filter((key) => SETTINGS[key]!.scopes.includes("repo")).sort());
});

test("saving commits factory.yaml alone, registers the repository and leaves staged and unstaged work as it is", async () => {
  const repo = plainRepo();
  writeFileSync(join(repo, "staged.txt"), "staged\n");
  git(repo, "add", "staged.txt");
  writeFileSync(join(repo, "loose.txt"), "loose\n");
  const form = await callAction("config.form", { repo });
  expect(form).toMatchObject({ exists: false, branch: "main", blocked: null, hasUncommitted: false });

  const saved = await callAction("config.save", { repo, text: form.text, changes: [{ path: ["push"], value: false }, { path: ["gates"], value: [["npm", "run", "lint"]] }] });

  expect(git(repo, "rev-parse", "main")).toBe(saved.commit);
  expect(git(repo, "show", "--name-only", "--format=", "main")).toBe("factory.yaml");
  expect(git(repo, "status", "--porcelain").split("\n").map((line) => line.trim()).sort()).toEqual(["?? loose.txt", "A  staged.txt"]);
  expect(readFileSync(join(repo, "factory.yaml"), "utf8").trim()).toBe(committedFile(repo).trim());
  expect(await registeredRepos()).toContain(repo);
  expect(await callAction("config.form", { repo })).toMatchObject({ exists: true, values: { push: false, gates: [["npm", "run", "lint"]] } });
});

test("with another branch checked out only the default branch changes", async () => {
  const repo = plainRepo();
  git(repo, "switch", "-qc", "feature");
  const head = git(repo, "rev-parse", "HEAD");
  const { text } = await callAction("config.form", { repo });

  await callAction("config.save", { repo, text, changes: [] });

  expect(committedFile(repo)).toContain("gates:");
  expect(git(repo, "rev-parse", "HEAD")).toBe(head);
  expect(git(repo, "status", "--porcelain")).toBe("");
  // The factory board asks this whether the repository is set up
  expect(await callAction("config.get", { repo })).toMatchObject({ exists: true, text: `${committedFile(repo)}\n` });
});

test("a default branch checked out in another worktree is not moved", async () => {
  const repo = plainRepo();
  git(repo, "switch", "-qc", "feature");
  git(repo, "worktree", "add", "-q", `${repo}-main`, "main");
  const { text, blocked } = await callAction("config.form", { repo });
  expect(blocked).toContain(`${repo}-main`);
  expect(await callAction("config.save", { repo, text, changes: [] }).catch((error) => error)).toMatchObject({ code: "refused" });
});

test("a wrong value names its field and commits nothing", async () => {
  const repo = plainRepo();
  const { text } = await callAction("config.form", { repo });
  const tip = git(repo, "rev-parse", "main");
  const fieldOf = async (change: object) => (await callAction("config.save", { repo, text, changes: [change] } as never).catch((error) => error)).detail?.field;

  expect(await fieldOf({ path: ["merge_batch"], value: 0 })).toBe("merge_batch");
  expect(await fieldOf({ path: ["settings", "models", "big"], value: "no-slash" })).toBe("settings.models.big");
  expect(await fieldOf({ path: ["hooks", "after_create"], value: [[]] })).toBe("hooks.after_create");
  expect(await fieldOf({ path: ["preview"], yaml: "a: [" })).toBe("preview");
  expect(git(repo, "rev-parse", "main")).toBe(tip);
});

test("a file changed since the form was opened is not overwritten", async () => {
  const repo = makeRepo();
  const { text } = await callAction("config.form", { repo });
  writeFileSync(join(repo, "factory.yaml"), `${text}\n# mine\n`);
  expect((await callAction("config.form", { repo })).hasUncommitted).toBe(true);
  expect(await callAction("config.save", { repo, text, changes: [] }).catch((error) => error)).toMatchObject({ code: "refused" });
  expect(readFileSync(join(repo, "factory.yaml"), "utf8")).toContain("# mine");
});

test("the draft suggests what the checkout shows, and no push while local commits were never pushed", async () => {
  const repo = plainRepo();
  writeFileSync(join(repo, "package.json"), JSON.stringify({ scripts: { lint: "x", test: "y" } }));
  writeFileSync(join(repo, "package-lock.json"), "{}");
  git(repo, "branch", "upstream", "main");
  git(repo, "branch", "-q", "--set-upstream-to=upstream", "main");
  git(repo, "commit", "-q", "--allow-empty", "-m", "chore: local only");

  const { values, unpushed } = await callAction("config.form", { repo });

  expect(unpushed).toBe(1);
  expect(values).toMatchObject({ push: false, hooks: { after_create: [["npm", "ci"]] }, gates: [["npm", "run", "lint"]], merge_gates: [["npm", "run", "lint"], ["npm", "run", "test"]] });
});

test("a change keeps comments, order and unknown keys; a removed key takes its emptied section along", () => {
  const text = "# top\nfuture: 1\n# quick\ngates:\n  - [a, b]\nsettings:\n  # why\n  maxRounds: 3\n";
  expect(changedText(text, [{ path: ["push"], value: false }])).toBe(`${text}push: false\n`);
  const removed = changedText(text, [{ path: ["settings", "maxRounds"], value: null }]);
  expect(removed).not.toContain("settings");
  expect(removed).toContain("# quick\ngates:");
});

const ANCHORED = `settings:
  models:
    # used below
    cheap: &cheap a/b
preview:
  # why

  env:
    MODEL: *cheap
    TEXT: "${"long words ".repeat(30)}"
  # last
push: true
`;

test("a section that uses an anchor from elsewhere is shown as written and saved back unchanged", async () => {
  const repo = plainRepo();
  writeFileSync(join(repo, "factory.yaml"), ANCHORED);
  const { sections } = await readForm(repo);
  expect(sections.preview).toStartWith("# why\n\nenv:\n  MODEL: *cheap\n");
  expect(changedText(ANCHORED, [{ path: ["push"], value: true }])).toBe(ANCHORED);
  const saved = changedText(ANCHORED, [{ path: ["preview"], yaml: sections.preview! }]);
  expect(saved).toContain("# why");
  expect(saved).toContain("# last");
  expect(Bun.YAML.parse(saved)).toEqual(Bun.YAML.parse(ANCHORED));
});

test("a changed value keeps its anchor, and an alias that lost its anchor names its field", () => {
  const changed = changedText(ANCHORED, [{ path: ["settings", "models", "cheap"], value: "c/d" }]);
  expect(changed).toBe(ANCHORED.replace("a/b", "c/d"));
  const remove = () => changedText(ANCHORED, [{ path: ["settings", "models", "cheap"], value: null }]);
  expect(remove).toThrow(expect.objectContaining({ code: "invalid", detail: { field: "preview" } }));
});

test("this repository's own factory.yaml opens and changes only where it is edited", () => {
  const text = readFileSync(join(import.meta.dir, "../../../../factory.yaml"), "utf8");
  expect(changedText(text, [{ path: ["changelog"], value: false }])).toBe(text.replace("\nchangelog: true\n", "\nchangelog: false\n"));
});

test("removing the first key keeps the file's header", () => {
  expect(changedText("# header\npush: true\ngates: []\n", [{ path: ["push"], value: null }])).toBe("# header\n\ngates: []\n");
});

test("a save repeated after a locked index leaves nothing staged", async () => {
  const repo = plainRepo();
  const { text } = await callAction("config.form", { repo });
  const lock = join(repo, ".git", "index.lock");
  writeFileSync(lock, "");
  expect(await callAction("config.save", { repo, text, changes: [] }).then(() => "saved", () => "failed")).toBe("failed");
  rmSync(lock);
  await callAction("config.save", { repo, text, changes: [] });
  expect(git(repo, "status", "--porcelain")).toBe("");
});

test("a replaced list keeps the anchor another key uses", () => {
  const text = "gates: &checks\n  - [npm, run, lint]\nmerge_gates: *checks\n";
  const changed = changedText(text, [{ path: ["gates"], value: [["npm", "run", "types"]] }]);
  expect(Bun.YAML.parse(changed)).toEqual({ gates: [["npm", "run", "types"]], merge_gates: [["npm", "run", "types"]] });
});

test("a comment above the next key stays there", async () => {
  const text = "preview:\n  a: 1\n  # tail\n\n# next\ngates: []\nsettings:\n  models:\n    big: a/b\n    # own\n  # rounds\n  maxRounds: 3\n";
  expect(changedText(text, [])).toBe(text);
  const repo = plainRepo();
  writeFileSync(join(repo, "factory.yaml"), text);
  const { sections } = await readForm(repo);
  expect(sections.preview).toBe("a: 1\n# tail\n");
  expect(changedText(text, [{ path: ["preview"], yaml: sections.preview! }])).toBe(text);
  expect(changedText(text, [{ path: ["preview"], value: null }]).trimStart()).toStartWith("# next\ngates: []\n");
});

test("a draft without tests lands on its quick checks", async () => {
  const repo = plainRepo();
  writeFileSync(join(repo, "package.json"), JSON.stringify({ scripts: { lint: "x" } }));
  const { text } = await callAction("config.form", { repo });
  await callAction("config.save", { repo, text, changes: [] });
  const config = parseFactoryYaml(committedFile(repo));
  expect(config.gates).toEqual([["npm", "run", "lint"]]);
  expect(config.merge_gates).toEqual(config.gates);
  for (const note of ["# merge_gates: once per wave", "# gates_at_task_merge: true", "npx vitest related"]) expect(text).toContain(note);
});

test("a file deleted only in the checkout shows and keeps the committed settings", async () => {
  const repo = plainRepo();
  const { text } = await callAction("config.form", { repo });
  await callAction("config.save", { repo, text, changes: [{ path: ["push"], value: false }] });
  const committed = committedFile(repo);
  rmSync(join(repo, "factory.yaml"));

  const form = await callAction("config.form", { repo });
  expect(form).toMatchObject({ exists: true, values: { push: false } });
  await callAction("config.save", { repo, text: form.text, changes: [] });
  expect(committedFile(repo)).toBe(committed);
  expect(git(repo, "status", "--porcelain")).toBe("");
});

test("a submodule is refused and its superproject left alone", async () => {
  const inner = plainRepo();
  const outer = plainRepo();
  git(outer, "-c", "protocol.file.allow=always", "submodule", "add", "-q", inner, "inner");
  git(outer, "commit", "-qm", "chore: submodule");
  git(outer, "switch", "-qc", "feature");
  const tip = git(outer, "rev-parse", "main");
  const repo = join(outer, "inner");
  expect(await callAction("config.form", { repo }).catch((error) => error)).toMatchObject({ code: "refused" });
  expect(await callAction("config.save", { repo, text: "", changes: [] }).catch((error) => error)).toMatchObject({ code: "refused" });
  expect(git(outer, "rev-parse", "main")).toBe(tip);
});

test("a save waits for a landing that holds the merge lock", async () => {
  const repo = plainRepo();
  const { text } = await callAction("config.form", { repo });
  const tip = git(repo, "rev-parse", "main");
  const holder = Bun.spawn(["flock", join(repo, ".git", "factory-merge.lock"), "sh", "-c", "echo held; sleep 2"], { stdout: "pipe" });
  await holder.stdout.getReader().read();
  const save = callAction("config.save", { repo, text, changes: [] });
  await Bun.sleep(1000);
  expect(git(repo, "rev-parse", "main")).toBe(tip);
  const { commit } = await save;
  expect(git(repo, "rev-parse", "main")).toBe(commit);
  expect(git(repo, "status", "--porcelain")).toBe("");
});
