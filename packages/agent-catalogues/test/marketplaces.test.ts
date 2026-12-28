import { afterAll, afterEach, beforeEach, expect, setSystemTime, test } from "bun:test";
import { existsSync } from "node:fs";
import { chmod, mkdir, mkdtemp, readFile, realpath, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { openLibrary, type EngineError } from "harness-bridge";
import { marketplaceCatalogues } from "../src/marketplaces";
import type { CatalogueEntry, WholeCatalogue } from "../src/types";

const TWO_HOURS_MS = 2 * 60 * 60 * 1000;
const OFFICIAL = "anthropics/claude-plugins-official";
const KNOWLEDGE_WORK = "anthropics/knowledge-work-plugins";
const SKILLS = "anthropics/skills";
const EXTERNAL = "acme/tools";
const REAL_PATH = process.env.PATH;
const REAL_GIT = Bun.which("git")!;

type Files = Record<string, string>;

let world: string;

beforeEach(async () => {
  world = await realpath(await mkdtemp(join(tmpdir(), "marketplaces-test-")));
  // The `git` first on PATH leads https://github.com/ to a local folder, so nothing leaves the machine.
  const script = `#!/bin/sh
GIT_ALLOW_PROTOCOL=file exec "${REAL_GIT}" -c "url.file://${world}/github/.insteadOf=https://github.com/" "$@"
`;
  await writeFiles(world, { "bin/git": script });
  await chmod(join(world, "bin/git"), 0o755);
  process.env.PATH = `${world}/bin:${REAL_PATH}`;
});

afterEach(async () => {
  setSystemTime();
  await rm(world, { recursive: true, force: true });
});

afterAll(() => {
  process.env.PATH = REAL_PATH;
});

async function writeFiles(folder: string, files: Files): Promise<void> {
  for (const [path, text] of Object.entries(files)) {
    await mkdir(dirname(join(folder, path)), { recursive: true });
    await writeFile(join(folder, path), text);
  }
}

function git(folder: string, ...args: string[]): string {
  const identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"];
  const env = { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" };
  const result = Bun.spawnSync([REAL_GIT, "-C", folder, ...identity, ...args], { env });
  if (result.exitCode !== 0) throw new Error(result.stderr.toString());
  return result.stdout.toString().trim();
}

/** Commits `files`, creating the repository when missing; answers the commit. */
async function commit(repository: string, files: Files): Promise<string> {
  const folder = join(world, "github", repository);
  await writeFiles(folder, files);
  if (!existsSync(join(folder, ".git"))) {
    git(folder, "init", "--quiet");
    git(folder, "config", "uploadpack.allowFilter", "true");
  }
  git(folder, "add", "--all");
  git(folder, "commit", "--quiet", "--message=change");
  return git(folder, "rev-parse", "HEAD");
}

function marketplace(...plugins: Record<string, unknown>[]): Files {
  return { ".claude-plugin/marketplace.json": JSON.stringify({ name: "test", plugins }) };
}

function skill(name: string, description = `Does ${name}`): string {
  return `---\nname: ${name}\ndescription: ${description}\n---\nSteps of ${name}.\n`;
}

function pluginFiles(folder: string, name: string): Files {
  return {
    [`${folder}/.claude-plugin/plugin.json`]: JSON.stringify({ name, description: `${name} of its own` }),
    [`${folder}/skills/${name}-skill/SKILL.md`]: skill(`${name}-skill`),
  };
}

function catalogue(kind: string, id: string, cache = "cache"): WholeCatalogue {
  const catalogues = marketplaceCatalogues({ cacheDirectory: join(world, cache) });
  return catalogues.find((candidate) => candidate.kind === kind && candidate.id === id)!;
}

const officialPlugins = () => catalogue("agent", "claude-plugins-official");

async function versionAfter(repository: string, files: Files, entry: string, kind = "agent"): Promise<string> {
  await commit(repository, files);
  setSystemTime(Date.now() + TWO_HOURS_MS);
  const id = kind === "agent" ? "claude-plugins-official" : "knowledge-work-plugins";
  return (await catalogue(kind, id).find(entry))!.origin.version;
}

function refusalOf(work: Promise<unknown>): Promise<Pick<EngineError, "code" | "message">> {
  return work.then(
    () => Promise.reject(new Error("nothing was refused")),
    (error: EngineError) => error,
  );
}

const SHA = "0123456789012345678901234567890123456789";

test("a plugin is listed with its display name, origin and location, also when it lies in another repository", async () => {
  const source = { source: "git-subdir", url: "https://github.com/Acme/Tools.git", path: "./plugins/db/", sha: SHA };
  const head = await commit(OFFICIAL, {
    ...marketplace(
      { name: "legal", displayName: "Legal", description: "Contracts", source: "./plugins/legal" },
      { name: "db", description: "Databases", source },
    ),
    ...pluginFiles("plugins/legal", "legal"),
  });

  const entries = await officialPlugins().entries();

  const origin = { catalogue: "claude-plugins-official", label: OFFICIAL, version: expect.any(String) };
  expect(entries).toEqual([
    {
      kind: "agent",
      name: "Legal",
      description: "Contracts",
      origin: { ...origin, entry: "legal", url: `https://github.com/${OFFICIAL}/tree/${head}/plugins/legal` },
      group: null,
      location: `github.com/${OFFICIAL}/plugins/legal`,
    },
    {
      kind: "agent",
      name: "db",
      description: "Databases",
      origin: { ...origin, entry: "db", url: `https://github.com/Acme/Tools/tree/${SHA}/plugins/db` },
      group: null,
      location: "github.com/acme/tools/plugins/db",
    },
  ]);
});

test("one plugin that two marketplaces list has one location", async () => {
  const url = "https://github.com/acme/tools";
  await commit(OFFICIAL, marketplace({ name: "db", source: { source: "url", url: `${url}.git`, sha: SHA } }));
  await commit(KNOWLEDGE_WORK, marketplace({ name: "data", source: { source: "git-subdir", url, path: ".", sha: SHA } }));

  const [official] = await officialPlugins().entries();
  const [knowledgeWork] = await catalogue("agent", "knowledge-work-plugins").entries();

  expect(official!.location).toBe(knowledgeWork!.location);
});

test("a repository's skills are listed with the plugin they lie in, those of other repositories are not", async () => {
  await commit(KNOWLEDGE_WORK, {
    ...marketplace(
      { name: "legal", source: "./legal" },
      { name: "db", source: { source: "url", url: "https://github.com/acme/tools", sha: SHA } },
    ),
    "legal/skills/review/SKILL.md": skill("contract-review", "Reads contracts"),
    "legal/skills/plain/SKILL.md": "No frontmatter",
    "unlisted/SKILL.md": skill("unlisted"),
  });

  const entries = await catalogue("skill", "knowledge-work-plugins").entries();

  const listed = entries.map(({ name, description, group, origin, location }) => {
    return { name, description, group, entry: origin.entry, location };
  });
  const location = `github.com/${KNOWLEDGE_WORK}/legal/skills`;
  expect(listed).toEqual([
    { name: "plain", description: "", group: "legal", entry: "legal/skills/plain", location: `${location}/plain` },
    {
      name: "contract-review",
      description: "Reads contracts",
      group: "legal",
      entry: "legal/skills/review",
      location: `${location}/review`,
    },
  ]);
});

test("plugins that share the repository as their source are told apart by the skills they name", async () => {
  await commit(SKILLS, {
    ...marketplace(
      { name: "documents", source: "./", strict: false, skills: ["./skills/pdf", "./skills/docx"] },
      { name: "examples", source: "./", strict: false, skills: ["./skills/art"] },
    ),
    "skills/pdf/SKILL.md": skill("pdf"),
    "skills/docx/SKILL.md": skill("docx"),
    "skills/art/SKILL.md": skill("art"),
    "template/SKILL.md": skill("template"),
  });

  const entries = await catalogue("skill", "anthropic-skills").entries();

  const groups = Object.fromEntries(entries.map(({ name, group }) => [name, group]));
  expect(groups).toEqual({ pdf: "documents", docx: "documents", art: "examples" });
});

test("what can never work here is not listed, and loading it says why", async () => {
  await commit(OFFICIAL, {
    ...marketplace(
      { name: "clangd", source: "./clangd", strict: false, lspServers: { clangd: { command: "clangd" } } },
      { name: "xcode", source: { source: "command", command: "xcrun plugin path" } },
      { name: "legal", source: "./legal" },
    ),
    "clangd/README.md": "A language server",
    ...pluginFiles("legal", "legal"),
  });
  const plugins = officialPlugins();

  expect((await plugins.entries()).map(({ name }) => name)).toEqual(["legal"]);
  expect(await plugins.find("clangd")).toBeNull();
  for (const entry of ["clangd", "xcode"]) {
    expect(await refusalOf(plugins.load(entry))).toMatchObject({
      code: "invalid_input",
      message: expect.stringContaining(entry),
    });
  }
  expect(await refusalOf(plugins.load("unknown"))).toMatchObject({ code: "not_found" });
});

test("a plugin's version changes with its folder and its manifest in the marketplace file, and with nothing else", async () => {
  const legal = { name: "legal", description: "Contracts", source: "./legal" };
  const first = await versionAfter(OFFICIAL, { ...marketplace(legal), ...pluginFiles("legal", "legal") }, "legal");

  const elsewhere = { ...marketplace({ ...legal, category: "law" }, { name: "other", source: "./other" }), README: "New" };
  expect(await versionAfter(OFFICIAL, { ...elsewhere, ...pluginFiles("other", "other") }, "legal")).toBe(first);

  const afterFolder = await versionAfter(OFFICIAL, { "legal/skills/legal-skill/notes.md": "New" }, "legal");
  expect(afterFolder).not.toBe(first);

  const changedManifest = marketplace({ ...legal, description: "Contracts and more" });
  expect(await versionAfter(OFFICIAL, changedManifest, "legal")).not.toBe(afterFolder);
});

test("a skill's version changes with its folder only", async () => {
  const files = { ...marketplace({ name: "legal", source: "./legal" }), ...pluginFiles("legal", "legal") };
  const entry = "legal/skills/legal-skill";
  const first = await versionAfter(KNOWLEDGE_WORK, files, entry, "skill");

  expect(await versionAfter(KNOWLEDGE_WORK, { "legal/README.md": "New" }, entry, "skill")).toBe(first);
  expect(await versionAfter(KNOWLEDGE_WORK, { [`${entry}/notes.md`]: "New" }, entry, "skill")).not.toBe(first);
});

test("a plugin of the marketplace's repository installs into the library, until release deletes the download", async () => {
  await commit(OFFICIAL, { ...marketplace({ name: "legal", source: "./legal" }), ...pluginFiles("legal", "legal") });
  const library = openLibrary({ directory: join(world, "library") });

  const loaded = await officialPlugins().load("legal");
  const item = await library.install(loaded.content, loaded.origin);

  expect(item).toMatchObject({ kind: "agent", name: "legal", contains: { skills: ["legal-skill"] }, unapplied: [] });
  const { path } = loaded.content as { path: string };
  expect(existsSync(path)).toBe(true);
  await loaded.release();
  expect(existsSync(path)).toBe(false);
});

test("a skill installs into the library, called like its folder when it has no name", async () => {
  await commit(KNOWLEDGE_WORK, {
    ...marketplace({ name: "legal", source: "./legal" }),
    "legal/skills/review/SKILL.md": "---\ndescription: Reads contracts\n---\nRead it.",
  });
  const library = openLibrary({ directory: join(world, "library") });

  const loaded = await catalogue("skill", "knowledge-work-plugins").load("legal/skills/review");
  const item = await library.install(loaded.content, loaded.origin);
  await loaded.release();

  expect(item).toMatchObject({ kind: "skill", name: "review", description: "Reads contracts" });
});

test("a plugin in another repository comes at its commit, with the marketplace entry as its only manifest", async () => {
  const sha = await commit(EXTERNAL, {
    "pack/queries/SKILL.md": skill("queries"),
    "pack/queries/notes.md": "pinned",
    "elsewhere.md": "not part of it",
  });
  await commit(EXTERNAL, { "pack/queries/notes.md": "later" });
  const source = { source: "git-subdir", url: `https://github.com/${EXTERNAL}.git`, path: "pack", ref: "main", sha };
  await commit(
    OFFICIAL,
    marketplace({ name: "db", description: "Databases", category: "data", source, strict: false, skills: ["./queries"] }),
  );
  const library = openLibrary({ directory: join(world, "library") });

  const loaded = await officialPlugins().load("db");
  const item = await library.install(loaded.content, loaded.origin);

  expect(item).toMatchObject({ name: "db", description: "Databases", contains: { skills: ["queries"] }, unapplied: [] });
  const { path } = loaded.content as { path: string };
  expect(await readFile(join(path, "queries/notes.md"), "utf8")).toBe("pinned");
  await loaded.release();
});

test("what a marketplace entry names is added to what the plugin's own manifest names", async () => {
  const manifest = JSON.stringify({ name: "legal", description: "Law", skills: ["./own"] });
  await commit(OFFICIAL, {
    ...marketplace({ name: "legal", source: "./legal", skills: "./added" }),
    "legal/.claude-plugin/plugin.json": manifest,
    "legal/own/SKILL.md": skill("own"),
    "legal/added/SKILL.md": skill("added"),
  });

  const loaded = await officialPlugins().load("legal");
  const item = await openLibrary({ directory: join(world, "library") }).preview(loaded.content, loaded.origin);
  await loaded.release();

  expect(item.contains.skills.sort()).toEqual(["added", "own"]);
});

const REFUSED_SOURCES: [string, unknown][] = [
  ["a path that leaves the repository", "./../../secrets"],
  ["an absolute path", "/etc"],
  ["a folder the repository does not have", "./missing"],
  ["a path that leaves another repository", { source: "git-subdir", url: "https://github.com/a/b", path: "x/../..", sha: SHA }],
  ["an address without encryption", { source: "url", url: "http://github.com/a/b.git", sha: SHA }],
  ["a file address", { source: "url", url: "file:///etc", sha: SHA }],
  ["an ssh address", { source: "url", url: "git@github.com:a/b.git", sha: SHA }],
  ["an address that runs a program", { source: "url", url: "ext::sh -c id", sha: SHA }],
  ["an address git takes as an option", { source: "url", url: "--upload-pack=id", sha: SHA }],
  ["a commit git takes as an option", { source: "url", url: "https://github.com/a/b.git", sha: "--upload-pack=id" }],
];

test.each(REFUSED_SOURCES)("%s is refused", async (_case, source) => {
  await commit(OFFICIAL, marketplace({ name: "bad", source, skills: ["./x"] }));
  const plugins = officialPlugins();

  expect(await plugins.entries()).toEqual([]);
  expect(await refusalOf(plugins.load("bad"))).toMatchObject({ code: "invalid_input" });
});

test("a link that leaves the plugin refuses it and leaves no download, one that stays inside is delivered", async () => {
  const repository = join(world, "github", OFFICIAL);
  await writeFiles(repository, { ...pluginFiles("bad", "bad"), ...pluginFiles("good", "good"), "secret.md": "secret" });
  await symlink("../secret.md", join(repository, "bad/notes.md"));
  await symlink("skills/good-skill/SKILL.md", join(repository, "good/notes.md"));
  await commit(OFFICIAL, marketplace({ name: "bad", source: "./bad" }, { name: "good", source: "./good" }));
  const downloads = join(world, "downloads");
  await mkdir(downloads);
  const realTemporaryDirectory = process.env.TMPDIR;
  process.env.TMPDIR = downloads;
  try {
    const plugins = officialPlugins();
    expect(await refusalOf(plugins.load("bad"))).toMatchObject({
      code: "invalid_input",
      message: expect.stringContaining("notes.md"),
    });
    expect([...new Bun.Glob("*").scanSync({ cwd: downloads, onlyFiles: false })]).toEqual([]);

    const loaded = await plugins.load("good");
    const { path } = loaded.content as { path: string };
    expect(await readFile(join(path, "notes.md"), "utf8")).toBe(skill("good-skill"));
    expect(basename(path)).toBe("good");
  } finally {
    if (realTemporaryDirectory === undefined) delete process.env.TMPDIR;
    else process.env.TMPDIR = realTemporaryDirectory;
  }
});

test("a source that was read before answers from its copy when it is unreachable, and loads from it", async () => {
  await commit(OFFICIAL, { ...marketplace({ name: "legal", source: "./legal" }), ...pluginFiles("legal", "legal") });
  const before: CatalogueEntry[] = await officialPlugins().entries();
  await rename(join(world, "github"), join(world, "gone"));
  setSystemTime(Date.now() + TWO_HOURS_MS);

  const plugins = officialPlugins();

  expect(await plugins.entries()).toEqual(before);
  await (await plugins.load("legal")).release();
});

test("a source that was never read rejects as unavailable, and answers once it is back", async () => {
  const plugins = officialPlugins();
  expect(await refusalOf(plugins.entries())).toMatchObject({ code: "unavailable" });

  await commit(OFFICIAL, { ...marketplace({ name: "legal", source: "./legal" }), ...pluginFiles("legal", "legal") });
  expect(await plugins.entries()).toHaveLength(1);
});

test("a source is asked again only after an hour", async () => {
  await commit(OFFICIAL, { ...marketplace({ name: "legal", source: "./legal" }), ...pluginFiles("legal", "legal") });
  const plugins = officialPlugins();
  expect(await plugins.entries()).toHaveLength(1);
  await commit(OFFICIAL, {
    ...marketplace({ name: "legal", source: "./legal" }, { name: "sales", source: "./sales" }),
    ...pluginFiles("sales", "sales"),
  });

  expect(await plugins.entries()).toHaveLength(1);
  setSystemTime(Date.now() + TWO_HOURS_MS);
  expect(await plugins.entries()).toHaveLength(2);
});

test("an old copy that is used again survives a clean-up that runs before its state is written", async () => {
  const head = await commit(OFFICIAL, marketplace({ name: "legal", source: "./legal" }));
  await officialPlugins().entries();
  setSystemTime(Date.now() + TWO_HOURS_MS);
  await officialPlugins().entries();
  const cache = join(world, "cache/claude-plugins-official");
  // Without the state the other reader does not know that the copy is in use.
  await rm(join(cache, "state.json"));
  await commit(OFFICIAL, marketplace({ name: "sales", source: "./sales" }));

  await officialPlugins().entries();

  expect(existsSync(join(cache, head))).toBe(true);
});

test("several users of one cache directory read a source for the first time at once", async () => {
  await commit(OFFICIAL, { ...marketplace({ name: "legal", source: "./legal" }), ...pluginFiles("legal", "legal") });

  const users = Array.from({ length: 5 }, officialPlugins);
  const downloads = await Promise.all(users.map((plugins) => plugins.load("legal")));

  expect(new Set(downloads.map(({ origin }) => origin.version)).size).toBe(1);
  await Promise.all(downloads.map(({ release }) => release()));
});
