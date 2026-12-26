// `openLibrary` through the package entry, on a folder of its own per test and with a small agent format of its own:
// a folder with `agent.json` (the agent, the names of its skill folders below `skills/`, its connectors).
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  openLibrary,
  type AgentFormat,
  type Connector,
  type GeneralAgent,
  type InstallContent,
  type Library,
  type LibraryOrigin,
} from "../../src/index";

type Bundle = { agent?: Partial<GeneralAgent>; skills?: string[]; connectors?: Connector[] };

const PACKAGE_ENTRY = join(import.meta.dir, "../../src/index.ts");

const bundleFormat: AgentFormat = {
  id: "test-bundle",
  async read(path) {
    const file = join(path, "agent.json");
    if (!existsSync(file)) return null;
    const { agent, skills, connectors } = JSON.parse(await readFile(file, "utf8"));
    const skillFolders = skills.map((name: string) => ({ name, path: join(path, "skills", name) }));
    return { agent, skills: skillFolders, connectors, unapplied: [{ field: "color", text: "Has no effect." }] };
  },
};

let root: string;
let directory: string;
let library: Library;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "library-"));
  directory = join(root, "library");
  library = openLibrary({ directory, formats: [bundleFormat] });
});

afterEach(() => rm(root, { recursive: true, force: true }));

function origin(entry: string, version = "1"): LibraryOrigin {
  return { catalogue: "tests", entry, version, label: "tests/repo", url: null };
}

function connector(name: string, url = "https://mcp.example.com", change: Partial<Connector> = {}): Connector {
  return { name, label: name, description: "", connection: { type: "http", url }, signIn: { type: "none" }, ...change };
}

async function skillFolder(name: string, text = "text"): Promise<string> {
  const path = join(await mkdtemp(join(root, "download-")), name);
  await writeSkill(path, name, text);
  return path;
}

async function writeSkill(path: string, name: string, text: string): Promise<void> {
  await mkdir(path, { recursive: true });
  await writeFile(join(path, "SKILL.md"), `---\nname: ${name}\ndescription: Does ${name}\n---\n${text}\n`);
}

/** An agent that names everything it brings. */
async function bundle({ agent, skills = [], connectors = [] }: Bundle): Promise<InstallContent> {
  const path = await mkdtemp(join(root, "download-"));
  const namesOf = (named: { name: string }[]) => named.map(({ name }) => ({ name }));
  const layers = { skills: skills.map((name) => ({ name })), connectors: namesOf(connectors), ...agent?.layers };
  const written = { name: "Reviewer", description: "Reviews", prompt: "Review it.", ...agent, layers };
  await Promise.all(skills.map((name) => writeSkill(join(path, "skills", name), name, "bundled")));
  await writeFile(join(path, "agent.json"), JSON.stringify({ agent: written, skills, connectors }));
  return { kind: "agent", path };
}

async function filesBelow(path: string): Promise<string[]> {
  return (await readdir(path, { recursive: true })).sort();
}

/** The one listed agent. */
async function listedAgent() {
  const agents = await library.listAgents();
  expect(agents).toHaveLength(1);
  return agents[0]!;
}

async function connectorNames(): Promise<string[]> {
  return (await library.listConnectors()).map(({ name }) => name).sort();
}

describe("a ref to a version", () => {
  const next = { skills: ["testing"], connectors: [connector("tracker")], agent: { prompt: "New prompt." } };

  test.each([
    ["an update", async (_: string) => library.install(await bundle(next), origin("pr", "2")), ["tracker"]],
    ["a removal", (id: string) => library.remove(id), []],
  ])("still reads everything after %s, while the lists show only the current", async (_, change, listed) => {
    const content = await bundle({ skills: ["checks"], connectors: [connector("notion")] });
    const item = await library.install(content, origin("pr"));
    if (content.kind === "agent") await rm(content.path, { recursive: true });
    const { ref, agent } = await listedAgent();
    const [skillRef] = agent.layers.skills!;
    const [connectorRef] = agent.layers.connectors!;
    const skill = await library.findSkill(skillRef!);

    await change(item.id);

    expect((await library.readAgent(ref))?.agent).toEqual(agent);
    expect(await library.findSkill(skillRef!)).toEqual(skill);
    expect(await readFile(join(skill!.path, "SKILL.md"), "utf8")).toContain("bundled");
    expect(await library.findConnector(connectorRef!)).toEqual(connector("notion"));

    expect(await library.findSkill({ name: "checks" })).toBeNull();
    expect(await library.findConnector({ name: "notion" })).toBeNull();
    expect(await connectorNames()).toEqual(listed);
    expect((await library.listAgents()).map((entry) => entry.agent.prompt)).toEqual(listed.map(() => "New prompt."));
  });
});

test("an update keeps id, name and agent; the same version again changes nothing", async () => {
  const first = await library.install(await bundle({}), origin("pr"));
  const { ref } = await listedAgent();
  expect(await library.install(await bundle({ agent: { prompt: "Other" } }), origin("pr"))).toEqual(first);
  expect((await listedAgent()).ref).toEqual(ref);

  const updated = await library.install(await bundle({ agent: { name: "Renamed" } }), origin("pr", "2"));
  expect(updated).toEqual({ ...first, origin: origin("pr", "2") });
  expect((await listedAgent()).ref.version).not.toBe(ref.version);
});

test("an item removed and installed again is the same agent", async () => {
  const first = await library.install(await bundle({}), origin("pr"));
  await library.remove(first.id);
  expect(await library.list()).toEqual([]);
  expect(await library.install(await bundle({}), origin("pr"))).toEqual(first);
  await expect(library.remove("unknown")).rejects.toMatchObject({ code: "not_found" });
});

describe("a failed install leaves lists and folder as they were", () => {
  test.each<[string, () => Promise<InstallContent> | InstallContent, string]>([
    ["a path no format reads", async () => ({ kind: "agent", path: await skillFolder("x") }), "invalid_input"],
    ["an agent without prompt", () => bundle({ agent: { prompt: "" } }), "invalid_input"],
    ["a refused connector in a bundle", () => bundle({ connectors: [connector("a b")] }), "invalid_input"],
    ["a folder without SKILL.md", async () => ({ kind: "skill", path: await mkdtemp(join(root, "empty-")) }), "invalid_input"],
    ["a missing path", () => ({ kind: "skill", path: join(root, "nowhere") }), "not_found"],
  ])("%s", async (_, contentOf, code) => {
    await library.install({ kind: "skill", path: await skillFolder("checks") }, origin("checks"));
    const content = await contentOf();
    const before = { items: await library.list(), files: await filesBelow(directory) };

    await expect(library.install(content, origin("broken"))).rejects.toMatchObject({ code });

    expect({ items: await library.list(), files: await filesBelow(directory) }).toEqual(before);
  });
});

test("an index that cannot be parsed is unavailable and stays", async () => {
  await library.install({ kind: "connector", connector: connector("notion") }, origin("notion"));
  await writeFile(join(directory, "index.json"), "{");

  await expect(library.list()).rejects.toMatchObject({ code: "unavailable" });
  const install = library.install({ kind: "connector", connector: connector("other") }, origin("other"));
  await expect(install).rejects.toMatchObject({ code: "unavailable" });
  expect(await readFile(join(directory, "index.json"), "utf8")).toBe("{");
});

describe("names", () => {
  test("a taken skill name gets another one, which the agent names", async () => {
    await library.install({ kind: "skill", path: await skillFolder("checks", "direct") }, origin("checks"));
    const item = await library.install(await bundle({ skills: ["checks"] }), origin("pr"));

    expect(item.contains.skills).toEqual(["checks-2"]);
    const [ref] = (await listedAgent()).agent.layers.skills!;
    expect(ref!.name).toBe("checks-2");
    const skill = await library.findSkill(ref!);
    expect(await readFile(join(skill!.path, "SKILL.md"), "utf8")).toContain("bundled");
  });

  test("a connector name that differs only in - and _ is taken, also for the agent's tool list", async () => {
    await library.install({ kind: "connector", connector: connector("my-notes") }, origin("notes"));
    const notes = connector("my_notes", "https://other.example.com");
    const tools = ["read", "my_notes/search"];
    await library.install(await bundle({ connectors: [notes], agent: { layers: { tools } } }), origin("pr"));

    expect(await connectorNames()).toEqual(["my-notes", "my_notes-2"]);
    const { layers } = (await listedAgent()).agent;
    expect(layers.tools).toEqual(["read", "my_notes-2/search"]);
    expect(await library.findConnector(layers.connectors![0]!)).toEqual({ ...notes, name: "my_notes-2" });
    expect((await library.findConnector({ name: "my_notes" }))?.name).toBe("my-notes");
  });

  test("the same connection under the same name is the existing connector", async () => {
    const existing = connector("my-notes", undefined, { signIn: { type: "browser" } });
    const item = await library.install({ kind: "connector", connector: existing }, origin("notes"));
    expect(item.login).toBe("connector:my-notes");
    await library.install(await bundle({ connectors: [connector("my_notes")] }), origin("pr"));

    expect(await library.listConnectors()).toEqual([existing]);
    const [ref] = (await listedAgent()).agent.layers.connectors!;
    expect(await library.findConnector(ref!)).toEqual(existing);
  });

  test("an updated bundle keeps the names it got, also once the wished one is free", async () => {
    const direct = await library.install({ kind: "connector", connector: connector("notes") }, origin("notes"));
    const other = connector("notes", "https://other.example.com");
    await library.install(await bundle({ connectors: [other] }), origin("pr"));
    await library.remove(direct.id);
    const updated = await library.install(await bundle({ connectors: [other] }), origin("pr", "2"));
    expect(updated.contains.connectors).toEqual(["notes-2"]);
  });

  test("an updated connector shows its new definition under its old name", async () => {
    await library.install({ kind: "connector", connector: connector("notes") }, origin("notes"));
    await library.install(await bundle({ connectors: [connector("notes")] }), origin("pr"));
    const moved = connector("notes", "https://moved.example.com");
    await library.install({ kind: "connector", connector: moved }, origin("notes", "2"));

    expect(await library.listConnectors()).toEqual([moved]);
    const [ref] = (await listedAgent()).agent.layers.connectors!;
    expect(await library.findConnector(ref!)).toEqual(connector("notes"));
  });
});

test("removing a bundle keeps what another item holds", async () => {
  const shared = connector("notion");
  const own = connector("tracker", "https://tracker.example.com");
  const item = await library.install(await bundle({ skills: ["checks"], connectors: [shared, own] }), origin("pr"));
  await library.install({ kind: "connector", connector: shared }, origin("notion"));

  await library.remove(item.id);

  expect(await library.listConnectors()).toEqual([shared]);
  expect(await library.findSkill({ name: "checks" })).toBeNull();
  expect((await library.list()).map(({ name }) => name)).toEqual(["notion"]);
});

test("preview answers what install gives and writes nothing", async () => {
  const content = await bundle({ skills: ["checks"], connectors: [connector("notion")] });
  const previewed = await library.preview(content, origin("pr"));
  expect(existsSync(directory)).toBe(false);

  const { id: _, ...installed } = await library.install(content, origin("pr"));
  expect(previewed).toEqual(installed);
  expect(previewed).toMatchObject({
    name: "Reviewer",
    agent: "library:reviewer",
    contains: { skills: ["checks"], connectors: ["notion"] },
    unapplied: [{ field: "color" }],
  });
});

test("a skill on its own is read as leniently as inside a bundle", async () => {
  const path = await skillFolder("checks");
  await writeFile(join(path, "SKILL.md"), "---\ndescription: Checks: all of them\n---\ntext\n");

  const installed = await library.install({ kind: "skill", path }, origin("checks"));

  expect(installed).toMatchObject({ name: "checks", description: "Checks: all of them" });
});

test("an agent source answers unreadable for a broken index", async () => {
  await library.install(await bundle({}), origin("pr"));
  const { ref, origin: shownOrigin, issues } = await listedAgent();
  expect(shownOrigin).toBe("tests/repo");
  expect(issues).toEqual([{ kind: "unapplied", field: "color", text: "Has no effect." }]);

  await writeFile(join(directory, "index.json"), "[]");
  await expect(library.readAgent(ref)).rejects.toMatchObject({ code: "unreadable", path: ref.id });
});

test("concurrent installs of two processes are all kept and seen by a library opened before", async () => {
  const installsPerProcess = 5;
  const script = (prefix: string) => `
    import { openLibrary } from ${JSON.stringify(PACKAGE_ENTRY)};
    const library = openLibrary({ directory: ${JSON.stringify(directory)} });
    await Promise.all(Array.from({ length: ${installsPerProcess} }, (_, number) => {
      const connector = { ...${JSON.stringify(connector("x"))}, name: "${prefix}" + number };
      const origin = { ...${JSON.stringify(origin("x"))}, entry: connector.name };
      return library.install({ kind: "connector", connector }, origin);
    }));`;
  const processes = ["left", "right"].map((prefix) =>
    Bun.spawn(["bun", "-e", script(prefix)], { stdout: "inherit", stderr: "inherit" }),
  );
  expect(await Promise.all(processes.map(({ exited }) => exited))).toEqual([0, 0]);
  expect(await library.list()).toHaveLength(2 * installsPerProcess);
});
