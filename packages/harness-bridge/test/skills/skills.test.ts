import { afterAll, beforeAll, expect, test } from "bun:test";
import { join } from "node:path";
import { listSkills, readSkill } from "../../src/index";
import { removeTemporaryDirectories, temporaryDirectory, writeText } from "../support/gitRepository";

let library: string;

beforeAll(async () => {
  library = await temporaryDirectory("skills");
  const files: Record<string, string> = {
    "review/SKILL.md": "---\ndisable-model-invocation: true\nname: review\ndescription: >-\n  Reviews a\n  change.\n---\n\n# Review\n\nRead `guide.md`.\n",
    "review/guide.md": "guide",
    "taste-v1/SKILL.md": "---\nname: taste\ndescription: Good looks\n---\nBe tasteful.",
    "z-copy/SKILL.md": "---\nname: taste\n---\nA second one of that name.",
    "broken/SKILL.md": "---\nname: [unclosed\n---\nStill usable.",
    "plain/SKILL.md": "No frontmatter.",
    "no-skill/README.md": "nothing to call",
    "unreadable/SKILL.md/file.md": "its SKILL.md is a folder",
    "notes.md": "a loose file",
  };
  for (const [path, text] of Object.entries(files)) await writeText(join(library, path), text);
});

afterAll(removeTemporaryDirectories);

test("lists every folder with a readable SKILL.md by name, the first of two alike", async () => {
  expect(await listSkills(library)).toEqual([
    { name: "broken", description: null },
    { name: "plain", description: null },
    { name: "review", description: "Reviews a change." },
    { name: "taste", description: "Good looks" },
  ]);
});

test("reads a skill by its name without its frontmatter", async () => {
  const directory = join(library, "review");
  expect(await readSkill("review", library)).toEqual({
    name: "review",
    description: "Reviews a change.",
    path: join(directory, "SKILL.md"),
    directory,
    content: "# Review\n\nRead `guide.md`.",
  });
  expect((await readSkill("broken", library)).content).toBe("Still usable.");
});

test("accepts blanks behind the `---` lines", async () => {
  const spacedLibrary = await temporaryDirectory("spaced");
  await writeText(join(spacedLibrary, "folder/SKILL.md"), "--- \t\nname: spaced\n---  \nBody.");
  expect(await readSkill("spaced", spacedLibrary)).toMatchObject({ name: "spaced", content: "Body." });
});

test("a deployed skill's directory is its deployed copy, by folder name", async () => {
  const deployed = await temporaryDirectory("deployed");
  await writeText(join(deployed, "taste-v1/SKILL.md"), "an older text");
  const taste = await readSkill("taste", library, deployed);
  expect(taste).toMatchObject({ path: join(library, "taste-v1/SKILL.md"), directory: join(deployed, "taste-v1"), content: "Be tasteful." });
  expect((await readSkill("review", library, deployed)).directory).toBe(join(library, "review"));
});

test("refuses an unknown name, also one that is a path", async () => {
  for (const name of ["taste-v1", "../skills/review", ""]) {
    await expect(readSkill(name, library)).rejects.toMatchObject({ code: "not_found" });
  }
});

test("a missing library has no skills", async () => {
  expect(await listSkills(join(library, "absent"))).toEqual([]);
});
