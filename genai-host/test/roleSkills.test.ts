// How a role's skills folders expand into single skills.
import { expect, test } from "bun:test";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { expandedSkills } from "../src/engine/roleDefinition.ts";
import { temporaryFolder } from "./support/fixtures.ts";

test("a skills folder becomes the skills in it, a skill folder stays as it is", async () => {
  const root = temporaryFolder();
  const folder = join(root, "skills");
  for (const name of ["alpha", "beta"]) {
    await mkdir(join(folder, name), { recursive: true });
    await writeFile(join(folder, name, "SKILL.md"), `# ${name}\n`);
  }
  await mkdir(join(folder, "notes"));
  const single = join(root, "single");
  await mkdir(single);
  await writeFile(join(single, "SKILL.md"), "# single\n");

  const skills = await expandedSkills([
    { name: "skills", path: folder },
    { name: "single", path: single },
  ]);

  expect(skills.sort((a, b) => a.name.localeCompare(b.name))).toEqual([
    { name: "alpha", path: join(folder, "alpha") },
    { name: "beta", path: join(folder, "beta") },
    { name: "single", path: single },
  ]);
});
