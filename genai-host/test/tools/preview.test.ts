// The `show_preview` tool (src/tools/preview.ts) over a real folder.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { PublishedUiPart } from "../../src/tools/deps";
import { previewTools } from "../../src/tools/preview";
import { fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

let root: string;
let shown: PublishedUiPart[];
let server: TestToolServer;

beforeEach(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "show-preview-")));
  await mkdir(join(root, "work/docs"), { recursive: true });
  await writeFile(join(root, "work/docs/plan.md"), "# Plan");
  await writeFile(join(root, "secret.txt"), "private");
  await symlink(join(root, "secret.txt"), join(root, "work/link.txt"));
  shown = [];
  const deps = fakeToolDeps({
    sessionWorkspace: async () => join(root, "work"),
    publishUiPart: async (part: PublishedUiPart) => void shown.push(part),
  });
  server = await startToolServer({ tools: previewTools(deps) });
});
afterEach(async () => {
  await server.close();
  await rm(root, { recursive: true });
});

const show = (file: string) => server.callTool("show_preview", { title: "Plan", file });

test("a file of the working directory is shown by its absolute path", async () => {
  const result = await show("docs/plan.md");

  expect(result.isError).toBe(false);
  expect(shown.map((part) => part.content)).toEqual([{ title: "Plan", file: join(root, "work/docs/plan.md") }]);
});

test.each(["../secret.txt", "link.txt", "docs", "missing.md", "."])("%s is refused and nothing is shown", async (file) => {
  expect((await show(file)).isError).toBe(true);
  expect(shown).toEqual([]);
});
