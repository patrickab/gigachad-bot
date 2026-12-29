/** `store.ts` against the memory-store library under the case's own root. */
import { beforeEach, expect, test } from "bun:test";
import { join } from "node:path";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { apply, create, facts, ls } from "./store.ts";
import { FactoryError } from "./util.ts";

useCoreFixture();

const STORE = "s";

beforeEach(async () => {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  await create(STORE, ["a", "empty"]);
  await apply(STORE, [
    { op: "add", path: "a/x", description: "X", text: "old" },
    { op: "add", path: "a/x", text: "new" },
    { op: "write_doc", path: "a/d.md", text: "the doc" },
  ]);
});

test("apply stores the valid op and throws failed naming the failed one", async () => {
  const failure = await apply(STORE, [{ op: "add", path: "a/x", text: "added" }, { op: "add", path: "nope/y", description: "Y", text: "t" }]).catch((error: unknown) => error);
  expect(failure).toBeInstanceOf(FactoryError);
  expect((failure as FactoryError).code).toBe("failed");
  const message = (failure as FactoryError).message;
  expect(message).toContain("nope/y");
  expect((await facts(STORE, "a/x")).map((fact) => fact.text)).toEqual(["added", "new", "old"]);
});

test("facts are newest first, none for a missing store", async () => {
  expect((await facts(STORE, "a/x")).map((fact) => fact.text)).toEqual(["new", "old"]);
  expect(await facts("missing", "a/x")).toEqual([]);
});

test("ls lists dirs and memories then documents, a nested store as neither; null only for what does not exist", async () => {
  await create(`${STORE}/nested`, []);
  const cases: [string | undefined, { dirs: string[]; facts: string[] }][] = [
    [undefined, { dirs: ["a", "empty"], facts: [] }],
    ["a", { dirs: [], facts: ["a/x", "a/d.md"] }],
    ["empty", { dirs: [], facts: [] }],
  ];
  for (const [dir, expected] of cases) expect(await ls(STORE, dir)).toEqual(expected);
  expect(await ls("missing")).toBeNull();
});
