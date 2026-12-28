/** The zettelkasten's store on a temp folder. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { listNotes, readNote, searchNotes, ZettelkastenError } from "../src/zettelkasten/store.ts";
import linkCases from "./noteLinkCases.json";

const previousRoot = process.env.ZK_ROOT;
let root: string;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "zettelkasten-store-"));
  process.env.ZK_ROOT = root;
});

afterEach(async () => {
  if (previousRoot === undefined) delete process.env.ZK_ROOT;
  else process.env.ZK_ROOT = previousRoot;
  await rm(root, { recursive: true, force: true });
});

const TOO_SLOW = { code: "invalid", message: expect.stringContaining("Simplify") };

async function refusalOf(query: string): Promise<{ code: string; message: string } | undefined> {
  try {
    await searchNotes(query);
    return undefined;
  } catch (error) {
    if (!(error instanceof ZettelkastenError)) throw error;
    return { code: error.code, message: error.message };
  }
}

test.each(linkCases)("links of a note: $name", async ({ body, links }) => {
  await writeFile(join(root, "note.md"), body);
  expect((await readNote("note")).links).toEqual(links);
});

test("a runaway expression ends with an error, and other calls are answered meanwhile", async () => {
  await writeFile(join(root, "long.md"), "a".repeat(200_000));
  let isSearching = true;
  const refusal = refusalOf("(\\w+)\\1+c").finally(() => (isSearching = false));

  expect((await listNotes()).map(({ name }) => name)).toEqual(["long"]);
  expect(isSearching).toBe(true);
  expect(await refusal).toEqual(TOO_SLOW);
}, 20_000);

test("an expression on which the engine gives up is refused, not answered with no notes", async () => {
  await writeFile(join(root, "short.md"), `${"a".repeat(40)}!`);
  expect(await refusalOf("^(a+)+$")).toEqual(TOO_SLOW);
}, 20_000);
