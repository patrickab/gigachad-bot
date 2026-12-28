import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadToken } from "../src/auth.ts";

let folder: string;
let tokenFile: string;

beforeEach(async () => {
  folder = await mkdtemp(join(tmpdir(), "auth-"));
  tokenFile = join(folder, "genai-host.token");
});

afterEach(() => rm(folder, { recursive: true, force: true }));

test("simultaneous first calls agree on one private token and leave nothing beside it", async () => {
  const tokens = await Promise.all(Array.from({ length: 50 }, () => loadToken(tokenFile)));

  expect(new Set(tokens).size).toBe(1);
  expect(await readFile(tokenFile, "utf8")).toBe(`${tokens[0]}\n`);
  expect(tokens[0]).toMatch(/^[0-9a-f]{64}$/);
  expect((await stat(tokenFile)).mode & 0o777).toBe(0o600);
  expect(await readdir(folder)).toEqual(["genai-host.token"]);
});

// The time limit is below any wait for another writer to fill the file
test("an empty token file rejects at once and is named", async () => {
  await writeFile(tokenFile, "");

  await expect(loadToken(tokenFile)).rejects.toThrow(tokenFile);
}, 500);
