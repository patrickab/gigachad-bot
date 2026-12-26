// Tests of genai-host's shared state file handling (json.ts): missing-file reads, atomic writes, JSON file records.
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { jsonFileRecord, readIfPresent, writeAtomically, type JsonFileFormat } from "./json.ts";

let directory: string;

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "genai-host-json-"));
});

afterEach(async () => {
  await rm(directory, { recursive: true, force: true });
});

describe("readIfPresent", () => {
  test("answers a missing file as absent", async () => {
    expect(await readIfPresent(join(directory, "missing.json"))).toBeUndefined();
    expect(await readIfPresent(join(directory, "missing.png"), "bytes")).toBeUndefined();
  });

  test("throws a read failure other than a missing file", async () => {
    const subdirectory = join(directory, "a-directory");
    await mkdir(subdirectory);
    await expect(readIfPresent(subdirectory)).rejects.toMatchObject({ code: "EISDIR" });
  });

  test("answers an existing file's text or bytes", async () => {
    const path = join(directory, "present.txt");
    await writeFile(path, "hello");
    expect(await readIfPresent(path)).toBe("hello");
    expect(await readIfPresent(path, "bytes")).toEqual(new TextEncoder().encode("hello"));
  });
});

describe("writeAtomically", () => {
  test("leaves the whole new content with the asked mode and no temporary file", async () => {
    const path = join(directory, "nested", "state.json");
    await writeAtomically(path, "old");
    await writeAtomically(path, "new content", 0o600);

    expect(await readFile(path, "utf8")).toBe("new content");
    expect((await stat(path)).mode & 0o777).toBe(0o600);
    expect(await readdir(join(directory, "nested"))).toEqual(["state.json"]);
  });

  test("writes a file whose name is as long as the file system takes", async () => {
    const name = "字".repeat(85);
    await writeAtomically(join(directory, name), "text");
    expect(await readdir(directory)).toEqual([name]);
  });
});

describe("jsonFileRecord", () => {
  const listFormat: JsonFileFormat<string[]> = {
    empty: () => [],
    fromJson(json, path) {
      if (!Array.isArray(json)) throw new Error(`${path} is no list`);
      return json;
    },
    toJson: (items) => items,
  };

  test("reads its file once, on first use", async () => {
    const path = join(directory, "record.json");
    await writeFile(path, JSON.stringify(["stored"]));
    const record = jsonFileRecord(path, listFormat);
    await writeFile(path, JSON.stringify(["changed before first use"]));

    expect(await record.value()).toEqual(["changed before first use"]);
    await writeFile(path, JSON.stringify(["changed after first use"]));
    expect(await record.value()).toEqual(["changed before first use"]);
  });

  test("a missing file holds the empty value", async () => {
    expect(await jsonFileRecord(join(directory, "missing.json"), listFormat).value()).toEqual([]);
  });

  test("keeps the order of overlapping writes: the file holds the last change", async () => {
    const path = join(directory, "record.json");
    const record = jsonFileRecord(path, listFormat);
    await Promise.all(["a", "b", "c"].map((item) => record.change((items) => items.push(item))));

    expect(JSON.parse(await readFile(path, "utf8"))).toEqual(["a", "b", "c"]);
    expect((await stat(path)).mode & 0o777).toBe(0o600);
    expect(await jsonFileRecord(path, listFormat).value()).toEqual(["a", "b", "c"]);
  });

  test("works in memory without a path", async () => {
    const record = jsonFileRecord(undefined, listFormat);
    await record.change((items) => items.push("kept"));

    expect(await record.value()).toEqual(["kept"]);
    expect(await readdir(directory)).toEqual([]);
  });
});
