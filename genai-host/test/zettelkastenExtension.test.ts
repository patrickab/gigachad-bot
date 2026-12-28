/** The zettelkasten Pi extension in a stubbed Pi, on a temp zettelkasten. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import zettelkasten from "../extensions/zettelkasten.ts";
import { markRead, readNote } from "../src/zettelkasten/store.ts";

type Handler = (event: Record<string, unknown>, ctx: { cwd: string }) => unknown;

const previousRoot = process.env.ZK_ROOT;
let root: string;
let handlers: Map<string, Handler>;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "zettelkasten-extension-"));
  await mkdir(join(root, "Databases"));
  process.env.ZK_ROOT = root;
  handlers = new Map();
  zettelkasten({ on: (name: string, handler: Handler) => handlers.set(name, handler) } as unknown as ExtensionAPI);
});

afterEach(async () => {
  if (previousRoot === undefined) delete process.env.ZK_ROOT;
  else process.env.ZK_ROOT = previousRoot;
  await rm(root, { recursive: true, force: true });
});

async function pathGivenTo(toolName: string, path: string): Promise<unknown> {
  const input = { path };
  await handlers.get("tool_call")!({ toolName, input }, { cwd: "/work" });
  return input.path;
}

async function noteAfterEdit(source: string, { file = "raft.md", ...event }: { file?: string; isError?: boolean; toolName?: string } = {}): Promise<string> {
  const path = join(root, "Databases", file);
  await writeFile(path, source);
  await handlers.get("tool_result")!({ toolName: "edit", isError: false, input: { path }, ...event }, { cwd: "/work" });
  return readFile(path, "utf8");
}

test("file tools get the real folder for $ZK_ROOT, and only for it", async () => {
  expect(await pathGivenTo("read", "$ZK_ROOT/Databases/raft.md")).toBe(join(root, "Databases/raft.md"));
  expect(await pathGivenTo("edit", "${ZK_ROOT}/raft.md")).toBe(join(root, "raft.md"));
  expect(await pathGivenTo("grep", "$ZK_ROOT")).toBe(root);
  expect(await pathGivenTo("read", "$ZK_ROOTS/raft.md")).toBe("$ZK_ROOTS/raft.md");
  expect(await pathGivenTo("read", "src/$ZK_ROOT/raft.md")).toBe("src/$ZK_ROOT/raft.md");
});

test("an edited note becomes unread, the rest of the file stays, and reading it undoes the mark", async () => {
  const source = "---\ntitle: Raft # mine\nid: 007\n---\n\nText\n";
  expect(await noteAfterEdit(source)).toBe("---\ntitle: Raft # mine\nid: 007\nunread: true\n---\n\nText\n");
  expect((await readNote("raft")).isUnread).toBe(true);
  await markRead("raft");
  expect((await readNote("raft")).source).toBe(source);
});

test.each([
  ["an unread note stays as it is", "---\nunread: true\n---\nText", "---\nunread: true\n---\nText"],
  ["a read mark by hand is replaced", "---\nunread: false\ntitle: A\n---\nText", "---\nunread: true\ntitle: A\n---\nText"],
  ["Windows line ends stay", "---\r\ntitle: A\r\n---\r\nText", "---\r\ntitle: A\r\nunread: true\r\n---\r\nText"],
  ["Windows line ends stay where a mark is replaced", "---\r\nunread: false\r\ntitle: A\r\n---\r\nText", "---\r\nunread: true\r\ntitle: A\r\n---\r\nText"],
  ["a note without a header gets one", "Text", "---\nunread: true\n---\n\nText"],
  ["text between two rules is no header", "---\nsome text\n---\nText", "---\nsome text\n---\nText"],
])("%s", async (_name, source, expected) => {
  expect(await noteAfterEdit(source)).toBe(expected);
});

test("a failed edit, a read and a file that is no note leave the file alone", async () => {
  expect(await noteAfterEdit("Text", { isError: true })).toBe("Text");
  expect(await noteAfterEdit("Text", { toolName: "read" })).toBe("Text");
  expect(await noteAfterEdit("Text", { file: "data.txt" })).toBe("Text");
});

test("a file outside the zettelkasten is never marked", async () => {
  const outside = await mkdtemp(join(tmpdir(), "outside-"));
  await writeFile(join(outside, "README.md"), "Text");
  await handlers.get("tool_result")!({ toolName: "edit", isError: false, input: { path: "README.md" } }, { cwd: outside });
  expect(await readFile(join(outside, "README.md"), "utf8")).toBe("Text");
  await rm(outside, { recursive: true });
});
