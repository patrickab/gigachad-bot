/** Which commit messages are taken from agents and the user, what a task's message holds, and what becomes of a changelog entry. */
import { expect, test } from "bun:test";
import {
  agreedCommitMessage,
  changelogText,
  commitText,
  COMMIT_BODY_MAX_CHARS,
  COMMIT_BODY_MAX_LINES,
  COMMIT_TITLE_MAX_CHARS,
  handedOverMessage,
  isCommitTitle,
  requireCommitMessage,
  requireLandingCommit,
  taskCommitMessage,
} from "./commitmsg.ts";

const bullets = (count: number) => Array.from({ length: count }, () => "- x").join("\n");

test.each([
  ["bullets", { title: "feat(ui)!: a", body: "- b\n- c" }],
  ["an empty body", { title: "feat: a", body: "" }],
])("a handed-over message passes: %s", (_case, message) => {
  expect(() => requireCommitMessage(message)).not.toThrow();
});

test.each([
  ["a title at the limit", { title: "feat: ".padEnd(COMMIT_TITLE_MAX_CHARS, "x"), body: "" }, null],
  ["a title over the limit", { title: "feat: ".padEnd(COMMIT_TITLE_MAX_CHARS + 1, "x"), body: "" }, "title"],
  ["a control character in the title", { title: "feat: a\u001b[31m", body: "" }, "title"],
  ["a body of as many lines as are taken", { title: "feat: a", body: bullets(COMMIT_BODY_MAX_LINES) }, null],
  ["a body of too many lines", { title: "feat: a", body: bullets(COMMIT_BODY_MAX_LINES + 1) }, "body"],
  ["a body of as many characters as are taken", { title: "feat: a", body: "- ".padEnd(COMMIT_BODY_MAX_CHARS, "x") }, null],
  ["a body of too many characters", { title: "feat: a", body: "- ".padEnd(COMMIT_BODY_MAX_CHARS + 1, "x") }, "body"],
  ["a control character in the body", { title: "feat: a", body: "- b\tc" }, "body"],
])("a handed-over and an agreed message have the same limits: %s", (_case, message, field) => {
  for (const check of [() => requireCommitMessage(message), () => agreedCommitMessage(commitText(message))]) {
    if (field === null) expect(check).not.toThrow();
    else expect(check).toThrow(expect.objectContaining({ code: "invalid", message: expect.stringContaining(`${field}:`) }));
  }
});

test.each([
  ["an unconventional title", { title: "Add a button", body: "" }, "title"],
  ["a title of two lines", { title: "feat: a\nb", body: "" }, "title"],
  ["prose in the body", { title: "feat: a", body: "prose" }, "body"],
])("a handed-over message is refused: %s", (_case, message, field) => {
  expect(() => requireCommitMessage(message)).toThrow(expect.objectContaining({ code: "invalid", message: expect.stringContaining(`${field}:`) }));
});

test("every fault of a handed-over message is named", () => {
  expect(() => requireCommitMessage({ title: "Add", body: "prose" })).toThrow(/title:.*body:/);
});

test("an agreed message is kept as given, whatever its form", () => {
  expect(agreedCommitMessage("Add a button\n")).toEqual({ title: "Add a button", body: "" });
  expect(agreedCommitMessage("Add a button\n\nProse.\n\n  # indented")).toEqual({ title: "Add a button", body: "Prose.\n\n  # indented" });
});

test.each([
  ["empty", ""],
  ["a body without a title", "\n\nbody"],
  ["no blank line after the title", "title\nbody"],
])("an agreed message is invalid: %s", (_case, text) => {
  expect(() => agreedCommitMessage(text)).toThrow(expect.objectContaining({ code: "invalid" }));
});

const UUID = "87bab543-2624-449f-ad8d-1200ef962cca";
const invalid = (field: string) => expect.objectContaining({ code: "invalid", message: expect.stringContaining(`${field}:`) });

test.each([
  ["the words wave and plan", "feat(factory): start a wave once its plan is approved"],
  ["a commit hash", "revert: undo 87bab543 in the queue"],
  ["a hyphenated scope", "fix(merge-queue): keep the target when a check fails"],
  ["a path after such a word", "docs: name the task src/wave.ts in the guide"],
  ["a hyphenated file", "refactor: split the task src/coder-hand-over.ts"],
  ["a deeper hyphenated path", "docs: describe the plan packages/agent-factory/src/plan"],
])("a commit title passes: %s", (_case, title) => {
  expect(isCommitTitle(title)).toBe(true);
});

test.each([
  ["no conventional form", "Add a button"],
  ["over the limit", "feat: ".padEnd(COMMIT_TITLE_MAX_CHARS + 1, "x")],
  ["a record ID", "fix: finish specification-338"],
  ["a UUID", `fix: finish ${UUID}`],
  ["a shortened ID", "fix: findings of wave 87bab543"],
  ["a tag", "fix: the medium findings of wave context/messages"],
  ["a review round", "fix: findings of the wave's review round 1"],
])("a commit title is refused: %s", (_case, title) => {
  expect(isCommitTitle(title)).toBe(false);
});

test.each([
  ["sentences", "Plans had no message. The wave hands one over now.", null],
  ["nothing", " ", "commit.body"],
  ["a bullet", "Plans had no message.\n- add one", "commit.body"],
  ["a trailer", "Plans had no message.\n\nWave: context", "commit.body"],
  ["a factory ID", "This finishes goal-3 of plan-12.", "commit.body"],
])("a goal's or plan's body of %s", (_case, body, faultyField) => {
  const check = () => requireLandingCommit("commit", { title: "feat: a", body });
  if (faultyField === null) expect(check).not.toThrow();
  else expect(check).toThrow(invalid(faultyField));
});

test("a task's message holds its title, one bullet per change and its changelog entry", () => {
  expect(taskCommitMessage("feat: a", ["add b", "drop c, unused"], "- you see b")).toEqual({ title: "feat: a", body: "- add b\n- drop c, unused", changelog: "- you see b" });
  expect(taskCommitMessage("feat: a", [])).toEqual({ title: "feat: a", body: "" });
});

test.each([
  ["blank", " "],
  ["of two lines", "add b\nand c"],
  ["with its own bullet mark", "- add b"],
  ["with a factory ID", "add what plan-12 asks"],
])("a task's change is refused by its place: %s", (_case, change) => {
  expect(() => taskCommitMessage("feat: a", ["add a", change])).toThrow(invalid("changes[1]"));
});

test("an agreed message names no factory ID", () => {
  expect(() => agreedCommitMessage("fix: a\n\nDone for plan-12.")).toThrow(invalid("body"));
});

test("a handed-over changelog entry is the change's; without one, or with an empty one, the body stands in", () => {
  const entry = "- you can press it\n\n```mermaid\ngraph LR\n```";
  const message = { title: "feat: a button", body: "- adds it" };
  expect(changelogText(handedOverMessage({ ...message, changelog: entry }))).toBe(entry);
  expect(changelogText(handedOverMessage({ ...message, changelog: " \n" }))).toBe("- adds it");
  expect(changelogText(handedOverMessage(message))).toBe("- adds it");
});
