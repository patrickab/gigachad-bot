/** Which commit messages are taken from a hand-over and the user, and what becomes of a changelog entry. */
import { expect, test } from "bun:test";
import { agreedCommitMessage, changelogText, commitText, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_TITLE_MAX_CHARS, handedOverMessage, requireCommitMessage } from "./commitmsg.ts";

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

test("a handed-over changelog entry is the change's; without one, or with an empty one, the body stands in", () => {
  const entry = "- you can press it\n\n```mermaid\ngraph LR\n```";
  const message = { title: "feat: a button", body: "- adds it" };
  expect(changelogText(handedOverMessage({ ...message, changelog: entry }))).toBe(entry);
  expect(changelogText(handedOverMessage({ ...message, changelog: " \n" }))).toBe("- adds it");
  expect(changelogText(handedOverMessage(message))).toBe("- adds it");
});
