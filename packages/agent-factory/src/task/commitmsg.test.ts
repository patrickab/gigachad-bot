/** Which commit messages are taken from a model's answer, a hand-over and the user, and how a changelog entry is split off. */
import { expect, test } from "bun:test";
import { agreedCommitMessage, changelogText, commitAnswerMessage, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_TITLE_MAX_CHARS, commitMessageFallback, parseCommitMessage, requireCommitMessage } from "./commitmsg.ts";

const bullets = (count: number, chars = 10) => Array.from({ length: count }, () => `- ${"x".repeat(chars)}`).join("\n");

test("a valid answer is title and bullets, a fenced one too; anything else is null and the task title is the fallback", () => {
  expect(parseCommitMessage("feat(ui)!: add a button\n\n- adds the button\n- wires it")).toEqual({ title: "feat(ui)!: add a button", body: "- adds the button\n- wires it" });
  expect(parseCommitMessage("```\nfix: a\n\n- b\n```")).toEqual({ title: "fix: a", body: "- b" });
  expect(parseCommitMessage(`feat: a\n\n${bullets(COMMIT_BODY_MAX_LINES)}`)).not.toBeNull();
  const invalid = [
    "Add a button\n\n- x",
    `feat: ${"x".repeat(70)}\n\n- x`,
    "feat: a\n- x",
    "feat: a\n\nprose",
    "feat: a",
    "",
    `feat: a\n\n${bullets(COMMIT_BODY_MAX_LINES + 1)}`,
    `feat: a\n\n${bullets(2, COMMIT_BODY_MAX_CHARS)}`,
    "feat: a\n\n- b\u0000c",
    "feat: a\u001b[31m\n\n- b",
  ];
  for (const answer of invalid) expect(parseCommitMessage(answer), answer).toBeNull();
  expect(commitMessageFallback("Add a button")).toEqual({ title: "Add a button", body: "" });
});

test.each([
  ["bullets", { title: "feat: a", body: "- b\n- c" }],
  ["an empty body", { title: "feat: a", body: "" }],
])("a handed-over message passes: %s", (_case, message) => {
  expect(() => requireCommitMessage(message)).not.toThrow();
});

test.each([
  ["an unconventional title", { title: "Add a button", body: "" }, "title"],
  ["a title over the limit", { title: `feat: ${"x".repeat(COMMIT_TITLE_MAX_CHARS)}`, body: "" }, "title"],
  ["a title of two lines", { title: "feat: a\nb", body: "" }, "title"],
  ["prose in the body", { title: "feat: a", body: "prose" }, "body"],
  ["a body of too many lines", { title: "feat: a", body: bullets(COMMIT_BODY_MAX_LINES + 1) }, "body"],
  ["a body of too many characters", { title: "feat: a", body: bullets(2, COMMIT_BODY_MAX_CHARS) }, "body"],
  ["a control character in the body", { title: "feat: a", body: "- b\tc" }, "body"],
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
  ["a control character", "title\n\nb\u0000c"],
  ["a title over the limit", "x".repeat(COMMIT_TITLE_MAX_CHARS + 1)],
  ["a body of too many lines", `title\n\n${bullets(COMMIT_BODY_MAX_LINES + 1)}`],
  ["a body of too many characters", `title\n\n${"x".repeat(COMMIT_BODY_MAX_CHARS + 1)}`],
])("an agreed message is invalid: %s", (_case, text) => {
  expect(() => agreedCommitMessage(text)).toThrow(expect.objectContaining({ code: "invalid" }));
});

test("a changelog entry below the message is split off, also from an invalid message; without one the body stands in", () => {
  const entry = "- you can press it\n\n```mermaid\ngraph LR\n```";
  const answer = `feat: a button\n\n- adds it\n\n## Changelog\n${entry}`;
  expect(parseCommitMessage(answer)).toEqual({ title: "feat: a button", body: "- adds it", changelog: entry });
  expect(parseCommitMessage(`\`\`\`\n${answer}\n\`\`\``)).toMatchObject({ body: "- adds it", changelog: entry });
  expect(commitAnswerMessage(`A button\n\n## Changelog\n${entry}`, "Task")).toEqual({ title: "Task", body: "", changelog: entry });
  expect(changelogText({ title: "feat: a", body: "- adds it" })).toBe("- adds it");
});
