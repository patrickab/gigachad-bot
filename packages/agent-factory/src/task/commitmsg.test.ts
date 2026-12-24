import { expect, test } from "bun:test";
import { agreedCommitMessage, changelogText, commitAnswerMessage, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_TITLE_MAX_CHARS, commitMessageFallback, parseCommitMessage } from "./commitmsg.ts";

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
