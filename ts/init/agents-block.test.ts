import { expect, test } from "bun:test";
import { AGENTS_BLOCK_END, AGENTS_BLOCK_START, withAgentsBlock } from "./agents-block.ts";

const BODY = "The map lives in `.repo-map/`.";
const OLD_BODY = "An older body.";
const block = (body: string): string => `${AGENTS_BLOCK_START}\n${body}\n${AGENTS_BLOCK_END}`;

const cases: { name: string; text: string; body: string | null; expected: string }[] = [
  { name: "no markers: appended after one blank line", text: "# Agents\n\nRules.\n\n\n", body: BODY, expected: `# Agents\n\nRules.\n\n${block(BODY)}\n` },
  { name: "no markers, no trailing newline", text: "# Agents", body: BODY, expected: `# Agents\n\n${block(BODY)}\n` },
  { name: "empty text: block alone", text: "", body: BODY, expected: `${block(BODY)}\n` },
  { name: "whitespace-only text: block alone", text: " \n\t\n", body: BODY, expected: `${block(BODY)}\n` },
  {
    name: "block between other text replaced, bytes outside unchanged",
    text: `# Agents  \n\n${block(OLD_BODY)}\n\n  tail text\n\n`,
    body: BODY,
    expected: `# Agents  \n\n${block(BODY)}\n\n  tail text\n\n`,
  },
  { name: "null removes block between text, one blank line", text: `before\n\n\n${block(OLD_BODY)}\n\n  after\n`, body: null, expected: "before\n\n  after\n" },
  { name: "null removes trailing block", text: `before\n\n${block(OLD_BODY)}\n`, body: null, expected: "before\n" },
  { name: "null removes leading block", text: `${block(OLD_BODY)}\n\nafter\n`, body: null, expected: "after\n" },
  { name: "null on block alone gives the empty text", text: `\n${block(OLD_BODY)}\n\n`, body: null, expected: "" },
  { name: "null without markers: unchanged", text: "  # Agents\n\nRules.  ", body: null, expected: "  # Agents\n\nRules.  " },
];

test.each(cases)("$name", ({ text, body, expected }) => {
  const result = withAgentsBlock(text, body);
  expect(result).toBe(expected);
  expect(withAgentsBlock(result, body)).toBe(result);
});

const malformed: { name: string; text: string }[] = [
  { name: "two start markers", text: `${AGENTS_BLOCK_START}\n${block(OLD_BODY)}\n` },
  { name: "two end markers", text: `${block(OLD_BODY)}\n${AGENTS_BLOCK_END}\n` },
  { name: "end before start", text: `${AGENTS_BLOCK_END}\nbody\n${AGENTS_BLOCK_START}\n` },
  { name: "start marker alone", text: `text\n${AGENTS_BLOCK_START}\n` },
  { name: "end marker alone", text: `text\n${AGENTS_BLOCK_END}\n` },
];

test.each(malformed)("malformed: $name throws for a body and for removal", ({ text }) => {
  expect(() => withAgentsBlock(text, BODY)).toThrow();
  expect(() => withAgentsBlock(text, null)).toThrow();
});
