// Checks how the terminal card reads the findings of cards recorded in earlier Pi sessions.
import { expect, test } from "bun:test";
import { asCard, cardLines, type CardTheme } from "./cards-tui.ts";

const PLAIN_THEME: CardTheme = { fg: (_color, text) => text, bold: (text) => text };

/** The collapsed lines of a recorded card whose findings have these severity names. */
function renderedWithSeverities(...names: string[]): string[] {
  const findings = names.map((severity) => ({ severity, text: "a finding" }));
  const card = asCard({ v: 1, kind: "task", title: "a task", findings })!;
  return cardLines(card, { expanded: false }, PLAIN_THEME, 80);
}

test("findings recorded under the old severity names count under today's", () => {
  expect(renderedWithSeverities("blocker", "major", "minor")).toContain("  findings: 1 critical · 1 high · 1 medium");
});

test("a finding whose severity never was one is left out of the card", () => {
  expect(renderedWithSeverities("trivial", "major")).toContain("  findings: 1 high");
});
