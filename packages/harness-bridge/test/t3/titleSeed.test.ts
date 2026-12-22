// The provisional title a message gives an untitled thread (`titleSeed` on `message.dispatch`; pure, no server).
import { expect, test } from "bun:test";

import { titleSeedOf } from "../../src/t3/turnControl";

test("a message's text becomes its seed on one line", () => {
  expect(titleSeedOf("  Fix the\n\nlogin   bug  ")).toBe("Fix the login bug");
});

test("a context reference keeps only its label", () => {
  expect(titleSeedOf("Review [notes.md](t3-context://v1/gigachad-context/abc) please")).toBe(
    "Review notes.md please",
  );
});

test("a long message is cut with an ellipsis", () => {
  const seed = titleSeedOf("word ".repeat(40));
  expect(seed.length).toBe(80);
  expect(seed.endsWith("…")).toBe(true);
});

test("a message without text gives no seed", () => {
  expect(titleSeedOf(" \n ")).toBe("");
});
