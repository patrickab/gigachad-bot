/** The line of a failed command's output that states its error (`errorLine`), over output as Bun 1.4 prints it. */
import { expect, test } from "bun:test";
import { errorLine } from "./util.ts";

const FOOTER = "\nBun v1.4.5 (Linux x64)\n";

test.each([
  ["an uncaught error", `1 | throw new Error("boom")\n              ^\nerror: boom\nsecond line\n      at /r/p.ts:1:11\n${FOOTER}`, "error: boom"],
  ["an error with fields", `2 | throw new FactoryError("no")\n          ^\nFactoryError: no\n code: "failed"\n\n      at /r/p.ts:2:7\n${FOOTER}`, "FactoryError: no"],
  ["a system error", `ENOENT: no such file or directory, open '/gone'\n    path: "/gone",\n    code: "ENOENT"\n${FOOTER}`, "ENOENT: no such file or directory, open '/gone'"],
  ["a missing export", `SyntaxError: Export named 'nope' not found in module 'node:fs'.\n${FOOTER}`, "SyntaxError: Export named 'nope' not found in module 'node:fs'."],
  ["an error with its cause", `error: outer\n      at /r/p.ts:1:11\n\nTypeError: inner\n      at /r/p.ts:1:38\n${FOOTER}`, "error: outer"],
  ["no error line", "runner: first\nrunner: the agent ended\n", "runner: the agent ended"],
  ["nothing", "\n", ""],
])("%s", (_name, output, line) => {
  expect(errorLine(output)).toBe(line);
});
