import { expect, test } from "bun:test";
import { HARNESS_BRIDGE } from "../src/index";

test("package loads", () => {
  expect(HARNESS_BRIDGE).toBe("harness-bridge");
});
