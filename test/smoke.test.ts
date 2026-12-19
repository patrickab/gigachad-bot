// Runtime check of the package entry: `harness-bridge` resolves by its name and EngineError is what consumers test.
import { expect, test } from "bun:test";
import { EngineError } from "harness-bridge";

test("EngineError is an Error consumers recognise by instanceof and code", () => {
  const error: unknown = new EngineError("unsupported", "no steering", "steer");
  expect(error).toBeInstanceOf(Error);
  expect(error).toBeInstanceOf(EngineError);
  expect(error).toMatchObject({ name: "EngineError", code: "unsupported", capability: "steer", message: "no steering" });
});
