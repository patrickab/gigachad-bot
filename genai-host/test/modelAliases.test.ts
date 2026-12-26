import { expect, test } from "bun:test";
import type { ModelId } from "harness-bridge";
import { modelOfAlias } from "../src/engine/modelAliases.ts";

const MODELS = [
  "openrouter/anthropic/claude-sonnet-11",
  "openrouter/anthropic/claude-sonnet-4.5",
  "openrouter/anthropic/claude-opus-5.6",
  "openrouter/anthropic/claude-opus-5.6:batch",
  "anthropic/claude-3-7-sonnet-20250219",
  "anthropic/claude-sonnet-4-6",
  "anthropic/claude-sonnet-5",
  "anthropic/claude-sonnet-5-10",
  "anthropic/claude-sonnet-5-9",
  "anthropic/claude-haiku-4-5-20251001",
  "anthropic/claude-haiku-4-5",
  "openai-codex/gpt-5.5",
  "openrouter/google/gemini-3.5-flash",
] as ModelId[];

test.each([
  ["sonnet", "anthropic/claude-sonnet-5-10"],
  ["haiku", "anthropic/claude-haiku-4-5"],
  ["opus", "openrouter/anthropic/claude-opus-5.6"],
  ["claude-sonnet-4-6", "anthropic/claude-sonnet-4-6"],
  ["claude-haiku-4-5-20251001", "anthropic/claude-haiku-4-5-20251001"],
  ["claude-sonnet-4-5", "openrouter/anthropic/claude-sonnet-4.5"],
  ["claude-sonnet-4", undefined],
  ["claude-sonnet-4.5", "openrouter/anthropic/claude-sonnet-4.5"],
  ["gpt-5.5", "openai-codex/gpt-5.5"],
  ["gemini-3.5-flash", "openrouter/google/gemini-3.5-flash"],
  ["gpt", undefined],
])("%s names %s", (alias, modelId) => {
  expect(modelOfAlias(MODELS, alias) as string | undefined).toBe(modelId);
});
