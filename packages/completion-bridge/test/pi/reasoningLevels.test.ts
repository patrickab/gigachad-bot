// The reasoning level the gateway sends for a chosen one, on the cases the app's reasoning selector shares.
import type { Api, Model } from "@earendil-works/pi-ai";
import { expect, test } from "bun:test";
import type { CompletionRequest } from "../../src/contract";
import { streamOptions } from "../../src/pi/request";
import cases from "../reasoningLevelCases.json";

const PI_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

/** A model offering exactly `offered`, in the app's spelling where `none` is Pi's `off`. */
function modelOffering(offered: string[]): Model<Api> {
  const thinkingLevelMap = Object.fromEntries(
    PI_LEVELS.map((level) => [level, offered.includes(level === "off" ? "none" : level) ? level : null]),
  );
  return { reasoning: offered.length > 0, thinkingLevelMap } as Model<Api>;
}

test.each(cases)("sends $used for $chosen when $offered is offered", ({ offered, chosen, used }) => {
  const request = { model: "model", messages: [], reasoning_effort: chosen } as CompletionRequest;
  const options = streamOptions(request, modelOffering(offered), new AbortController().signal);
  expect(options.reasoning ?? "none").toBe(used);
});
