/** The output counts of a task's agent over its session branch: spans, their resets and when a telling is due. */
import { describe, expect, test } from "bun:test";
import type { Settings } from "../answers.ts";
import { dueOrchestratorNotice, dueTelling, isOutputStopped, ORCHESTRATOR_NOTICE_TOKENS, ORCHESTRATOR_NOTICE_TYPE, OUTPUT_REPORT_TYPE, OUTPUT_STOP_TYPE, outputStopRefusal, stepEntry, tellingDraft, type SessionEntry } from "./output-limits.ts";

const round = (n: number): SessionEntry => ({ type: "custom", customType: "factory-round", data: { round: n, trigger: "start" } }) as SessionEntry;
const output = (tokens: number, ...tools: string[]): SessionEntry => ({
  type: "message",
  message: { role: "assistant", usage: { output: tokens }, content: [{ type: "text", text: "…" }, ...tools.map((name) => ({ type: "toolCall", id: name, name, arguments: {} }))] },
});
const messageCall = (action: "ask" | "send") => ({ name: "intercom", arguments: { action, to: "partner", message: "m" } });
const told = (customType: string): SessionEntry => ({ type: "custom_message", customType });
const limits = (outputReportTokens: number, outputStopTokens: number): Settings => ({ branch: "main", maxRounds: 2, outputReportTokens, outputStopTokens });

describe("dueTelling", () => {
  test.each([
    ["below both limits", [round(1), output(90)], null],
    ["report reached", [round(1), output(60), output(40)], "report"],
    ["told once per crossing", [round(1), output(100), told(OUTPUT_REPORT_TYPE), output(50)], null],
    ["a write resets the report count", [round(1), output(90, "write"), output(60)], null],
    ["an edit resets the report count", [round(1), output(90, "edit"), output(60)], null],
    ["a hashline_edit resets the report count", [round(1), output(90, "hashline_edit"), output(60)], null],
    ["a report resets the report count", [round(1), output(90, "factory_ask_supervisor"), output(60)], null],
    ["an ask through intercom resets the report count", [round(1), stepEntry([messageCall("ask")], 90), output(60)], null],
    ["so does an ask by the tool's older name", [round(1), stepEntry([{ ...messageCall("ask"), name: "factory_message" }], 90), output(60)], null],
    ["a plain send through intercom resets nothing", [round(1), stepEntry([messageCall("send")], 90), output(60)], "report"],
    ["after a reset a new crossing is told again", [round(1), output(100), told(OUTPUT_REPORT_TYPE), output(1, "write"), output(100)], "report"],
    ["file changes do not reset the round count", [round(1), output(400, "write"), output(400, "write"), output(200, "edit")], "stop"],
    ["stop wins over report", [round(1), output(1000)], "stop"],
    ["nothing after the stop was told", [round(1), output(1000), told(OUTPUT_STOP_TYPE), output(1000)], null],
    ["a new round resets both counts", [round(1), output(1000), told(OUTPUT_STOP_TYPE), round(2), output(50)], null],
    ["a new round may stop again", [round(1), output(1000), told(OUTPUT_STOP_TYPE), round(2), output(1000)], "stop"],
  ] as const)("%s", (_name, entries, expected) => {
    expect(dueTelling(entries, limits(100, 1000))).toBe(expected);
  });

  test("a limit of 0 or absent never fires", () => {
    const entries = [round(1), output(1_000_000)];
    expect(dueTelling(entries, limits(0, 0))).toBeNull();
    expect(dueTelling(entries, { branch: "main", maxRounds: 2 })).toBeNull();
    expect(dueTelling(entries, limits(0, 2_000_000))).toBeNull();
  });
});

test("the orchestrator is told once past its limit; a factory call resets the count and a new crossing tells again", () => {
  const past = output(ORCHESTRATOR_NOTICE_TOKENS);
  const below = output(ORCHESTRATOR_NOTICE_TOKENS - 1);
  expect(dueOrchestratorNotice([below])).toBeNull();
  expect(dueOrchestratorNotice([below, output(1)])).not.toBeNull();
  expect(dueOrchestratorNotice([past, told(ORCHESTRATOR_NOTICE_TYPE), past])).toBeNull();
  expect(dueOrchestratorNotice([past, told(ORCHESTRATOR_NOTICE_TYPE), output(10, "factory"), below])).toBeNull();
  expect(dueOrchestratorNotice([past, told(ORCHESTRATOR_NOTICE_TYPE), output(10, "factory"), below, output(1)])).not.toBeNull();
});

test("a message is a result that resets the orchestrator's count, by either name of the tool", () => {
  for (const name of ["intercom", "factory_message"]) expect(dueOrchestratorNotice([output(ORCHESTRATOR_NOTICE_TOKENS), output(10, name)])).toBeNull();
});

test("a ruling on disputed findings is a result that resets the orchestrator's count", () => {
  expect(dueOrchestratorNotice([output(ORCHESTRATOR_NOTICE_TOKENS), output(10, "rule_on_findings")])).toBeNull();
});

test("the stop and its refusals ask for coder_done, an agent without the tool for text", () => {
  const requests = (hasHandOverTool: boolean) => [tellingDraft("stop", limits(0, 1000), hasHandOverTool).content, outputStopRefusal(hasHandOverTool)];
  for (const request of requests(true)) expect(request).toContain("coder_done");
  for (const request of requests(false)) {
    expect(request).not.toContain("coder_done");
    expect(request).toContain("as text");
  }
});

test("isOutputStopped holds from the stop telling until the next round", () => {
  expect(isOutputStopped([round(1), output(1000)])).toBe(false);
  expect(isOutputStopped([round(1), told(OUTPUT_STOP_TYPE), output(10)])).toBe(true);
  expect(isOutputStopped([round(1), told(OUTPUT_STOP_TYPE), round(2)])).toBe(false);
});
