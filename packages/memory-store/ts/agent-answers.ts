/**
 * Reads what an agent answered by its contract: the typed value of the factory, else the last fenced `json` block of the
 * report. For an agent without a typed answer, words the request for that block.
 */
import { readStored, type AgentContract } from "agent-definitions/contracts";

/** What an agent left. `answer`: null when none was asked for or the agent left no typed answer. */
export interface AgentAnswer {
  report: string;
  answer: unknown;
}

const BLOCK_START = /^\s*```json\s*$/;
const BLOCK_END = /^\s*```\s*$/;

/** Drops unknown fields; throws an Error naming the fault of a missing, broken or unfitting answer. */
export function readAnswer<T>(contract: AgentContract<T>, { report, answer }: AgentAnswer): T {
  return readStored(contract, answer ?? lastJsonBlock(report));
}

/** Lines appended to a request whose answer has to come as a JSON block. */
export function jsonBlockRules(contract: AgentContract<unknown>): string[] {
  return [
    "## Your answer as a JSON block",
    "",
    contract.description,
    "",
    "Put one fenced block that opens with ```json into your answer, as its last such block. It holds one value that fits the JSON Schema below: " +
      "every field listed in `required`, no field the schema does not name, each filled as its `description` says. " +
      "A program reads it and one fault makes all of it worthless, so keep to valid JSON, with quotes and line breaks inside a text escaped.",
    "",
    "The schema (the block holds a value that fits it, not the schema itself):",
    "",
    "```",
    ...JSON.stringify(contract.schema, null, 2).split("\n"),
    "```",
    "",
  ];
}

function lastJsonBlock(report: string): unknown {
  const lines = report.split("\n");
  const start = lines.findLastIndex((line) => BLOCK_START.test(line));
  if (start === -1) throw new Error("the report has no fenced json block");
  const end = lines.findIndex((line, index) => index > start && BLOCK_END.test(line));
  if (end === -1) throw new Error("the last json block of the report is not closed");
  try {
    return JSON.parse(lines.slice(start + 1, end).join("\n"));
  } catch (error) {
    throw new Error(`the last json block of the report is no valid JSON: ${(error as Error).message}`);
  }
}
