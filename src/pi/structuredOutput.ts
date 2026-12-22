// Structured output of the Pi engine, pure: how a turn asks the agent for a JSON value and how the turn's result is
// read back (capability `structuredOutput`). Matches the t3 fork's bare Pi run: the agent is asked to end the turn
// with the JSON value as its final message; that text is trimmed, one enclosing code fence removed, the value
// validated against the schema; nothing is retried.
// - The schema travels in the turn's own user message: the prompt is the consumer's text followed by the
//   instructions, which hold the schema as one line of JSON. So the session file alone tells which turn had which
//   schema, and a service started later answers the same result
// - `splitOutputRequest` takes the instructions off a user message's text again, so user items show the sent text only
// - Trap: the instructions' wording is the format the reader parses; changing it leaves the schema turns of existing
//   files unread (their user items show the instructions, their results carry no `output`)
// Used by `transcriptItems.ts` (user items, turn results) and `service/turnControl.ts` (the prompt).
import { AjvJsonSchemaValidator } from "@modelcontextprotocol/sdk/validation/ajv";
import type { JsonSchemaValidator } from "@modelcontextprotocol/sdk/validation/types";
import { EngineError, type Json, type JsonSchema, type TurnId, type TurnResult, type TurnUsage } from "harness-bridge";

const INSTRUCTIONS_SEPARATOR = "\n\n";
const INSTRUCTIONS_OPENING = [
  "A program reads the result of this turn, not a person.",
  "When the work is done, end the turn with a final message that is only JSON text matching this JSON Schema, with nothing before or after it:",
].join("\n");
const INSTRUCTIONS_CLOSING = "If you could not finish, still end with such JSON, with the fields that say so.";
const ENCLOSING_CODE_FENCE = /^```[^\n]*\n([\s\S]*?)\n?```$/u;

const validator = new AjvJsonSchemaValidator();
/** Compiled once per distinct schema: every read of a file parses its schemas anew. */
const validatorsBySchemaText = new Map<string, JsonSchemaValidator<Json>>();

/** A user message's text split into what the consumer sent and the schema the turn asked for, if any. */
export type OutputRequest = { text: string; schema: JsonSchema | undefined };

/** The prompt asking for a final message valid against `schema`; `invalid_input` for a schema that does not compile. */
export function outputRequestPrompt(text: string, schema: JsonSchema): string {
  try {
    validatorOf(schema);
  } catch (error) {
    throw new EngineError("invalid_input", `The output schema is no valid JSON Schema: ${messageOf(error)}`);
  }
  return `${text}${INSTRUCTIONS_SEPARATOR}${instructionsOf(schema)}`;
}

/** `text` without the instructions `outputRequestPrompt` appended, and the schema they hold. */
export function splitOutputRequest(text: string): OutputRequest {
  const unrequested = { text, schema: undefined };
  const openingAt = text.lastIndexOf(`${INSTRUCTIONS_SEPARATOR}${INSTRUCTIONS_OPENING}\n`);
  if (openingAt === -1 || !text.endsWith(`\n${INSTRUCTIONS_CLOSING}`)) return unrequested;
  const schemaStart = openingAt + INSTRUCTIONS_SEPARATOR.length + INSTRUCTIONS_OPENING.length + 1;
  const schemaEnd = text.length - INSTRUCTIONS_CLOSING.length - 1;
  const schema = schemaOf(text.slice(schemaStart, schemaEnd));
  return schema === undefined ? unrequested : { text: text.slice(0, openingAt), schema };
}

/**
 * The result of completed turn `turn` that asked for `schema`, from its last non-blank assistant text.
 *
 * `finalText` `undefined`: the turn gave no assistant text.
 */
export function structuredResultOf(
  turn: TurnId,
  schema: JsonSchema,
  finalText: string | undefined,
  usage: TurnUsage,
): TurnResult {
  if (finalText === undefined) {
    return { status: "failed", reason: "output_missing", message: `Turn ${turn} ended without assistant text to read the output from` };
  }
  const output = outputOf(finalMessageJson(finalText), schema);
  if ("problem" in output) {
    return { status: "failed", reason: "output_invalid", message: `Turn ${turn} ended with text that is not JSON valid against its schema: ${output.problem}` };
  }
  return { status: "completed", output: output.value, usage };
}

function instructionsOf(schema: JsonSchema): string {
  return [INSTRUCTIONS_OPENING, JSON.stringify(schema), INSTRUCTIONS_CLOSING].join("\n");
}

/** The schema of the instructions' schema line; `undefined` when the line is none `instructionsOf` writes. */
function schemaOf(schemaLine: string): JsonSchema | undefined {
  if (schemaLine.includes("\n")) return undefined;
  try {
    const value: unknown = JSON.parse(schemaLine);
    const isObject = typeof value === "object" && value !== null && !Array.isArray(value);
    return isObject ? (value as JsonSchema) : undefined;
  } catch {
    return undefined;
  }
}

/** The JSON text of a final message: trimmed, with one enclosing markdown code fence removed. */
function finalMessageJson(text: string): string {
  const trimmed = text.trim();
  const fenced = ENCLOSING_CODE_FENCE.exec(trimmed);
  return fenced === null ? trimmed : fenced[1]!.trim();
}

/** The value of `jsonText` when it is valid against `schema`, else why it is not. */
function outputOf(jsonText: string, schema: JsonSchema): { value: Json } | { problem: string } {
  let value: Json;
  try {
    value = JSON.parse(jsonText) as Json;
  } catch (error) {
    return { problem: messageOf(error) };
  }
  try {
    const validation = validatorOf(schema)(value);
    return validation.valid ? { value } : { problem: validation.errorMessage };
  } catch (error) {
    // Only a hand-written file can hold a schema that does not compile: `outputRequestPrompt` refuses one.
    return { problem: `its schema does not compile: ${messageOf(error)}` };
  }
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function validatorOf(schema: JsonSchema): JsonSchemaValidator<Json> {
  const schemaText = JSON.stringify(schema);
  const known = validatorsBySchemaText.get(schemaText);
  if (known !== undefined) return known;
  const compiled = validator.getValidator<Json>(schema);
  validatorsBySchemaText.set(schemaText, compiled);
  return compiled;
}
