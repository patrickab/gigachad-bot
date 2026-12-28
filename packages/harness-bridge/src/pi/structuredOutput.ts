// Structured output of a turn: writes the prompt that asks the agent for a final message of JSON matching a schema,
// finds that request in a stored message again and reads the JSON from the turn's final text.
import { AjvJsonSchemaValidator } from "@modelcontextprotocol/sdk/validation/ajv";
import type { JsonSchemaValidator } from "@modelcontextprotocol/sdk/validation/types";
import { EngineError, type Json, type JsonSchema, type TurnId, type TurnResult, type TurnUsage } from "harness-bridge";
import { isPlainObject } from "../values";

// Stored messages are recognised by this wording: a change of it leaves the requests of existing sessions unread.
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

export type OutputRequest = { text: string; schema: JsonSchema | undefined };

/** `text` with the request for JSON matching `schema`; `invalid_input` for a schema that does not compile. */
export function outputRequestPrompt(text: string, schema: JsonSchema): string {
  try {
    validatorOf(schema);
  } catch (error) {
    throw new EngineError("invalid_input", `The output schema is no valid JSON Schema: ${messageOf(error)}`);
  }
  return `${text}${INSTRUCTIONS_SEPARATOR}${instructionsOf(schema)}`;
}

/** Undoes `outputRequestPrompt`; text without a request comes back as it is. */
export function splitOutputRequest(text: string): OutputRequest {
  const unrequested = { text, schema: undefined };
  const openingAt = text.lastIndexOf(`${INSTRUCTIONS_SEPARATOR}${INSTRUCTIONS_OPENING}\n`);
  if (openingAt === -1 || !text.endsWith(`\n${INSTRUCTIONS_CLOSING}`)) return unrequested;
  const schemaStart = openingAt + INSTRUCTIONS_SEPARATOR.length + INSTRUCTIONS_OPENING.length + 1;
  const schemaEnd = text.length - INSTRUCTIONS_CLOSING.length - 1;
  const schema = schemaOf(text.slice(schemaStart, schemaEnd));
  return schema === undefined ? unrequested : { text: text.slice(0, openingAt), schema };
}

/** The result of a completed turn that asked for `schema`; `finalText` is `undefined` when the agent wrote none. */
export function structuredResultOf(
  turn: TurnId,
  schema: JsonSchema,
  finalText: string | undefined,
  usage: TurnUsage,
): TurnResult {
  if (finalText === undefined) {
    return { status: "failed", reason: "output_missing", message: `Turn ${turn} ended without assistant text to read the output from` };
  }
  const output = outputOf(finalText, schema);
  if ("problem" in output) {
    return { status: "failed", reason: "output_invalid", message: `Turn ${turn} ended with text that is not JSON valid against its schema: ${output.problem}` };
  }
  return { status: "completed", output: output.value, usage };
}

function instructionsOf(schema: JsonSchema): string {
  return [INSTRUCTIONS_OPENING, JSON.stringify(schema), INSTRUCTIONS_CLOSING].join("\n");
}

function schemaOf(schemaLine: string): JsonSchema | undefined {
  if (schemaLine.includes("\n")) return undefined;
  try {
    const value: unknown = JSON.parse(schemaLine);
    return isPlainObject(value) ? (value as JsonSchema) : undefined;
  } catch {
    return undefined;
  }
}

function finalMessageJson(text: string): string {
  const trimmed = text.trim();
  const fenced = ENCLOSING_CODE_FENCE.exec(trimmed);
  return fenced === null ? trimmed : fenced[1]!.trim();
}

/** The JSON value of a final message when it is valid against `schema`, else why it is not. */
export function outputOf(finalText: string, schema: JsonSchema): { value: Json } | { problem: string } {
  let value: Json;
  try {
    value = JSON.parse(finalMessageJson(finalText)) as Json;
  } catch (error) {
    return { problem: messageOf(error) };
  }
  try {
    const validation = validatorOf(schema)(value);
    return validation.valid ? { value } : { problem: validation.errorMessage };
  } catch (error) {
    // Only a hand-written file holds a schema that does not compile: a prompt with one is refused.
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
