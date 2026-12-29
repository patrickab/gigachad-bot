// What an agent reads of a message of its pools, and the one line people see of it.
import type { Address, PoolMessage, PoolOwner } from "./types";

const MAX_SUMMARY_LENGTH = 500;

/** The call that answers `question`; undefined: `reply` of the pools' own tool. */
export type AnsweringCall = (question: PoolMessage) => string | undefined;

export type AgentText = { text: string; summary: string };

/** `text`: the whole message with sender, pool, data and how to answer. `summary`: one line of 1 to 500 characters for people. */
export async function agentText(message: PoolMessage, options: { toolName: string; owner: PoolOwner; answeringCall?: AnsweringCall }): Promise<AgentText> {
  // `from` of a returned message is the address that never received the original.
  const other = await memberLabel(options.owner, message, message.from);
  const data = message.data === undefined ? [] : [`Data:\n${JSON.stringify(message.data, null, 2)}`];
  const paragraphs = [heading(message, other), message.text, ...data, ...advice(message, options)];
  return { text: paragraphs.join("\n\n"), summary: summaryLine(message, other) };
}

/** Name and address; the address alone when the owner cannot tell the name, so that no message is held back. */
async function memberLabel(owner: PoolOwner, message: PoolMessage, address: Address): Promise<string> {
  try {
    const members = await owner.members(message.pool, message.to);
    const name = members.find((member) => member.address === address)?.name;
    return name ? `${name} (${address})` : address;
  } catch {
    return address;
  }
}

function heading(message: PoolMessage, other: string): string {
  const origin = `from ${other} in pool "${message.pool}"`;
  switch (message.kind) {
    case "message":
      return `Message ${message.id} ${origin}:`;
    case "question":
      return `Question ${message.id} ${origin}:`;
    case "answer":
      return `Answer ${message.id} to your question ${message.question} ${origin}:`;
    case "returned":
      return `Returned ${message.id}: your message ${message.original} never reached ${other} in pool "${message.pool}". Its text:`;
  }
}

function advice(message: PoolMessage, { toolName, answeringCall }: { toolName: string; answeringCall?: AnsweringCall }): string[] {
  if (message.kind === "question") {
    const asker =
      message.default === null
        ? "The asker gave no default and may be paused until you answer."
        : `Until you answer, the asker goes on with: ${message.default}`;
    const call = answeringCall?.(message) ?? `${toolName}({action: "reply", messageId: "${message.id}", message: "..."})`;
    return [asker, `To answer, use ${call}`];
  }
  if (message.kind === "returned") {
    const successor =
      message.inCharge === null
        ? "Nobody is in charge in its place, so do not send it again."
        : `${message.inCharge} is in charge now: if it still matters, send it there with ${toolName}({action: "send", to: "${message.inCharge}", message: "..."}).`;
    return [`${successor} A question among these gets no answer.`];
  }
  return [];
}

function summaryLine(message: PoolMessage, other: string): string {
  const kinds = { message: "Message from", question: "Question from", answer: "Answer from", returned: "Returned, never reached" };
  const line = `${kinds[message.kind]} ${other}: ${message.text}`.replace(/\s+/g, " ").trim();
  return line.length <= MAX_SUMMARY_LENGTH ? line : `${line.slice(0, MAX_SUMMARY_LENGTH - 1)}…`;
}
