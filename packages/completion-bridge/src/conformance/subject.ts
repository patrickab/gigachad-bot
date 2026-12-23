// What the conformance suite runs against: an adapter over a stubbed provider that the suite scripts and observes.
// - The seam between the suite (this directory) and each adapter's stub (`test/pi`, `test/omp`); types only.
// - `refuse` and `break` fail as the real provider behind the adapter does, so the adapter's own mapping is what is tested.
// - A subject reaches loopback at most: no `omp` binary, model, login or network.
import type { Completer, ThinkingLevel } from "../index";

/** What the stubbed provider does with the next completion call. */
export type ProviderStep =
  /** Answers in full: reasoning first, then text, then tool calls. */
  | { type: "answer"; reasoning?: string; text?: string; toolCalls?: { id: string; name: string; arguments: Record<string, unknown> }[] }
  /** Refuses with an HTTP status before any output. */
  | { type: "refuse"; status: number; message: string }
  /** Streams `text`, then fails. */
  | { type: "break"; text: string; message: string }
  /** Outputs `text` when given, then nothing more until the call is cancelled. */
  | { type: "hang"; text?: string };

/** One completion call as the provider received it, behind the adapter. */
export type ProviderCall = {
  /** Base64 data of every image, in message order. */
  images: string[];
  thinkingLevel: ThinkingLevel | undefined;
  /** Names of the tools offered. */
  tools: string[];
  /** Results of earlier tool calls sent back in. */
  toolResults: { toolCallId: string; text: string }[];
  /** Resolves once the provider sees the call cancelled; never rejects. */
  cancelled: Promise<void>;
};

export type RunningSubject = {
  completer: Completer;
  /** An `anthropic/<id>` model that reasons (at least level `high`), takes images and calls tools. */
  model: string;
  /** Queues the steps, one per call. */
  script(...steps: ProviderStep[]): void;
  /** Every call received so far, oldest first. */
  calls: ProviderCall[];
  /** Closes the completer and ends the stub. */
  close(): Promise<void>;
};

export type ConformanceSubject = { name: string; start(): Promise<RunningSubject> };
