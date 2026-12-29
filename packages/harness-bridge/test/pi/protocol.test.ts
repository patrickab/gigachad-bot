import { expect, test } from "bun:test";

import { servedMethods } from "../../src/pi/wire/operations";
import { decodeFrameOrNull, encodeFrame, LineSplitter, PROTOCOL_VERSION, type ServiceFrame } from "../../src/pi/wire/protocol";

test.each<{ name: string; chunks: string[]; linesPerChunk: string[][] }>([
  { name: "a line across several chunks", chunks: ["al", "ph", "a\n"], linesPerChunk: [[], [], ["alpha"]] },
  { name: "a line end in a chunk of its own", chunks: ["alpha", "\n"], linesPerChunk: [[], ["alpha"]] },
  { name: "several lines in one chunk", chunks: ["alpha\nbeta\ngamma\n"], linesPerChunk: [["alpha", "beta", "gamma"]] },
  { name: "a chunk that ends one line and starts another", chunks: ["al", "pha\nbeta\nga", "mma\n"], linesPerChunk: [[], ["alpha", "beta"], ["gamma"]] },
  { name: "empty lines", chunks: ["\n\nalpha\n", "\n", "\nbeta\n\n"], linesPerChunk: [["alpha"], [], ["beta"]] },
  { name: "an empty chunk inside a line", chunks: ["al", "", "pha\n"], linesPerChunk: [[], [], ["alpha"]] },
  { name: "a partial last line", chunks: ["alpha\nbe", "ta"], linesPerChunk: [["alpha"], []] },
])("splits $name", ({ chunks, linesPerChunk }) => {
  const splitter = new LineSplitter();

  expect(chunks.map((chunk) => splitter.push(chunk))).toEqual(linesPerChunk);
});

test("yields the same lines wherever the text is cut", () => {
  const text = "alpha\n\nbeta\ngamma\n";

  for (let firstCut = 0; firstCut <= text.length; firstCut++) {
    for (let secondCut = firstCut; secondCut <= text.length; secondCut++) {
      const splitter = new LineSplitter();
      const chunks = [text.slice(0, firstCut), text.slice(firstCut, secondCut), text.slice(secondCut)];

      expect(chunks.flatMap((chunk) => splitter.push(chunk))).toEqual(["alpha", "beta", "gamma"]);
    }
  }
});

test.each<{ name: string; output: unknown }>([
  { name: "byte arrays", output: { image: new Uint8Array([0, 10, 127, 255]), nested: [{ empty: new Uint8Array() }] } },
  { name: "no byte arrays", output: { title: "alpha\nbeta", items: [1, null, true] } },
])("a frame with $name decodes to the same values", ({ output }) => {
  const frame: ServiceFrame = { kind: "result", id: 1, output };

  expect(decodeFrameOrNull<ServiceFrame>(encodeFrame(frame))).toEqual(frame);
});

/**
 * The methods of protocol version `RECORDED_VERSION`, by the part of the name before the dot. Add a new method here. When
 * one goes, raise `PROTOCOL_VERSION` and `RECORDED_VERSION`: else a running older client waits forever for a newer service.
 */
const RECORDED_VERSION = 9;
const RECORDED_METHODS = {
  checkpoints: "list removeTurn rewind",
  commands: "list run",
  context: "breakdown inject injectOnce usage",
  dialogs: "answer pending",
  pi: "harnesses",
  runUsage: "next",
  sessions: "archive btw create currentCursor delete fork get image list modelRequests moveSession moveSessionReadOnly pin rename requireDeletable resourceUsage search setAgent setModel setVisibility transcript",
  stepHooks: "decide isHooked next",
  toolHooks: "decide isGated next",
  turns: "await interrupt pending send sendOnce sentTurn sessionUsage steerPending takeBackPending",
};

test("a method is only removed with a new protocol version", () => {
  const recorded = Object.entries(RECORDED_METHODS).flatMap(([group, names]) => names.split(" ").map((name) => `${group}.${name}`));

  expect(PROTOCOL_VERSION).toBe(RECORDED_VERSION);
  expect(servedMethods().toSorted()).toEqual(recorded.toSorted());
});
