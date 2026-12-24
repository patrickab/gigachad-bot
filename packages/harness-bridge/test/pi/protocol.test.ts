// The wire format of the Pi service without a socket: how text chunks become lines, and that byte arrays survive a frame.
import { expect, test } from "bun:test";

import { decodeFrameOrNull, encodeFrame, LineSplitter, type ServiceFrame } from "../../src/pi/service/protocol";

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
