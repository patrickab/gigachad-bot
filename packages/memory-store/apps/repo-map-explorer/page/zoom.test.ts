// Tests the zoom the app's keys and Ctrl+wheel ask for, and the fallback for a stored zoom (contract explorer-app).
import { describe, expect, test } from "bun:test";
import { DEFAULT_ZOOM, zoomForKey, zoomForWheel, zoomFromStored } from "./zoom.ts";

const ctrl = { ctrlKey: true, metaKey: false, altKey: false };

describe("zoomForKey", () => {
  test.each([
    [{ ...ctrl, key: "=" }, 1, 1.1],
    [{ ...ctrl, key: "+", code: "Equal" }, 1, 1.1],
    [{ ...ctrl, key: "+", code: "NumpadAdd" }, 1, 1.1],
    [{ ...ctrl, key: "-" }, 1, 0.9],
    [{ ...ctrl, key: "_", code: "Minus" }, 1, 0.9],
    [{ ...ctrl, key: "0" }, 2, DEFAULT_ZOOM],
    [{ ...ctrl, key: "=" }, 3, 3],
    [{ ...ctrl, key: "-" }, 0.5, 0.5],
    [{ ...ctrl, key: "=" }, 2.95, 3],
    [{ ...ctrl, key: "a" }, 1, null],
    [{ ...ctrl, ctrlKey: false, key: "=" }, 1, null],
    [{ ...ctrl, altKey: true, key: "=" }, 1, null],
    [{ ...ctrl, altKey: true, key: "0" }, 1, null],
  ])("%p at %p gives %p", (event, current, expected) => {
    expect(zoomForKey(event, current)).toBe(expected);
  });
});

describe("zoomForWheel", () => {
  test.each([
    [{ ctrlKey: true, deltaY: -100 }, 1, 1.1],
    [{ ctrlKey: true, deltaY: 100 }, 1, 0.9],
    [{ ctrlKey: true, deltaY: -1 }, 3, 3],
    [{ ctrlKey: true, deltaY: 1 }, 0.5, 0.5],
    [{ ctrlKey: true, deltaY: 0 }, 1, null],
    [{ ctrlKey: false, deltaY: -100 }, 1, null],
  ])("%p at %p gives %p", (event, current, expected) => {
    expect(zoomForWheel(event, current)).toBe(expected);
  });
});

describe("zoomFromStored", () => {
  test.each([
    ["1.5", 1.5],
    ["0.5", 0.5],
    ["3", 3],
    ["0.4", DEFAULT_ZOOM],
    ["3.1", DEFAULT_ZOOM],
    ["", DEFAULT_ZOOM],
    ["big", DEFAULT_ZOOM],
    [null, DEFAULT_ZOOM],
  ])("%p gives %p", (stored, expected) => {
    expect(zoomFromStored(stored)).toBe(expected);
  });
});
