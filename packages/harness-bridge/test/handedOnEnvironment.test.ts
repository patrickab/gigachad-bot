// Which environment variables are handed on to agents' commands and which are withheld.
import { describe, expect, test } from "bun:test";
import { appendFile, cp, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { handedOnEnvironment, isHandedOn } from "harness-bridge/handed-on-environment";

describe("isHandedOn", () => {
  test.each([
    "GEMINI_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "PI_GATEWAY_TOKEN",
    "GIGACHAD_DATABASE_URL",
    "POSTGRES_PASSWORD_PROD",
    "PGPASSWORD",
    "SSH_CUBE_1",
    "GIGACHAD_client_secret",
    "QT_MADE_UP_TOKEN",
  ])("withholds %s", (name) => {
    expect(isHandedOn(name)).toBe(false);
  });

  test.each([
    "PATH",
    "FACTORY_TASK",
    "GIT_AUTHOR_NAME",
    "GIT_CONFIG_KEY_0",
    "GENAI_HOST_TOKEN_FILE",
    "HYPRLAND_INSTANCE_SIGNATURE",
    "QT_QPA_PLATFORM",
  ])("hands on %s", (name) => {
    expect(isHandedOn(name)).toBe(true);
  });
});

// A running Pi service is replaced only when this fingerprint changes.
test("an edit of the allow-list changes the Pi service's source fingerprint", async () => {
  const copy = await mkdtemp(join(tmpdir(), "harness-sources-"));
  try {
    await cp(fileURLToPath(new URL("../src", import.meta.url)), copy, { recursive: true });
    const { readSourceFingerprint } = await import(join(copy, "pi/wire/sourceFingerprint.ts"));
    const before = readSourceFingerprint();

    await appendFile(join(copy, "handedOnEnvironment.json"), "\n");

    expect(readSourceFingerprint()).not.toBe(before);
  } finally {
    await rm(copy, { recursive: true, force: true });
  }
});

test("handedOnEnvironment keeps only the handed-on variables", () => {
  const environment = { PATH: "/usr/bin", OPENAI_API_KEY: "made-up", FACTORY_TASK: "task-1" };

  expect(handedOnEnvironment(environment)).toEqual({ PATH: "/usr/bin", FACTORY_TASK: "task-1" });
});
