// Which environment variables are handed on to agents' commands and which are withheld.
import { describe, expect, test } from "bun:test";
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
  ])("withholds %s", (name) => {
    expect(isHandedOn(name)).toBe(false);
  });

  test.each(["PATH", "FACTORY_TASK", "GIT_AUTHOR_NAME", "GIT_CONFIG_KEY_0", "GENAI_HOST_TOKEN_FILE"])(
    "hands on %s",
    (name) => {
      expect(isHandedOn(name)).toBe(true);
    },
  );
});

test("handedOnEnvironment keeps only the handed-on variables", () => {
  const environment = { PATH: "/usr/bin", OPENAI_API_KEY: "made-up", FACTORY_TASK: "task-1" };

  expect(handedOnEnvironment(environment)).toEqual({ PATH: "/usr/bin", FACTORY_TASK: "task-1" });
});
