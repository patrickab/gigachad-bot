// The `request_secret` and `list_secrets` tools: an agent gets a handle or names to use a secret, never its value.
import type { Json } from "harness-bridge";
import type { Tool } from "harness-bridge/tools";
import { errorMessage } from "../json.ts";
import type { ToolDeps, ToolFactory } from "./deps";

const SECRET_NAME_PATTERN = "^[A-Z_][A-Z0-9_]*$";

export const secretTools: ToolFactory = (deps) => [requestSecretTool(deps), listSecretsTool(deps)];

function requestSecretTool(deps: ToolDeps): Tool {
  return {
    name: "request_secret",
    description:
      "Ask the user for a secret and wait for the answer. Returns a handle, never the value: pass it to `terminal` " +
      "`start` in `secrets` as {ENV_VAR: handle}, and the process gets the value as that environment variable.",
    inputSchema: {
      type: "object",
      properties: {
        name: { type: "string", description: "What the secret is, e.g. GITHUB_TOKEN" },
        purpose: { type: "string", description: "Why it is needed, shown to the user" },
      },
      required: ["name", "purpose"],
    },
    async call(input, context) {
      const { name, purpose } = input;
      if (typeof name !== "string" || typeof purpose !== "string" || !name || !purpose) {
        return { text: "request_secret needs a non-empty `name` and `purpose`.", isError: true };
      }
      let answer: Awaited<ReturnType<ToolDeps["secrets"]["request"]>>;
      try {
        answer = await deps.secrets.request(context.session, name, purpose, context.signal);
      } catch (error) {
        const reason = errorMessage(error);
        return { text: `Secret requests are not available in this session (only in a gigachad thread): ${reason}`, isError: true };
      }
      if ("declined" in answer) return { text: `The user declined to provide ${name}.`, isError: true };
      return {
        text:
          `The user provided ${name}. Handle: ${answer.handle}. Use it as \`terminal\` \`start\` ` +
          `\`secrets: {"<ENV_VAR>": "${answer.handle}"}\`; the value is never shown to you.`,
      };
    },
  };
}

function listSecretsTool(deps: ToolDeps): Tool {
  return {
    name: "list_secrets",
    description:
      "List the names of the secrets this role may use. Pass a name in `terminal` `start` `secrets` as " +
      "{ENV_VAR: name}. Never returns values.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    async call(_input, context) {
      const names = await deps.secrets.allowedNames(context.role);
      if (names.length === 0) return { text: "No secrets are allow-listed for this role." };
      return { text: names.join("\n") };
    },
  };
}
