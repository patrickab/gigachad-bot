// The app's own page: asks for the explorer server's address, stores it and replaces itself with the explorer page.
// - Served from the app's bundle (tauri://localhost); `?change` (the menu's "Change server address") shows the
//   prompt with the stored address instead of opening it
// - Leaves the window with `location.replace`, so this page is no history entry behind the explorer
// - Calls the Rust commands of src/main.rs through the injected `__TAURI_INTERNALS__` (no npm package); before an
//   address is chosen it makes no request to any server
import { normalizeServerAddress } from "./address.ts";

interface TauriInternals {
  invoke(command: string, args?: Record<string, unknown>): Promise<unknown>;
}

const tauri = (window as Window & { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;
const form = document.querySelector<HTMLFormElement>("#address-form")!;
const input = document.querySelector<HTMLInputElement>("#address")!;
const message = document.querySelector<HTMLParagraphElement>("#message")!;

async function invoke(command: string, args?: Record<string, unknown>): Promise<unknown> {
  if (tauri === undefined) throw new Error("This page runs only inside the repo-map explorer app");
  return tauri.invoke(command, args);
}

function showPrompt(address: string, problem: string): void {
  input.value = address;
  message.textContent = problem;
  form.hidden = false;
  input.focus();
}

/** Open `address` in the window, or show the prompt with why it cannot be reached. */
async function openServer(address: string): Promise<void> {
  form.hidden = true;
  message.textContent = `Connecting to ${address} …`;
  try {
    await invoke("check_server_reachable", { address });
  } catch (error) {
    showPrompt(address, `Could not reach ${address}: ${String(error)}`);
    return;
  }
  location.replace(address);
}

async function submitAddress(event: SubmitEvent): Promise<void> {
  event.preventDefault();
  let address: string;
  try {
    address = normalizeServerAddress(input.value);
  } catch (error) {
    message.textContent = (error as Error).message;
    return;
  }
  await invoke("save_server_address", { address });
  await openServer(address);
}

async function start(): Promise<void> {
  form.addEventListener("submit", (event) => {
    submitAddress(event).catch((error) => (message.textContent = String(error)));
  });
  const storedAddress = (await invoke("stored_server_address")) as string | null;
  const isChangeRequested = new URLSearchParams(location.search).has("change");
  if (storedAddress === null || isChangeRequested) {
    showPrompt(storedAddress ?? "", "");
    return;
  }
  await openServer(storedAddress);
}

start().catch((error) => showPrompt("", String(error)));
