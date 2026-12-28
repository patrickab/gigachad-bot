// Reads a tool server's event stream for its tests, one event at a time, comments left out.
export type StreamEvent = { id?: string; event: string; data: unknown };

export function eventReader(response: Response) {
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  return {
    async next(): Promise<StreamEvent> {
      while (true) {
        const end = buffer.indexOf("\n\n");
        if (end === -1) {
          const chunk = await reader.read();
          if (chunk.done) throw new Error("The event stream ended");
          buffer += chunk.value;
          continue;
        }
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        if (block.startsWith(":")) continue;
        const fields = Object.fromEntries(block.split("\n").map((line) => line.split(/: (.*)/s, 2)));
        return { ...fields, data: JSON.parse(fields.data) };
      }
    },
    cancel: () => reader.cancel(),
  };
}
