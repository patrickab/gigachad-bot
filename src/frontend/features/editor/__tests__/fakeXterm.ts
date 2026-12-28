// The stand-in for xterm's `Terminal`, which needs a canvas jsdom lacks: it draws nothing and records the key handler.

export class FakeTerminal {
  /** The handler the latest terminal attached. */
  static keyHandler: ((event: KeyboardEvent) => boolean) | null = null

  rows = 24
  cols = 80
  options = {}
  parser = { registerOscHandler() {} }
  loadAddon() {}
  onData() {}
  onBinary() {}
  onResize() {}
  attachCustomKeyEventHandler(handler: (event: KeyboardEvent) => boolean) { FakeTerminal.keyHandler = handler }
  open() {}
  write() {}
  resize() {}
  focus() {}
  dispose() {}
}
