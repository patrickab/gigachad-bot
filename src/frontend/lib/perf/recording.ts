// Whether this page load records at all: on only for the app's page and the phone's frame, see `startPageRecording`.
let isOn = false

export function turnRecordingOn(): void {
  isOn = true
}

export function isRecording(): boolean {
  return isOn
}
