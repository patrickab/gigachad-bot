// Whether this page load records performance at all; off until turned on.
let isOn = false

export function turnRecordingOn(): void {
  isOn = true
}

export function isRecording(): boolean {
  return isOn
}
