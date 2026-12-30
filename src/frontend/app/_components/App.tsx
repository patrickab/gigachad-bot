// The whole app: the shell inside the providers every tab shares.
"use client"

import { ProjectProvider } from "@/contexts/ProjectContext"
import { SettingsProvider } from "@/contexts/SettingsContext"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { StartupReadProvider } from "@/contexts/StartupReadContext"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { AppShell } from "@/app/_components/AppShell"
import { ReplacedTexts } from "@/features/editor/ReplacedTexts"

export function App() {
  return (
    <ErrorBoundary fullscreen resetLabel="Reload">
      <StartupReadProvider>
        <SettingsProvider>
          <ProjectProvider>
            <UndoDeleteProvider>
              <div id="main-content" className="h-dvh">
                <AppShell />
              </div>
              <ReplacedTexts />
            </UndoDeleteProvider>
          </ProjectProvider>
        </SettingsProvider>
      </StartupReadProvider>
    </ErrorBoundary>
  )
}
