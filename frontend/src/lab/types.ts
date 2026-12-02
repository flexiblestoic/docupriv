/**
 * Contract between the application and the optional laboratory tools.
 *
 * The application only talks to `useLab` (from `./index`). The lab edition provides the
 * research tools behind it; the public build uses `./stub`, which returns an inert state
 * (no toolbar, no overlay, the document unchanged).
 */
import type { ReactNode } from 'react'
import type { NormalizedConfig, NormalizedDocument } from '../bridge/normalize'
import type { Notice } from '../components/Notices'

export interface LabArgs {
  config: NormalizedConfig | null
  document: NormalizedDocument | null
  selectedFile: string
  settingsBusy: boolean
  saveConfiguration: (payload: Record<string, unknown>, success: string) => Promise<boolean>
  notify: (kind: Notice['kind'], text: string) => void
  /** Switch the original pane to the annotated view (heatmap and probabilities live there). */
  showAnnotated: () => void
}

/** An entity the preview leaves in clear text, to be confirmed in the produced file. */
export interface RevealedEntity {
  original: string
  label: string
}

export interface LabState {
  /** Laboratory tools are available (lab edition) and switched on by the user. */
  enabled: boolean
  /** Document to display: the produced file, or a preview modulated by the laboratory tools. */
  effectiveDocument: NormalizedDocument | null
  revealedReplacements: RevealedEntity[]
  revealUnavailable: boolean
  resetProjection: () => void
  showHeat: boolean
  showProbabilities: boolean
  toolbar: ReactNode
  panel: ReactNode
  overlay: (exportBlocked: boolean) => ReactNode
  /** Extra fields inside the settings form (rendered while the dialog is open). */
  settingsSection: (open: boolean) => ReactNode
  /** Extra settings read from the submitted form, or `null` to send only the essentials. */
  settingsPayload: (form: FormData) => Record<string, unknown> | null
}
