/**
 * Inert laboratory: the public build replaces `./index` with this file.
 * The document is shown as produced; no research tool is rendered or sent.
 */
import type { LabArgs, LabState } from './types'

export type { LabArgs, LabState, RevealedEntity } from './types'

const none = () => null

export function useLab({ document }: LabArgs): LabState {
  return {
    enabled: false,
    effectiveDocument: document,
    revealedReplacements: [],
    revealUnavailable: false,
    resetProjection: () => {},
    showHeat: false,
    showProbabilities: false,
    toolbar: null,
    panel: null,
    overlay: none,
    settingsSection: none,
    settingsPayload: none,
  }
}
