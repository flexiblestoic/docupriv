import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { LoaderCircle } from 'lucide-react'
import { bridge } from './bridge'
import type { Config, DocumentDetails } from './bridge'
import {
  normalizeConfig,
  normalizeDocumentDetails,
  normalizeFiles as normalizeFileList,
  normalizeProcessResult,
  normalizeProjects,
  type NormalizedCluster,
  type NormalizedConfig,
  type NormalizedDocument,
  type NormalizedFile,
  type NormalizedProject,
} from './bridge/normalize'
import { AnonymizedPane } from './components/AnonymizedPane'
import { type ArbitrationItem } from './components/ArbitrationQueue'
import { ConfirmDialog } from './components/ConfirmDialog'
import { IrreversibleConfirmDialog } from './components/IrreversibleConfirmDialog'
import { EntityDrawer } from './components/EntityDrawer'
import { ErrorBoundary } from './components/ErrorBoundary'
import { DocumentHeader } from './components/DocumentHeader'
import { Notices, type Notice } from './components/Notices'
import { OriginalPane } from './components/OriginalPane'
import { ProjectDialog } from './components/ProjectDialog'
import { RenameProjectDialog } from './components/RenameProjectDialog'
import { HeatPopover, PillPopover, SelectionPopover } from './components/ReviewPopovers'
import { type HtmlAction } from './components/SafeHtml'
import { SettingsDialog } from './components/SettingsDialog'
import { StatusBar } from './components/StatusBar'
import { Sidebar } from './components/Sidebar'
import { copyText } from './lib/clipboard'
import { markdownToSafeHtml, markdownWithHighlightsToSafeHtml, pillsToSafeHtml, preparePillPlaceholders, type OriginalHighlight } from './lib/markdown'
import { Button } from './components/ui/button'
import { useLab } from './lab'
import './styles/globals.css'

type WorkspaceState = 'loading' | 'ready' | 'error'
type DocumentState = 'idle' | 'loading' | 'ready' | 'error'
type ConfirmKind = 'delete-project' | 'irreversible-process' | 'definitive-export' | 'apply-projection' | 'reveal-entity' | null

interface PopoverState {
  kind: 'selection' | 'pill' | 'heat'
  x: number
  y: number
  text: string
  token: string
  original: string | null
  label: string
  heat?: ArbitrationItem
}

function responseOk(value: unknown): boolean {
  return !(typeof value === 'object' && value !== null && 'ok' in value && (value as { ok?: unknown }).ok === false)
}

function responseError(value: unknown, fallback: string): string {
  if (typeof value === 'object' && value !== null && 'error' in value) {
    const error = (value as { error?: unknown }).error
    if (typeof error === 'string' && error) return error
  }
  return fallback
}

function errorMessage(cause: unknown, fallback: string): string {
  return cause instanceof Error && cause.message ? cause.message : fallback
}

function downloadText(text: string, filename: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown;charset=utf-8' }))
  const link = globalThis.document.createElement('a')
  link.href = url
  link.download = filename
  globalThis.document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

function App() {
  const [config, setConfig] = useState<NormalizedConfig | null>(null)
  const [projects, setProjects] = useState<NormalizedProject[]>([])
  const [files, setFiles] = useState<NormalizedFile[]>([])
  const [selectedFile, setSelectedFile] = useState('')
  const [rawDocument, setRawDocument] = useState<DocumentDetails | null>(null)
  const [workspaceState, setWorkspaceState] = useState<WorkspaceState>('loading')
  const [workspaceError, setWorkspaceError] = useState('')
  const [workspaceBusy, setWorkspaceBusy] = useState(false)
  const [documentState, setDocumentState] = useState<DocumentState>('idle')
  const [documentError, setDocumentError] = useState('')
  const [processing, setProcessing] = useState(false)
  const [busyAction, setBusyAction] = useState(false)
  const [settingsBusy, setSettingsBusy] = useState(false)
  const [settingsError, setSettingsError] = useState('')
  const [projectBusy, setProjectBusy] = useState(false)
  const [projectError, setProjectError] = useState('')
  const [notices, setNotices] = useState<Notice[]>([])
  const [showProjectDialog, setShowProjectDialog] = useState(false)
  const [showEntities, setShowEntities] = useState(false)
  const [showSettings, setShowSettings] = useState(false)
  const [exportBusy, setExportBusy] = useState(false)
  const [pendingDeleteProject, setPendingDeleteProject] = useState<NormalizedProject | null>(null)
  const [pendingRenameProject, setPendingRenameProject] = useState<NormalizedProject | null>(null)
  const [centerTab, setCenterTab] = useState<'groups' | 'arbitration'>('groups')
  const [originalView, setOriginalView] = useState<'annotated' | 'markdown'>('markdown')
  const [expandedClusters, setExpandedClusters] = useState<Record<string, boolean>>({})
  const [clusterFilter, setClusterFilter] = useState('')
  const [suggestionLabels, setSuggestionLabels] = useState<Record<string, string>>({})
  const [popover, setPopover] = useState<PopoverState | null>(null)
  const [confirm, setConfirm] = useState<ConfirmKind>(null)
  const [pendingReveal, setPendingReveal] = useState<NormalizedCluster | null>(null)

  const noticeId = useRef(0)
  const requestId = useRef(0)
  const configRef = useRef<NormalizedConfig | null>(null)
  configRef.current = config

  const notify = useCallback((kind: Notice['kind'], text: string) => {
    noticeId.current += 1
    const id = noticeId.current
    setNotices(current => [...current.slice(-3), { id, kind, text }])
  }, [])

  const dismissNotice = useCallback((id: number) => {
    setNotices(current => current.filter(notice => notice.id !== id))
  }, [])

  const document = useMemo(() => (rawDocument ? normalizeDocumentDetails(rawDocument as unknown) : null), [rawDocument])
  // Laboratory tools (lab edition); the public build ships an inert stub.
  const saveConfigurationRef = useRef<(payload: Record<string, unknown>, success: string) => Promise<boolean>>(async () => false)
  const lab = useLab({
    config,
    document,
    selectedFile,
    settingsBusy,
    saveConfiguration: (payload, success) => saveConfigurationRef.current(payload, success),
    notify,
    showAnnotated: () => setOriginalView('annotated'),
  })
  const effectiveDocument = lab.effectiveDocument

  // Aperçu non appliqué : le texte affiché diffère du fichier produit. Les
  // exports portent toujours sur le fichier produit et restent bloqués tant
  // que l'aperçu n'est ni appliqué ni annulé.
  const projectionPending = Boolean(document && effectiveDocument && effectiveDocument.anonymizedText !== document.anonymizedText)
  const revealUnavailable = lab.revealUnavailable

  const activeProject = useMemo(() => projects.find(project => project.active) ?? projects[0], [projects])
  const heatItems = useMemo<ArbitrationItem[]>(() => {
    if (!document) return []
    const combined: ArbitrationItem[] = [
      ...document.suspicions.map(item => ({ ...item, kind: 'suspicion' as const })),
      ...document.heatmap.map(item => ({ ...item, kind: 'heatmap' as const })),
    ]
    const seen = new Set<string>()
    return combined
      .filter(item => {
        const key = `${item.text}‖${item.label}‖${item.start ?? ''}‖${item.end ?? ''}`
        if (seen.has(key)) return false
        seen.add(key)
        return true
      })
      .sort((a, b) => (a.start ?? Number.MAX_SAFE_INTEGER) - (b.start ?? Number.MAX_SAFE_INTEGER) || a.text.localeCompare(b.text))
  }, [document])

  // Surlignage de l'original : masqué (spans appliqués au fichier produit) ou
  // laissé en clair (entité détectée qui ne recouvre aucun span appliqué).
  const highlights = useMemo<OriginalHighlight[]>(() => {
    if (!document?.hasResult) return []
    const text = document.originalText
    const masked: OriginalHighlight[] = document.audit.appliedSpans
      .filter(span => !span.original || text.slice(span.start, span.end) === span.original)
      .map(span => ({ start: span.start, end: span.end, kind: 'masked', title: `Masqué : ${span.token || span.label}` }))
    const overlaps = (start: number, end: number) => masked.some(span => start < span.end && end > span.start)
    const clear: OriginalHighlight[] = []
    for (const entity of document.audit.detectedEntities) {
      if (typeof entity.start !== 'number' || typeof entity.end !== 'number' || entity.end <= entity.start) continue
      if (entity.text && text.slice(entity.start, entity.end) !== entity.text) continue
      if (overlaps(entity.start, entity.end)) continue
      clear.push({ start: entity.start, end: entity.end, kind: 'clear', title: `Laissé en clair : ${entity.label}` })
    }
    return [...masked, ...clear]
  }, [document])

  const maskedCount = document ? (document.audit.appliedSpans.length || document.audit.replacementCount || 0) : 0
  const clearCount = highlights.filter(item => item.kind === 'clear').length

  const originalMarkdown = useMemo(() => {
    const doc = effectiveDocument ?? document
    if (!doc) return ''
    return highlights.length > 0 ? markdownWithHighlightsToSafeHtml(doc.originalText, highlights) : markdownToSafeHtml(doc.originalText)
  }, [effectiveDocument, document, highlights])

  const anonymizedHtml = useMemo(() => {
    const doc = effectiveDocument ?? document
    if (!doc?.hasResult) return ''
    const prepared = preparePillPlaceholders(doc.anonymizedText, doc.audit.replacements)
    return pillsToSafeHtml(markdownToSafeHtml(prepared.text), prepared.pills)
  }, [effectiveDocument, document])

  const refreshFiles = useCallback(async (silent = false) => {
    try {
      const raw = (await bridge.listInputFiles()) as unknown
      const normalized = normalizeFileList(raw)
      setFiles(normalized)
      return normalized
    } catch (cause) {
      const message = errorMessage(cause, 'Impossible d’actualiser les documents.')
      if (!silent) notify('error', message)
      throw new Error(message)
    }
  }, [notify])

  const loadWorkspace = useCallback(async () => {
    setWorkspaceState(current => (configRef.current ? current : 'loading'))
    setWorkspaceError('')
    setWorkspaceBusy(true)
    try {
      const [rawConfig, rawProjects] = await Promise.all([(bridge.getConfig() as Promise<unknown>), (bridge.listProjects() as Promise<unknown>)])
      const nextConfig = normalizeConfig(rawConfig, configRef.current)
      const nextProjects = normalizeProjects(rawProjects)
      setConfig(nextConfig)
      setProjects(nextProjects)
      const nextFiles = await refreshFiles(true)
      setSelectedFile(current => (nextFiles.some(file => file.name === current) ? current : ''))
      setWorkspaceState('ready')
    } catch (cause) {
      const message = errorMessage(cause, 'Impossible de charger le poste de travail.')
      setWorkspaceError(message)
      setWorkspaceState(configRef.current ? 'ready' : 'error')
      notify('error', message)
    } finally {
      setWorkspaceBusy(false)
    }
  }, [refreshFiles, notify])

  useEffect(() => {
    void loadWorkspace()
  }, [loadWorkspace])

  useEffect(() => {
    if (!selectedFile || !files.some(file => file.name === selectedFile)) {
      setRawDocument(null)
      setDocumentState('idle')
      setDocumentError('')
    }
  }, [selectedFile, files])

  const loadDocument = useCallback(async (filename: string) => {
    const id = requestId.current + 1
    requestId.current = id
    setSelectedFile(filename)
    setDocumentState('loading')
    setDocumentError('')
    setPopover(null)
    try {
      const raw = (await bridge.getDocumentDetails(filename)) as unknown
      if (requestId.current !== id) return
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Le document est illisible.'))
      setRawDocument(raw as DocumentDetails)
      setExpandedClusters({})
      setDocumentState('ready')
    } catch (cause) {
      if (requestId.current !== id) return
      const message = errorMessage(cause, 'Impossible de lire le document.')
      setRawDocument(null)
      setDocumentError(message)
      setDocumentState('error')
    }
  }, [])

  const applyDocumentResult = useCallback(async (operation: Promise<unknown>, success: string, filename?: string) => {
    const target = filename ?? selectedFile
    if (!target) return false
    setBusyAction(true)
    try {
      const raw = await operation
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Action impossible.'))
      setRawDocument(raw as DocumentDetails)
      setDocumentError('')
      setDocumentState('ready')
      await refreshFiles(true)
      setPopover(null)
      notify('info', success)
      return true
    } catch (cause) {
      const message = errorMessage(cause, 'Action impossible.')
      setDocumentError(message)
      notify('error', message)
      return false
    } finally {
      setBusyAction(false)
    }
  }, [selectedFile, refreshFiles, notify])

  const selectProject = useCallback(async (projectId: string) => {
    setWorkspaceBusy(true)
    try {
      const raw = (await bridge.switchProject(projectId)) as unknown
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Impossible de changer de projet.'))
      setSelectedFile('')
      setRawDocument(null)
      setDocumentState('idle')
      await loadWorkspace()
    } catch (cause) {
      notify('error', errorMessage(cause, 'Impossible de changer de projet.'))
    } finally {
      setWorkspaceBusy(false)
    }
  }, [loadWorkspace, notify])

  const createProject = useCallback(async (name: string, path: string) => {
    setProjectBusy(true)
    setProjectError('')
    try {
      const raw = (await bridge.createProject(name, path)) as unknown
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Impossible de créer le projet.'))
      setShowProjectDialog(false)
      notify('info', `Projet « ${name} » prêt.`)
      await loadWorkspace()
    } catch (cause) {
      setProjectError(errorMessage(cause, 'Impossible de créer le projet.'))
    } finally {
      setProjectBusy(false)
    }
  }, [loadWorkspace, notify])

  const renameProject = useCallback(async (name: string) => {
    const target = pendingRenameProject
    if (!target) return
    setProjectBusy(true)
    setProjectError('')
    try {
      const raw = (await bridge.renameProject(target.id, name)) as unknown
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Impossible de renommer le projet.'))
      setPendingRenameProject(null)
      notify('info', `Projet renommé en « ${name} ».`)
      await loadWorkspace()
    } catch (cause) {
      setProjectError(errorMessage(cause, 'Impossible de renommer le projet.'))
    } finally {
      setProjectBusy(false)
    }
  }, [pendingRenameProject, loadWorkspace, notify])

  const addDocuments = useCallback(async (picked: File[]) => {
    let added = 0
    let lastName = ''
    for (const file of picked) {
      try {
        const bytes = new Uint8Array(await file.arrayBuffer())
        let binary = ''
        for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
        const raw = (await bridge.addDocument(file.name, btoa(binary))) as unknown
        if (!responseOk(raw)) throw new Error(responseError(raw, `« ${file.name} » n’a pas pu être ajouté.`))
        added += 1
        lastName = (raw as { filename?: string }).filename ?? file.name
      } catch (cause) {
        notify('error', errorMessage(cause, `« ${file.name} » n’a pas pu être ajouté.`))
      }
    }
    if (added === 0) return
    notify('info', added === 1 ? `« ${lastName} » ajouté au projet.` : `${added} documents ajoutés au projet.`)
    await refreshFiles().catch(() => undefined)
  }, [notify, refreshFiles])

  const confirmDeleteProject = useCallback(async () => {
    const target = pendingDeleteProject
    if (!target) return
    setProjectBusy(true)
    try {
      const raw = (await bridge.deleteProject(target.id)) as unknown
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Impossible de supprimer le projet.'))
      setConfirm(null)
      setPendingDeleteProject(null)
      notify('info', `Projet « ${target.name} » retiré.`)
      if (target.id === activeProject?.id) {
        setSelectedFile('')
        setRawDocument(null)
      }
      await loadWorkspace()
    } catch (cause) {
      notify('error', errorMessage(cause, 'Impossible de supprimer le projet.'))
    } finally {
      setProjectBusy(false)
    }
  }, [pendingDeleteProject, activeProject, loadWorkspace, notify])

  const runProcess = useCallback(async () => {
    const file = files.find(item => item.name === selectedFile)
    if (!file) {
      notify('error', 'Sélectionnez un document avant de lancer le traitement.')
      return
    }
    if (!file.path) {
      notify('error', 'Chemin du document indisponible : actualisez la liste des documents.')
      return
    }
    setProcessing(true)
    setConfirm(null)
    try {
      const raw = (await bridge.processFile(file.path)) as unknown
      const result = normalizeProcessResult(raw)
      if (!result.ok) throw new Error(result.error || 'Le traitement a échoué.')
      if (result.warnings.length > 0) notify('warning', `Traitement terminé avec ${result.warnings.length} avertissement(s) : ${result.warnings[0]}`)
      notify('info', typeof result.entity_count === 'number' ? `${result.entity_count} entité(s) détectée(s).` : 'Traitement terminé.')
      await refreshFiles(true)
      await loadDocument(file.name)
    } catch (cause) {
      notify('error', errorMessage(cause, 'Le traitement a échoué.'))
    } finally {
      setProcessing(false)
    }
  }, [files, selectedFile, refreshFiles, loadDocument, notify])

  const toggleCluster = useCallback((key: string, action: 'mask' | 'ignore') => {
    if (!selectedFile) return
    void applyDocumentResult(
      bridge.toggleCluster(selectedFile, key, action) as Promise<unknown>,
      action === 'mask' ? 'Groupe masqué dans tout le document.' : 'Groupe ignoré dans tout le document.',
    )
  }, [selectedFile, applyDocumentResult])

  /** Révélation à la demande d'un groupe : liste blanche, annulable par « Masquer à nouveau ». */
  const revealCluster = useCallback(async (cluster: NormalizedCluster) => {
    if (!selectedFile) return
    await applyDocumentResult(
      bridge.toggleCluster(selectedFile, cluster.key, 'ignore') as Promise<unknown>,
      `« ${cluster.canonical} » est révélé dans le fichier produit. « Masquer à nouveau » annule la révélation.`,
    )
    setPendingReveal(null)
    setConfirm(null)
  }, [selectedFile, applyDocumentResult])

  const requestReveal = useCallback((cluster: NormalizedCluster) => {
    const irreversible = document?.outputMode === 'irreversible' || config?.mode === 'irreversible'
    if (!irreversible) { void revealCluster(cluster); return }
    setPendingReveal(cluster)
    setConfirm('reveal-entity')
  }, [document?.outputMode, config?.mode, revealCluster])

  const remaskCluster = useCallback((cluster: NormalizedCluster) => {
    if (!selectedFile) return
    void applyDocumentResult(
      bridge.toggleCluster(selectedFile, cluster.key, 'mask') as Promise<unknown>,
      `« ${cluster.canonical} » est de nouveau masqué.`,
    )
  }, [selectedFile, applyDocumentResult])

  const applyVariantDecision = useCallback((text: string, label: string, action: 'mask' | 'ignore') => {
    if (!selectedFile || !text) return
    const operation = action === 'mask'
      ? (bridge.addManualSelection(selectedFile, text, label) as Promise<unknown>)
      : (bridge.addCustomOverride(selectedFile, 'whitelist', text, label) as Promise<unknown>)
    void applyDocumentResult(operation, action === 'mask' ? 'Variante masquée dans tout le document.' : 'Variante ignorée.')
  }, [selectedFile, applyDocumentResult])

  const decideArbitration = useCallback((item: ArbitrationItem, action: 'mask' | 'ignore', label?: string) => {
    if (!selectedFile || !item.text) return
    const category = label ?? suggestionLabels[item.text] ?? item.label
    const operation = action === 'mask'
      ? (bridge.addManualSelection(selectedFile, item.text, category) as Promise<unknown>)
      : (bridge.addCustomOverride(selectedFile, 'whitelist', item.text, category) as Promise<unknown>)
    void applyDocumentResult(operation, action === 'mask' ? 'Suggestion masquée.' : 'Suggestion ignorée.')
  }, [selectedFile, suggestionLabels, applyDocumentResult])

  const addManualSelection = useCallback(async (text: string, label = 'CUSTOM') => {
    if (!selectedFile || !text.trim()) return
    await applyDocumentResult(
      bridge.addManualSelection(selectedFile, text.trim(), label) as Promise<unknown>,
      'La sélection a été ajoutée au masque.',
    )
  }, [selectedFile, applyDocumentResult])

  const updatePillCategory = useCallback((original: string, label: string) => {
    if (!selectedFile || !original) return
    void applyDocumentResult(
      bridge.addCustomOverride(selectedFile, 'mask', original, label) as Promise<unknown>,
      `Catégorie mise à jour : ${label}.`,
    )
  }, [selectedFile, applyDocumentResult])

  const removePill = useCallback((original: string) => {
    if (!selectedFile || !original) return
    void applyDocumentResult(
      bridge.removeCustomOverride(selectedFile, original) as Promise<unknown>,
      'Le masquage a été retiré.',
    )
  }, [selectedFile, applyDocumentResult])

  const copyResult = useCallback(async () => {
    const result = document?.anonymizedText ?? ''
    if (projectionPending) {
      notify('error', 'Modifications non appliquées : appliquez-les ou revenez au fichier produit avant de copier.')
      return
    }
    if (!result) {
      notify('error', 'Rien à copier pour l’instant.')
      return
    }
    const outcome = await copyText(result)
    if (outcome === 'copied') notify('info', 'Résultat copié dans le presse-papiers.')
    else notify('error', 'Copie impossible dans ce contexte. Utilisez le téléchargement.')
  }, [document, projectionPending, notify])

  const downloadResult = useCallback(() => {
    const result = document?.anonymizedText ?? ''
    if (projectionPending) {
      notify('error', 'Modifications non appliquées : appliquez-les ou revenez au fichier produit avant de télécharger.')
      return
    }
    if (!result || !selectedFile) {
      notify('error', 'Rien à exporter pour l’instant.')
      return
    }
    const suffix = document?.outputMode === 'irreversible' ? '.redacted.md' : '.anonymized.md'
    const stem = selectedFile.replace(/\.[^.]+$/, '') || 'document'
    downloadText(result, document?.outputFilename || `${stem}${suffix}`)
    notify('info', 'Version de travail téléchargée.')
  }, [document, projectionPending, selectedFile, notify])

  /** Version définitive : copie irréversible, la version de travail reste sur ce poste. */
  const exportDefinitive = useCallback(async () => {
    if (!selectedFile) return
    if (projectionPending) {
      notify('error', 'Modifications non appliquées : appliquez-les ou revenez au fichier produit avant d’exporter.')
      return
    }
    setExportBusy(true)
    try {
      const raw = (await bridge.exportDefinitive(selectedFile)) as unknown
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Export impossible.'))
      const { text, filename } = raw as { text?: string; filename?: string }
      if (!text) throw new Error('Rien à exporter pour l’instant.')
      downloadText(text, filename || `${selectedFile.replace(/\.[^.]+$/, '') || 'document'}.redacted.md`)
      setConfirm(null)
      notify('info', 'Version définitive téléchargée. La version de travail reste sur ce poste.')
    } catch (cause) {
      notify('error', errorMessage(cause, 'Export impossible.'))
    } finally {
      setExportBusy(false)
    }
  }, [selectedFile, projectionPending, notify])

  // Appliquer l'aperçu = demander à Python de laisser ces entités en clair.
  // Python régénère le fichier produit par position depuis la source : aucune
  // substitution de jeton n'est faite côté interface.
  const applyProjection = useCallback(async () => {
    setConfirm(null)
    if (!selectedFile) return
    const unique = new Map<string, { original: string; label: string }>()
    for (const repl of lab.revealedReplacements) unique.set(repl.original, { original: repl.original, label: repl.label })
    if (unique.size === 0) return
    const target = selectedFile
    const operation = (async () => {
      let last: unknown = null
      for (const item of unique.values()) {
        last = await bridge.addCustomOverride(target, 'whitelist', item.original, item.label)
        if (!responseOk(last)) return last
      }
      return last
    })()
    const ok = await applyDocumentResult(operation, `${unique.size} entité(s) laissée(s) en clair dans le fichier produit.`)
    if (ok) lab.resetProjection()
  }, [selectedFile, lab, applyDocumentResult])

  const saveConfiguration = useCallback(async (payload: Record<string, unknown>, success: string) => {
    setSettingsBusy(true)
    setSettingsError('')
    try {
      const entityTypes = Array.isArray(payload.entity_types) ? payload.entity_types.map(String).filter(Boolean) : []
      if ('entity_types' in payload && entityTypes.length === 0) {
        throw new Error('Sélectionnez au moins un type d’entité.')
      }
      if (payload.detection_strategy === 'custom') {
        const models = Array.isArray(payload.selected_models) ? payload.selected_models.map(String).filter(Boolean) : []
        if (models.length === 0) throw new Error('Sélectionnez au moins un modèle pour la stratégie personnalisée.')
      }
      const raw = (await bridge.saveConfig(payload as Partial<Config>)) as unknown
      if (!responseOk(raw)) throw new Error(responseError(raw, 'Enregistrement impossible.'))
      const saved = (raw as { config?: unknown }).config ?? payload
      setConfig(normalizeConfig(saved, configRef.current))
      notify('info', success)
      return true
    } catch (cause) {
      const message = errorMessage(cause, 'Enregistrement impossible.')
      setSettingsError(message)
      notify('error', message)
      return false
    } finally {
      setSettingsBusy(false)
    }
  }, [notify])

  saveConfigurationRef.current = saveConfiguration

  const saveFullSettings = useCallback(async (payload: Record<string, unknown>) => {
    const ok = await saveConfiguration(payload, 'Réglages enregistrés.')
    if (ok) setShowSettings(false)
  }, [saveConfiguration])

  const handlePillAction = useCallback((action: HtmlAction) => {
    if (action.action !== 'pill') return
    const rect = { x: Math.min(Math.max(8, action.clientX), Math.max(8, window.innerWidth - 360)), y: Math.min(Math.max(8, action.clientY + 8), Math.max(8, window.innerHeight - 260)) }
    setPopover({ kind: 'pill', x: rect.x, y: rect.y, text: action.token, token: action.token, original: action.original, label: action.label })
  }, [])

  if (workspaceState === 'loading' && !config) {
    return <div className="boot" role="status"><LoaderCircle className="spin" aria-hidden="true" /> Chargement du poste de travail…</div>
  }
  if (workspaceState === 'error' && !config) {
    return (
      <div className="boot error" role="alert">
        <strong>Le poste de travail n’a pas pu démarrer.</strong>
        <span>{workspaceError}</span>
        <Button onClick={() => void loadWorkspace()}>Réessayer</Button>
      </div>
    )
  }

  return (
    <ErrorBoundary title="Le poste a rencontré un problème d’affichage" resetKey={selectedFile} onRetry={() => void loadWorkspace()}>
      <main className="app-shell">
        <Sidebar
          projects={projects}
          activeProject={activeProject}
          files={files}
          selectedFile={selectedFile}
          loading={workspaceBusy}
          reviewCount={heatItems.length}
          onSelectProject={projectId => void selectProject(projectId)}
          onCreateProject={() => { setProjectError(''); setShowProjectDialog(true) }}
          onDeleteProject={project => { setPendingDeleteProject(project); setConfirm('delete-project') }}
          onRenameProject={project => { setProjectError(''); setPendingRenameProject(project) }}
          onAddDocuments={picked => void addDocuments(picked)}
          onRefresh={() => { void refreshFiles().catch(() => undefined) }}
          onOpenSettings={() => { setSettingsError(''); setShowSettings(true) }}
          onSelect={file => void loadDocument(file.name)}
        />
        <section className="main-column">
        <div className="workspace-progress" data-busy={workspaceBusy} aria-hidden="true"><span /></div>
        <Notices notices={notices} onDismiss={dismissNotice} />

        <ProjectDialog
          open={showProjectDialog}
          busy={projectBusy}
          error={projectError}
          onChooseFolder={() => bridge.selectFolder() as Promise<string | null>}
          onSubmit={(name, path) => void createProject(name, path)}
          onClose={() => { if (!projectBusy) setShowProjectDialog(false) }}
        />
        <RenameProjectDialog
          open={pendingRenameProject !== null}
          currentName={pendingRenameProject?.name ?? ''}
          busy={projectBusy}
          error={projectError}
          onSubmit={name => void renameProject(name)}
          onClose={() => { if (!projectBusy) setPendingRenameProject(null) }}
        />
        <SettingsDialog open={showSettings} config={config} busy={settingsBusy} error={settingsError} extraSection={lab.settingsSection(showSettings)} extraPayload={lab.settingsPayload} onSubmit={payload => void saveFullSettings(payload)} onClose={() => { if (!settingsBusy) setShowSettings(false) }} />
        <ConfirmDialog
          open={confirm === 'delete-project'}
          title="Retirer ce projet ?"
          message={pendingDeleteProject ? `Retirer le projet « ${pendingDeleteProject.name} » de la liste ? Les fichiers restent sur disque, mais le projet ne sera plus proposé.` : 'Aucun projet sélectionné.'}
          confirmLabel="Retirer"
          danger
          busy={projectBusy}
          onConfirm={() => void confirmDeleteProject()}
          onCancel={() => { if (!projectBusy) { setConfirm(null); setPendingDeleteProject(null) } }}
        />
        <IrreversibleConfirmDialog
          open={confirm === 'irreversible-process'}
          filename={selectedFile}
          busy={processing}
          onConfirm={() => void runProcess()}
          onCancel={() => { if (!processing) setConfirm(null) }}
        />
        <IrreversibleConfirmDialog
          open={confirm === 'definitive-export'}
          variant="export"
          filename={selectedFile}
          busy={exportBusy}
          onConfirm={() => void exportDefinitive()}
          onCancel={() => { if (!exportBusy) setConfirm(null) }}
        />

        <ConfirmDialog
          open={confirm === 'apply-projection'}
          title="Laisser ces entités en clair dans le fichier irréversible ?"
          message={`${new Set(lab.revealedReplacements.map(r => r.original)).size} entité(s) apparaîtront en clair dans le fichier produit. Tant que le document source reste disponible, vous pourrez les masquer à nouveau ici. En revanche, une copie déjà exportée ou partagée ne peut plus être corrigée.`}
          confirmLabel="Laisser en clair"
          danger
          busy={busyAction}
          onConfirm={() => void applyProjection()}
          onCancel={() => { if (!busyAction) setConfirm(null) }}
        />

        <ConfirmDialog
          open={confirm === 'reveal-entity'}
          title="Révéler cette entité dans le fichier irréversible ?"
          message={`« ${pendingReveal?.canonical ?? ''} » apparaîtra en clair à chacune de ses occurrences dans le fichier produit. Le rôle affiché est une indication expérimentale, entraînée sur des données synthétiques : vérifiez-le. Tant que le document source reste disponible, vous pourrez masquer à nouveau cette entité ici. En revanche, une copie déjà exportée ou partagée ne peut plus être corrigée.`}
          confirmLabel="Révéler"
          danger
          busy={busyAction}
          onConfirm={() => { if (pendingReveal) void revealCluster(pendingReveal) }}
          onCancel={() => { if (!busyAction) { setConfirm(null); setPendingReveal(null) } }}
        />

        <DocumentHeader
          selectedFile={selectedFile}
          outputMode={document?.outputMode ?? ''}
          configMode={String(config?.mode ?? 'reversible')}
          hasResult={Boolean(document?.hasResult)}
          maskedCount={maskedCount}
          clearCount={clearCount}
          entityCount={document ? document.clusters.length : 0}
          reviewCount={heatItems.length}
          view={showEntities && centerTab === 'groups' ? 'entities' : 'document'}
          processing={processing}
          exportBlocked={projectionPending}
          onView={view => { if (view === 'entities') { setCenterTab('groups'); setShowEntities(true) } else setShowEntities(false) }}
          onReview={() => { setCenterTab('arbitration'); setShowEntities(true) }}
          onCopy={() => void copyResult()}
          onProcess={() => { if (config?.mode === 'irreversible') setConfirm('irreversible-process'); else void runProcess() }}
          onExportWorking={downloadResult}
          onExportDefinitive={() => setConfirm('definitive-export')}
        />

        {lab.toolbar}
        {lab.panel}

        <section className="workspace">
          <section className="document-area">
            <div className={`document-grid${showEntities ? ' with-drawer' : ''}`}>
              <div className="document-column">
                <ErrorBoundary title="Le document original est illisible" resetKey={`${selectedFile}-${documentState}`}>
                  <OriginalPane
                    document={effectiveDocument}
                    selectedFile={selectedFile}
                    loading={documentState === 'loading'}
                    error={documentState === 'error' ? documentError : ''}
                    view={originalView}
                    showHeat={lab.showHeat}
                    showProbabilities={lab.showProbabilities}
                    heat={heatItems}
                    markdownHtml={originalMarkdown}
                    busy={busyAction}
                    onView={setOriginalView}
                    onHeatAction={(item, x, y) => setPopover({ kind: 'heat', x, y, text: item.text, token: '', original: null, label: item.label, heat: item })}
                    onSelection={(text, x, y) => setPopover({ kind: 'selection', x, y, text, token: '', original: null, label: 'CUSTOM' })}
                    onManualMask={text => void addManualSelection(text)}
                    onRetry={() => { if (selectedFile) void loadDocument(selectedFile) }}
                  />
                </ErrorBoundary>
              </div>

              <div className="document-column">
                <ErrorBoundary title="Le résultat anonymisé est illisible" resetKey={`${selectedFile}-${document?.anonymizedText.length ?? 0}`}>
                  <AnonymizedPane
                    document={effectiveDocument}
                    selectedFile={selectedFile}
                    loading={documentState === 'loading'}
                    error={documentState === 'error' ? documentError : ''}
                    html={anonymizedHtml}
                    onPillAction={handlePillAction}
                    onSelection={(text, x, y) => setPopover({ kind: 'selection', x, y, text, token: '', original: null, label: 'CUSTOM' })}
                    onSelectionRejected={message => notify('info', message)}
                    onRetry={() => { if (selectedFile) void loadDocument(selectedFile) }}
                  />
                </ErrorBoundary>
                {projectionPending && (
                  <div className="projection-banner" role="status" data-testid="projection-pending">
                    <strong>Modifications non appliquées</strong>
                    <span>
                      L’aperçu laisse {lab.revealedReplacements.length > 0 ? `${new Set(lab.revealedReplacements.map(r => r.original)).size} entité(s) en clair` : 'des passages modifiés'}, mais le fichier produit n’a pas changé.
                      La copie et le téléchargement restent désactivés jusqu’à ce que vous appliquiez l’aperçu ou reveniez au fichier produit.
                    </span>
                    <span className="projection-banner-actions">
                      <Button
                        variant="secondary"
                        disabled={busyAction || lab.revealedReplacements.length === 0}
                        onClick={() => { if (config?.mode === 'irreversible') setConfirm('apply-projection'); else void applyProjection() }}
                      >Appliquer au document</Button>
                      <Button variant="ghost" onClick={lab.resetProjection}>Revenir au fichier produit</Button>
                    </span>
                  </div>
                )}
                {revealUnavailable && !projectionPending && (
                  <p className="panel-help projection-unavailable" role="status">
                    Aperçu de révélation indisponible pour ce résultat : il a été produit avant la révélation par position. Relancez le traitement pour l’activer.
                  </p>
                )}
              </div>

              <EntityDrawer
                open={showEntities}
                tab={centerTab}
                clusters={document?.clusters ?? []}
                clusterFilter={clusterFilter}
                expandedClusters={expandedClusters}
                hasSelection={Boolean(selectedFile) && documentState !== 'idle'}
                arbitration={heatItems}
                labels={suggestionLabels}
                onTab={setCenterTab}
                onFilter={setClusterFilter}
                onToggleCluster={key => setExpandedClusters(current => ({ ...current, [key]: !current[key] }))}
                onExpandAll={expand => {
                  const next: Record<string, boolean> = {}
                  for (const cluster of document?.clusters ?? []) next[cluster.key] = expand
                  setExpandedClusters(next)
                }}
                onClusterAction={toggleCluster}
                onVariantAction={(clusterKey, text, label, action) => applyVariantDecision(text, label, action)}
                onReveal={requestReveal}
                onRemask={remaskCluster}
                onReload={() => { if (selectedFile) void loadDocument(selectedFile) }}
                onLabel={(text, label) => setSuggestionLabels(current => ({ ...current, [text]: label }))}
                onDecide={(item, action) => decideArbitration(item, action)}
                onClose={() => setShowEntities(false)}
              />
            </div>
            {document?.hasResult && (
              <div className="legend" aria-label="Légende">
                <span><span className="legend-swatch masked" aria-hidden="true" /> masqué</span>
                <span><span className="legend-swatch clear" aria-hidden="true" /> laissé en clair</span>
                <span className="legend-hint">Cliquez un jeton du texte anonymisé pour le corriger.</span>
              </div>
            )}
          </section>
        </section>

        {popover?.kind === 'selection' && (
          <SelectionPopover
            text={popover.text}
            position={popover}
            busy={busyAction}
            onMask={label => void addManualSelection(popover.text, label)}
            onIgnore={label => {
              if (!selectedFile) return
              void applyDocumentResult(
                bridge.addCustomOverride(selectedFile, 'whitelist', popover.text, label) as Promise<unknown>,
                'Sélection conservée telle quelle.',
              )
            }}
            onClose={() => setPopover(null)}
          />
        )}
        {popover?.kind === 'pill' && (
          <PillPopover
            token={popover.token}
            original={popover.original}
            label={popover.label}
            position={popover}
            busy={busyAction}
            onChangeCategory={(original, label) => updatePillCategory(original, label)}
            onRemove={original => removePill(original)}
            onClose={() => setPopover(null)}
          />
        )}
        {popover?.kind === 'heat' && popover.heat && (
          <HeatPopover
            item={popover.heat}
            position={popover}
            busy={busyAction}
            onMask={label => decideArbitration(popover.heat as ArbitrationItem, 'mask', label)}
            onIgnore={label => decideArbitration(popover.heat as ArbitrationItem, 'ignore', label)}
            onClose={() => setPopover(null)}
          />
        )}

        {lab.overlay(projectionPending)}

        <StatusBar config={config} document={effectiveDocument} processing={processing} labMode={lab.enabled} />
        </section>
      </main>
    </ErrorBoundary>
  )
}

export default App
