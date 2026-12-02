export type Mode = 'reversible' | 'irreversible'
export type TokenScope = 'document' | 'batch' | 'global'

export interface Config {
  input_dir: string
  output_dir: string
  mode: Mode
  token_scope: TokenScope
  language: string
  entity_types: string[]
  /** `release` : modèle unique et réglages réduits ; `lab` : outils de recherche. */
  edition: 'release' | 'lab'
  detection_strategy: string
  auto_mask_threshold: number
  heatmap_threshold: number
  enable_steering_filter?: boolean
  steering_proc_role_alpha?: number
  steering_job_role_alpha?: number
  steering_patronymic_firm_alpha?: number
  steering_public_org_alpha?: number
  steering_firm_size_alpha?: number
  use_ocr_fallback?: boolean
  enable_spacy_ner?: boolean
  enable_regex_safety_net?: boolean
}

export interface Project {
  id: string
  name: string
  input_dir: string
  output_dir: string
  active?: boolean
}

export interface ProjectList {
  ok: boolean
  projects: Project[]
}

export interface FileItem {
  name: string
  path?: string
  size?: number
  status?: string
}

export interface FileList {
  ok: boolean
  files: FileItem[]
}

export interface EntityVariant {
  text: string
  count: number
  label: string
  confidence: number
  sources?: string[]
}

export interface EntityCluster {
  key: string
  label: string
  count: number
  status?: 'active' | 'partial' | 'ignored'
  variants: EntityVariant[]
}

export interface ReviewItem {
  text?: string
  word?: string
  label?: string
  reason?: string
  confidence?: number
  probability?: number
  /** Signature sémantique latente émise par le modèle (routage des sous-pastilles). */
  semantic?: Record<string, string | null> | null
}

export interface AuditEntity extends ReviewItem {
  start: number
  end: number
  label: string
  confidence?: number
}

export interface AuditData {
  detected_entities?: AuditEntity[]
  applied_spans?: Array<{ start?: number; end?: number; label?: string; token?: string; text?: string; role?: Record<string, unknown> | null }>
  replacements_applied?: Array<{ original?: string; token?: string; replacement?: string; label?: string; start?: number; end?: number; semantic?: Record<string, string | null> | null }>
  suspicions?: ReviewItem[]
  word_probabilities?: ReviewItem[]
}

export interface PipelineDebug {
  strategy?: string
  layers?: Record<string, { title?: string; desc?: string; count?: number; ran?: boolean; entities?: unknown[] }>
  pipeline_debug?: PipelineDebug
  pipeline_debug_md?: string
}

export interface DocumentDetails {
  filename: string
  original_text?: string
  anonymized_text?: string
  anonymized_content?: string
  output_filename?: string
  output_mode?: string
  entities?: unknown[]
  clusters?: EntityCluster[]
  suspicions?: ReviewItem[]
  heatmap_suggestions?: ReviewItem[]
  word_probabilities?: ReviewItem[]
  audit?: AuditData
  pipeline_debug?: PipelineDebug
  pipeline_debug_md?: string
}

export interface ProcessResult {
  ok?: boolean
  error?: string
  entity_count?: number
  output_path?: string
  warnings?: string[]
}

export interface ConfigSaveResult {
  ok: boolean
  config: Config
  error?: string
}

/** Version définitive (irréversible) du fichier produit, jamais écrite sur disque. */
export interface DefinitiveExport {
  ok: boolean
  text?: string
  filename?: string
  error?: string
}

export interface BridgeApi {
  get_config(): Promise<Config>
  list_projects(): Promise<ProjectList>
  switch_project(projectId: string): Promise<ProjectList | { ok: boolean }>
  create_project(name: string, folderPath: string): Promise<ProjectList | { ok: boolean; project?: Project }>
  select_folder(): Promise<string | null>
  list_input_files(): Promise<FileList>
  get_document_details(filename: string): Promise<DocumentDetails>
  process_file(path: string, clearExisting?: boolean): Promise<ProcessResult>
  toggle_cluster(filename: string, clusterKey: string, action: 'mask' | 'ignore'): Promise<DocumentDetails>
  add_manual_selection(filename: string, text: string, label?: string): Promise<DocumentDetails>
  remove_custom_override(filename: string, text: string): Promise<DocumentDetails>
  add_custom_override(filename: string, overrideType: 'mask' | 'whitelist', text: string, label: string): Promise<DocumentDetails>
  delete_project(projectId: string): Promise<ProjectList>
  rename_project(projectId: string, newName: string): Promise<ProjectList | { ok: boolean; error?: string }>
  add_document(filename: string, contentB64: string): Promise<{ ok: boolean; filename?: string; error?: string }>
  save_config(payload: Partial<Config>): Promise<ConfigSaveResult>
  get_pipeline_debug(filename: string): Promise<PipelineDebug>
  export_definitive(filename: string): Promise<DefinitiveExport>
}

declare global {
  interface Window {
    pywebview?: { api: BridgeApi }
  }
}

function httpCall<T>(method: string, args: unknown[]): Promise<T> {
  return fetch(`/api/${method}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ args }),
  }).then(async response => {
    if (!response.ok) throw new Error(`Bridge HTTP ${response.status}`)
    return response.json() as Promise<T>
  })
}

// The desktop app loads the UI from a file:// URL and pywebview injects `window.pywebview.api`
// only after the page has loaded (WebView2 NavigationCompleted), i.e. after React's first calls.
// Calling too early must wait for the `pywebviewready` event instead of falling back to HTTP,
// which cannot work under file:// ("Failed to fetch"). The HTTP fallback is for the browser
// development server (scripts/serve_ui.py) only.
const BRIDGE_TIMEOUT_MS = 30000
let desktopApi: Promise<BridgeApi> | null = null

function readyApi(): BridgeApi | null {
  const api = window.pywebview?.api
  return api && typeof api.get_config === 'function' ? api : null
}

function waitForDesktopApi(): Promise<BridgeApi> {
  if (!desktopApi) {
    desktopApi = new Promise<BridgeApi>((resolve, reject) => {
      const check = () => {
        const api = readyApi()
        if (!api) return false
        window.clearInterval(poll)
        window.clearTimeout(timer)
        window.removeEventListener('pywebviewready', onReady)
        resolve(api)
        return true
      }
      const onReady = () => { check() }
      const poll = window.setInterval(check, 100)
      const timer = window.setTimeout(() => {
        window.clearInterval(poll)
        window.removeEventListener('pywebviewready', onReady)
        desktopApi = null
        reject(new Error('Le moteur DocuPriv ne répond pas (pont de l’application indisponible).'))
      }, BRIDGE_TIMEOUT_MS)
      window.addEventListener('pywebviewready', onReady)
      check()
    })
  }
  return desktopApi
}

function bridgeCall<T>(method: string, ...args: unknown[]): Promise<T> {
  const api = readyApi()
  if (api) return callApi<T>(api, method, args)
  if (window.location.protocol === 'file:' || window.pywebview) {
    return waitForDesktopApi().then(ready => callApi<T>(ready, method, args))
  }
  return httpCall<T>(method, args)
}

function callApi<T>(api: BridgeApi, method: string, args: unknown[]): Promise<T> {
  switch (method) {
    case 'get_config': return api.get_config() as Promise<T>
    case 'list_projects': return api.list_projects() as Promise<T>
    case 'switch_project': return api.switch_project(args[0] as string) as Promise<T>
    case 'create_project': return api.create_project(args[0] as string, args[1] as string) as Promise<T>
    case 'select_folder': return api.select_folder() as Promise<T>
    case 'list_input_files': return api.list_input_files() as Promise<T>
    case 'get_document_details': return api.get_document_details(args[0] as string) as Promise<T>
    case 'process_file': return api.process_file(args[0] as string, args[1] as boolean | undefined) as Promise<T>
    case 'toggle_cluster': return api.toggle_cluster(args[0] as string, args[1] as string, args[2] as 'mask' | 'ignore') as Promise<T>
    case 'add_manual_selection': return api.add_manual_selection(args[0] as string, args[1] as string, args[2] as string | undefined) as Promise<T>
    case 'remove_custom_override': return api.remove_custom_override(args[0] as string, args[1] as string) as Promise<T>
    case 'add_custom_override': return api.add_custom_override(args[0] as string, args[1] as 'mask' | 'whitelist', args[2] as string, args[3] as string) as Promise<T>
    case 'delete_project': return api.delete_project(args[0] as string) as Promise<T>
    case 'rename_project': return api.rename_project(args[0] as string, args[1] as string) as Promise<T>
    case 'add_document': return api.add_document(args[0] as string, args[1] as string) as Promise<T>
    case 'save_config': return api.save_config(args[0] as Partial<Config>) as Promise<T>
    case 'get_pipeline_debug': return api.get_pipeline_debug(args[0] as string) as Promise<T>
    case 'export_definitive': return api.export_definitive(args[0] as string) as Promise<T>
    default: return Promise.reject(new Error(`Unknown bridge method: ${method}`))
  }
}

export const bridge = {
  getConfig: () => bridgeCall<Config>('get_config'),
  listProjects: () => bridgeCall<ProjectList>('list_projects'),
  switchProject: (projectId: string) => bridgeCall<ProjectList | { ok: boolean }>('switch_project', projectId),
  createProject: (name: string, folderPath: string) => bridgeCall<ProjectList | { ok: boolean; project?: Project }>('create_project', name, folderPath),
  selectFolder: () => bridgeCall<string | null>('select_folder'),
  listInputFiles: () => bridgeCall<FileList>('list_input_files'),
  getDocumentDetails: (filename: string) => bridgeCall<DocumentDetails>('get_document_details', filename),
  processFile: (path: string, clearExisting = true) => bridgeCall<ProcessResult>('process_file', path, clearExisting),
  toggleCluster: (filename: string, clusterKey: string, action: 'mask' | 'ignore') => bridgeCall<DocumentDetails>('toggle_cluster', filename, clusterKey, action),
  addManualSelection: (filename: string, text: string, label = 'CUSTOM') => bridgeCall<DocumentDetails>('add_manual_selection', filename, text, label),
  removeCustomOverride: (filename: string, text: string) => bridgeCall<DocumentDetails>('remove_custom_override', filename, text),
  addCustomOverride: (filename: string, overrideType: 'mask' | 'whitelist', text: string, label: string) => bridgeCall<DocumentDetails>('add_custom_override', filename, overrideType, text, label),
  deleteProject: (projectId: string) => bridgeCall<ProjectList>('delete_project', projectId),
  renameProject: (projectId: string, newName: string) => bridgeCall<ProjectList | { ok: boolean; error?: string }>('rename_project', projectId, newName),
  addDocument: (filename: string, contentB64: string) => bridgeCall<{ ok: boolean; filename?: string; error?: string }>('add_document', filename, contentB64),
  saveConfig: (payload: Partial<Config>) => bridgeCall<ConfigSaveResult>('save_config', payload),
  getPipelineDebug: (filename: string) => bridgeCall<PipelineDebug>('get_pipeline_debug', filename),
  exportDefinitive: (filename: string) => bridgeCall<DefinitiveExport>('export_definitive', filename),
}
