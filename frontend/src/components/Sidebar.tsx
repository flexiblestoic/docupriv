import { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronRight, Folder, LoaderCircle, LockKeyhole, MoreHorizontal, Plus, Settings, ShieldCheck } from 'lucide-react'
import type { NormalizedFile, NormalizedProject } from '../bridge/normalize'

interface Props {
  projects: NormalizedProject[]
  activeProject?: NormalizedProject
  files: NormalizedFile[]
  selectedFile: string
  loading: boolean
  /** Nombre de passages à vérifier du document chargé (seul connu sans le rouvrir). */
  reviewCount: number
  onSelectProject: (id: string) => void
  onCreateProject: () => void
  onDeleteProject: (project: NormalizedProject) => void
  onRenameProject: (project: NormalizedProject) => void
  onAddDocuments: (files: File[]) => void
  onRefresh: () => void
  onOpenSettings: () => void
  onSelect: (file: NormalizedFile) => void
}

/**
 * Barre latérale en dossiers : chaque projet est un dossier,
 * seul le projet actif est déplié avec ses documents. Elle remplace le menu
 * « Projet actif » et l'ancienne colonne « Documents du projet ».
 */
export function Sidebar({ projects, activeProject, files, selectedFile, loading, reviewCount, onSelectProject, onCreateProject, onDeleteProject, onRenameProject, onAddDocuments, onRefresh, onOpenSettings, onSelect }: Props) {
  const [menuFor, setMenuFor] = useState<string | null>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!menuFor) return
    const close = (event: MouseEvent | KeyboardEvent) => {
      if (event instanceof KeyboardEvent ? event.key === 'Escape' : !menuRef.current?.contains(event.target as Node)) setMenuFor(null)
    }
    globalThis.document.addEventListener('mousedown', close)
    globalThis.document.addEventListener('keydown', close)
    return () => {
      globalThis.document.removeEventListener('mousedown', close)
      globalThis.document.removeEventListener('keydown', close)
    }
  }, [menuFor])

  return (
    <aside className="sidebar" aria-label="Projets et documents">
      <div className="sidebar-brand"><ShieldCheck size={18} aria-hidden="true" /> DocuPriv</div>
      <button type="button" className="side-btn" onClick={onCreateProject}><Plus size={15} aria-hidden="true" /> Nouveau projet</button>
      <div className="side-section">Projets</div>
      <nav className="side-tree" aria-label="Projets">
        {projects.length === 0 && <p className="side-empty">Créez un projet pour commencer.</p>}
        {projects.map(project => {
          const open = project.id === activeProject?.id
          return (
            <div key={project.id} className="side-folder-group">
              <div className={`side-row folder${open ? ' open' : ''}`}>
                <button type="button" className="side-folder" aria-expanded={open} onClick={() => { if (!open) onSelectProject(project.id) }} title={project.inputDir || project.name}>
                  {open ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
                  <Folder size={14} aria-hidden="true" />
                  <span className="name">{project.name}</span>
                </button>
                <button type="button" className="side-more" aria-label={`Actions du projet ${project.name}`} aria-haspopup="menu" aria-expanded={menuFor === project.id} onClick={() => setMenuFor(current => (current === project.id ? null : project.id))}>
                  <MoreHorizontal size={15} aria-hidden="true" />
                </button>
                {menuFor === project.id && (
                  <div ref={menuRef} className="pop-menu side-menu" role="menu">
                    {open && <button type="button" role="menuitem" onClick={() => { setMenuFor(null); fileInputRef.current?.click() }}>Ajouter un document…</button>}
                    <button type="button" role="menuitem" onClick={() => { setMenuFor(null); onRenameProject(project) }}>Renommer…</button>
                    {open && <button type="button" role="menuitem" onClick={() => { setMenuFor(null); onRefresh() }}>Actualiser les documents</button>}
                    <button type="button" role="menuitem" className="danger" onClick={() => { setMenuFor(null); onDeleteProject(project) }}>Retirer le projet…</button>
                  </div>
                )}
              </div>
              {open && (
                <div className="side-docs" role="listbox" aria-label="Liste des documents">
                  {loading && files.length === 0 && <p className="side-empty"><LoaderCircle size={13} className="spin" aria-hidden="true" /> Chargement…</p>}
                  {!loading && files.length === 0 && <p className="side-empty">Aucun document dans ce dossier.</p>}
                  {files.map(file => {
                    const active = file.name === selectedFile
                    const review = active && file.status === 'processed' && reviewCount > 0
                    const dot = file.status === 'processed' ? (review ? 'review' : 'ready') : file.status === 'unknown' ? 'unknown' : 'todo'
                    return (
                      <button
                        key={file.name}
                        type="button"
                        role="option"
                        aria-selected={active}
                        className={`side-row doc${active ? ' active' : ''}`}
                        title={`${file.name} — ${review ? `${reviewCount} passage(s) à vérifier` : file.statusLabel}`}
                        onClick={() => onSelect(file)}
                      >
                        <span className={`dot ${dot}`} aria-hidden="true" />
                        <span className="name">{file.name}</span>
                        {review && <span className="count">{reviewCount}</span>}
                      </button>
                    )
                  })}
                  <button type="button" className="side-row add-doc" onClick={() => fileInputRef.current?.click()}><Plus size={13} aria-hidden="true" /> Ajouter un document</button>
                </div>
              )}
            </div>
          )
        })}
      </nav>
      <input
        ref={fileInputRef}
        type="file"
        hidden
        multiple
        accept=".pdf,.docx,.txt,.md"
        aria-label="Choisir des documents à ajouter"
        onChange={event => {
          const picked = Array.from(event.target.files ?? [])
          event.target.value = ''
          if (picked.length > 0) onAddDocuments(picked)
        }}
      />
      <div className="side-foot">
        <button type="button" className="side-btn" onClick={onOpenSettings}><Settings size={15} aria-hidden="true" /> Réglages</button>
        <div className="side-local"><LockKeyhole size={12} aria-hidden="true" /> Traitement local — rien n’est envoyé</div>
      </div>
    </aside>
  )
}
