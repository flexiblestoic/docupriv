import type { NormalizedCluster } from '../bridge/normalize'
import { entityLabel } from '../lib/entityLabels'
import { Button } from './ui/button'

interface Props {
  clusters: NormalizedCluster[]
  filter: string
  expanded: Record<string, boolean>
  hasSelection: boolean
  onFilter: (value: string) => void
  onToggle: (key: string) => void
  onExpandAll: (expand: boolean) => void
  onClusterAction: (key: string, action: 'mask' | 'ignore') => void
  onVariantAction: (clusterKey: string, text: string, label: string, action: 'mask' | 'ignore') => void
  /** Révéler un groupe à la demande : jamais automatique. */
  onReveal?: (cluster: NormalizedCluster) => void
  /** Annuler une révélation : le groupe est masqué à nouveau. */
  onRemask?: (cluster: NormalizedCluster) => void
  onReload: () => void
}

const ROLE_LABELS: Record<string, string> = {
  protagoniste: 'protagoniste',
  entourage: 'entourage',
  intervenant_professionnel: 'intervenant professionnel',
  contexte_public: 'contexte public',
}

function roleTitle(role: NonNullable<NormalizedCluster['role']>): string {
  const pct = (value: number | null) => (value === null ? '?' : `${Math.round(value * 100)} %`)
  return `Probabilité de rôle non protégé : ${pct(role.unprotectedProbability)} (seuil ${pct(role.tau)}). `
    + 'Tête expérimentale entraînée uniquement sur des données synthétiques : elle ne modifie jamais le masquage.'
}

function ClusterRole({ cluster, onReveal, onRemask }: { cluster: NormalizedCluster; onReveal?: Props['onReveal']; onRemask?: Props['onRemask'] }) {
  const role = cluster.role
  if (!role) return null
  const revealed = cluster.status === 'ignored'
  const suggested = role.unmaskSuggested && !revealed
  return (
    <div className="cluster-role" data-testid="cluster-role">
      <span className="role-pill" title={roleTitle(role)}>Rôle probable : {ROLE_LABELS[role.predicted] ?? role.predicted.replace(/_/g, ' ')}</span>
      <small className="role-caveat">expérimental, données synthétiques</small>
      {suggested && <small className="role-suggestion">Révélation suggérée</small>}
      {revealed
        ? onRemask && <Button variant="ghost" onClick={() => onRemask(cluster)}>Masquer à nouveau</Button>
        : onReveal && <Button variant={suggested ? 'secondary' : 'ghost'} onClick={() => onReveal(cluster)}>Révéler cette entité</Button>}
    </div>
  )
}

export function EntityDirectory({ clusters, filter, expanded, hasSelection, onFilter, onToggle, onExpandAll, onClusterAction, onVariantAction, onReveal, onRemask, onReload }: Props) {
  const query = filter.trim().toLowerCase()
  const visible = clusters.filter(cluster => {
    if (!query) return true
    return (
      cluster.label.toLowerCase().includes(query) ||
      cluster.canonical.toLowerCase().includes(query) ||
      cluster.key.toLowerCase().includes(query) ||
      String(cluster.count).includes(query) ||
      cluster.variants.some(variant => variant.text.toLowerCase().includes(query))
    )
  })

  return (
    <article className="document-panel directory-panel" aria-label="Répertoire des entités">
      <div className="panel-heading">
        <span>Répertoire des entités</span>
        <span className="panel-tools">
          <span className="badge">{visible.length} groupe(s)</span>
          <input className="cluster-filter" aria-label="Filtrer les groupes" value={filter} onChange={event => onFilter(event.target.value)} placeholder="Filtrer…" />
          <Button variant="ghost" aria-label="Recharger les groupes" onClick={onReload} disabled={!hasSelection}>↻</Button>
        </span>
      </div>
      {!hasSelection ? (
        <p className="panel-empty">Sélectionnez un document pour voir ses entités groupées.</p>
      ) : clusters.length === 0 ? (
        <p className="panel-empty">Aucune entité détectée. Lancez l’anonymisation ou masquez une sélection manuelle.</p>
      ) : (
        <>
          <div className="directory-actions">
            <Button variant="ghost" onClick={() => onExpandAll(true)}>Tout déplier</Button>
            <Button variant="ghost" onClick={() => onExpandAll(false)}>Tout replier</Button>
          </div>
          {visible.length === 0 ? (
            <p className="panel-empty">Aucun groupe ne correspond au filtre.</p>
          ) : (
            <div className="cluster-list">
              {visible.map(cluster => {
                const open = Boolean(expanded[cluster.key])
                const status = cluster.status === 'ignored' ? 'Ignoré' : cluster.status === 'partial' ? 'Partiel' : 'Masqué'
                return (
                  <div key={cluster.key} className={`cluster-card${cluster.status === 'ignored' ? ' ignored' : ''}`}>
                    <button type="button" className="cluster-head" aria-expanded={open} onClick={() => onToggle(cluster.key)}>
                      <span className="cluster-caret" aria-hidden="true">{open ? '▾' : '▸'}</span>
                      <span><strong>{entityLabel(cluster.label)}</strong><small title={cluster.canonical}>{cluster.canonical} · {cluster.count} occurrence(s)</small></span>
                      <em className={cluster.status === 'ignored' ? 'muted' : ''}>{status}</em>
                    </button>
                    <ClusterRole cluster={cluster} onReveal={onReveal} onRemask={onRemask} />
                    {open && (
                      <div className="cluster-detail">
                        {cluster.variants.map(variant => (
                          <div key={variant.text} className="variant-row">
                            <span className="variant-text" title={variant.text}>« {variant.text} »</span>
                            <span className="variant-count">×{variant.count} · {Math.round(variant.confidence * 100)} %</span>
                            <span className="variant-actions">
                              <Button variant="secondary" onClick={() => onVariantAction(cluster.key, variant.text, variant.label, 'mask')}>Masquer</Button>
                              <Button variant="ghost" onClick={() => onVariantAction(cluster.key, variant.text, variant.label, 'ignore')}>Ignorer</Button>
                            </span>
                          </div>
                        ))}
                        <div className="cluster-actions">
                          <Button variant="secondary" onClick={() => onClusterAction(cluster.key, 'mask')}>Tout masquer</Button>
                          <Button variant="ghost" onClick={() => onClusterAction(cluster.key, 'ignore')}>Tout ignorer</Button>
                        </div>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </>
      )}
    </article>
  )
}
