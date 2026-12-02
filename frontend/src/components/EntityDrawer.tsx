import { useEffect, useRef } from 'react'
import type { NormalizedCluster } from '../bridge/normalize'
import { ArbitrationQueue, type ArbitrationItem } from './ArbitrationQueue'
import { EntityDirectory } from './EntityDirectory'

interface Props {
  open: boolean
  tab: 'groups' | 'arbitration'
  clusters: NormalizedCluster[]
  clusterFilter: string
  expandedClusters: Record<string, boolean>
  hasSelection: boolean
  arbitration: ArbitrationItem[]
  labels: Record<string, string>
  onTab: (tab: 'groups' | 'arbitration') => void
  onFilter: (value: string) => void
  onToggleCluster: (key: string) => void
  onExpandAll: (expand: boolean) => void
  onClusterAction: (key: string, action: 'mask' | 'ignore') => void
  onVariantAction: (clusterKey: string, text: string, label: string, action: 'mask' | 'ignore') => void
  onReveal?: (cluster: NormalizedCluster) => void
  onRemask?: (cluster: NormalizedCluster) => void
  onReload: () => void
  onLabel: (text: string, label: string) => void
  onDecide: (item: ArbitrationItem, action: 'mask' | 'ignore') => void
  onClose: () => void
}

export function EntityDrawer({
  open,
  tab,
  clusters,
  clusterFilter,
  expandedClusters,
  hasSelection,
  arbitration,
  labels,
  onTab,
  onFilter,
  onToggleCluster,
  onExpandAll,
  onClusterAction,
  onVariantAction,
  onReveal,
  onRemask,
  onReload,
  onLabel,
  onDecide,
  onClose,
}: Props) {
  const closeRef = useRef<HTMLButtonElement>(null)
  const previousFocus = useRef<Element | null>(null)

  useEffect(() => {
    if (!open) return
    previousFocus.current = document.activeElement
    closeRef.current?.focus()
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', handleKey)
    return () => {
      document.removeEventListener('keydown', handleKey)
      if (previousFocus.current instanceof HTMLElement) previousFocus.current.focus()
    }
  }, [open, onClose])

  if (!open) return null

  return (
    <section className="entity-panel" role="dialog" aria-modal="false" aria-label="Entités et arbitrage">
      <div className="drawer-heading">
        <div className="drawer-title-row">
          <h2>Entités et arbitrage</h2>
          <button ref={closeRef} type="button" className="button button-ghost" aria-label="Fermer le panneau entités et arbitrage" onClick={onClose}>✕</button>
        </div>
        <div className="segmented" role="tablist" aria-label="Navigation des entités">
          <button type="button" role="tab" aria-selected={tab === 'groups'} className={tab === 'groups' ? 'active' : ''} onClick={() => onTab('groups')}>Groupes ({clusters.length})</button>
          <button type="button" role="tab" aria-selected={tab === 'arbitration'} className={tab === 'arbitration' ? 'active' : ''} onClick={() => onTab('arbitration')}>Arbitrage ({arbitration.length})</button>
        </div>
      </div>
      <div className="drawer-body">
        {tab === 'groups' ? (
          <EntityDirectory
            clusters={clusters}
            filter={clusterFilter}
            expanded={expandedClusters}
            hasSelection={hasSelection}
            onFilter={onFilter}
            onToggle={onToggleCluster}
            onExpandAll={onExpandAll}
            onClusterAction={onClusterAction}
            onVariantAction={onVariantAction}
            onReveal={onReveal}
            onRemask={onRemask}
            onReload={onReload}
          />
        ) : hasSelection ? (
          <ArbitrationQueue items={arbitration} labels={labels} onLabel={onLabel} onDecide={onDecide} />
        ) : (
          <p className="panel-empty">Sélectionnez un document pour arbitrer les passages.</p>
        )}
      </div>
    </section>
  )
}
