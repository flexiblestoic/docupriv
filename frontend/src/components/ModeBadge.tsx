import { LockKeyhole, RotateCcw } from 'lucide-react'

interface Props {
  mode: string
  /** `settings`: mode du prochain traitement ; `file`: mode du fichier produit affiché. */
  scope: 'settings' | 'file'
}

const TEXT = {
  settings: {
    reversible: ['Mode réversible', 'Le prochain traitement produira des jetons numérotés ([PERSON_01]) et une table de correspondance chiffrée, conservée sur ce poste.'],
    irreversible: ['Mode irréversible', 'Le prochain traitement ne conservera aucune table de correspondance : le fichier produit ne pourra pas être ré-identifié.'],
  },
  file: {
    reversible: ['Fichier réversible', 'Ce fichier a été produit en mode réversible : la table de correspondance chiffrée permet de retrouver les originaux sur ce poste.'],
    irreversible: ['Fichier irréversible', 'Ce fichier a été produit en mode irréversible : aucune table de correspondance, ré-identification impossible à partir du fichier.'],
  },
} as const

/** Badge de mode permanent (étape 4b, tranche 2). */
export function ModeBadge({ mode, scope }: Props) {
  if (mode !== 'reversible' && mode !== 'irreversible') return null
  const [label, title] = TEXT[scope][mode]
  const Icon = mode === 'irreversible' ? LockKeyhole : RotateCcw
  return (
    <span className={`mode-badge ${mode}`} title={title} data-testid={`mode-badge-${scope}`}>
      <Icon size={13} aria-hidden="true" />
      {label}
    </span>
  )
}
