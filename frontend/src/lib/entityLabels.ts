/** Libellés français des catégories d’entités affichées. */
export interface EntityLabelOption {
  value: string
  label: string
}

export const ENTITY_LABELS: EntityLabelOption[] = [
  { value: 'PERSON', label: 'Personne' },
  { value: 'ORGANIZATION', label: 'Organisation' },
  { value: 'ADDRESS', label: 'Adresse' },
  { value: 'EMAIL', label: 'E-mail' },
  { value: 'PHONE', label: 'Téléphone' },
  { value: 'IBAN', label: 'IBAN' },
  { value: 'IDENTIFIER', label: 'Identifiant' },
  { value: 'DATE', label: 'Date' },
  { value: 'FINANCE', label: 'Montant / donnée financière' },
  { value: 'ROLE', label: 'Fonction' },
  { value: 'CUSTOM', label: 'Autre / confidentiel' },
]

export function entityLabel(value: string): string {
  return ENTITY_LABELS.find(option => option.value === value)?.label ?? value
}
