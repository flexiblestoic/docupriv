/**
 * Signature sémantique latente d'une entité, émise par le modèle pendant
 * l'inférence. Une seule famille est renseignée, selon le label NER :
 * `financeClass` pour FINANCE, `personRole` pour PERSON/ROLE,
 * `orgTier` pour ORGANIZATION, `idKind` pour IDENTIFIER.
 */
export interface SemanticSignature {
  financeClass?: 'salaires' | 'dommages' | 'capital' | 'devis' | null
  personRole?: 'victim' | 'lawyer' | 'magistrate' | 'other' | null
  orgTier?: 'pme' | 'big' | 'public' | null
  idKind?: 'pii' | 'rg' | 'law' | null
  /** Rôle d'adresse, réservé aux développements futurs (domiciles vs sièges). */
  addressKind?: 'private' | 'seat' | null
}
