from __future__ import annotations

from enum import StrEnum


class AnonymizationMode(StrEnum):
    REVERSIBLE = "reversible"
    IRREVERSIBLE = "irreversible"


class TokenScope(StrEnum):
    DOCUMENT = "document"
    BATCH = "batch"
    GLOBAL = "global"


class Language(StrEnum):
    FR = "fr"
    EN = "en"
    AUTO = "auto"


class EntityType(StrEnum):
    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    ADDRESS = "ADDRESS"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    IBAN = "IBAN"
    IDENTIFIER = "IDENTIFIER"
    DATE = "DATE"
    ROLE = "ROLE"
    FINANCE = "FINANCE"

