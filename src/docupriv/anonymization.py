from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from .detection import DetectedEntity
from .types import AnonymizationMode, EntityType, TokenScope


_LABEL_ALIASES = {"ORG": "ORGANIZATION", "PER": "PERSON", "LOC": "ADDRESS"}


def type_left_in_clear(label: str, enabled_types: list[str] | None) -> bool:
    """True when the user chose to leave this entity type in clear.

    Only known types (``EntityType``) can be left in clear; any other label
    (CUSTOM, user overrides...) is always masked, and an empty or missing list
    means "mask every type", so a broken config never unmasks everything.
    """
    if not enabled_types:
        return False
    canon = _LABEL_ALIASES.get(str(label).upper(), str(label).upper())
    if canon not in {entity.value for entity in EntityType}:
        return False
    enabled = {_LABEL_ALIASES.get(str(t).upper(), str(t).upper()) for t in enabled_types}
    return canon not in enabled


def filter_entities_by_type(
    entities: list[DetectedEntity], enabled_types: list[str] | None
) -> list[DetectedEntity]:
    """Drop entities whose type is left in clear (explicit user masks stay)."""
    return [
        e
        for e in entities
        if e.source == "user_override" or not type_left_in_clear(e.label, enabled_types)
    ]


@dataclass(slots=True)
class AnonymizationResult:
    text: str
    mapping: dict[str, str]
    replacements: int
    warnings: list[str] = field(default_factory=list)
    # Spans actually replaced, in document order: start/end offsets in the
    # source text, label and the token written in their place. The k-th token
    # occurrence in ``text`` belongs to the k-th span, which lets the UI reveal
    # one entity by position instead of searching and replacing its token
    # (irreversible tokens are shared by every entity of a label).
    spans: list[dict] = field(default_factory=list)


MAPPING_CIPHER_AES = "aes-256-gcm-v1"
MAPPING_CIPHER_LEGACY = "xor-stream-v1"


class MappingDecryptionError(ValueError):
    """The mapping table cannot be read: wrong key, or the data was altered."""


def _aes_key(master_key: bytes) -> bytes:
    """Derive the AES key from ``mapping.key`` (separate use, like the token store)."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=b"docupriv-mapping-aes-gcm-v1"
    ).derive(master_key)


class MappingCipher:
    """Encrypts the reversible token -> original value table (AES-256-GCM).

    Tables written by older versions (``xor-stream-v1``, no integrity check)
    can still be read, through :meth:`decrypt_with_key`.
    """

    def __init__(self, key_path: Path) -> None:
        self.key_path = key_path
        self.key = self._load_or_create_key()

    def _load_or_create_key(self) -> bytes:
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        if self.key_path.exists():
            return self.key_path.read_bytes()
        key = secrets.token_bytes(32)
        self.key_path.write_bytes(key)
        return key

    def encrypt_mapping(self, mapping: dict[str, str]) -> dict[str, str]:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        plaintext = json.dumps(mapping, ensure_ascii=True, sort_keys=True).encode("utf-8")
        nonce = secrets.token_bytes(12)
        ciphertext = AESGCM(_aes_key(self.key)).encrypt(nonce, plaintext, MAPPING_CIPHER_AES.encode("ascii"))
        return {
            "cipher": MAPPING_CIPHER_AES,
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "payload_b64": base64.b64encode(ciphertext).decode("ascii"),
        }

    def decrypt_mapping(self, encrypted: dict[str, str]) -> dict[str, str]:
        return self.decrypt_with_key(self.key, encrypted)

    @staticmethod
    def decrypt_with_key(key: bytes, encrypted: dict[str, str]) -> dict[str, str]:
        """Return the table, or raise ``MappingDecryptionError`` (never wrong text)."""
        try:
            nonce = base64.b64decode(encrypted["nonce_b64"])
            payload = base64.b64decode(encrypted["payload_b64"])
            cipher = encrypted.get("cipher", MAPPING_CIPHER_LEGACY)
            if cipher == MAPPING_CIPHER_AES:
                from cryptography.hazmat.primitives.ciphers.aead import AESGCM

                plaintext = AESGCM(_aes_key(key)).decrypt(nonce, payload, MAPPING_CIPHER_AES.encode("ascii"))
            elif cipher == MAPPING_CIPHER_LEGACY:
                plaintext = MappingCipher._legacy_xor(key, nonce, payload)
            else:
                raise MappingDecryptionError(f"unknown mapping cipher: {cipher!r}")
            data = json.loads(plaintext.decode("utf-8"))
        except MappingDecryptionError:
            raise
        except Exception as exc:
            raise MappingDecryptionError("mapping table unreadable or altered") from exc
        if not isinstance(data, dict):
            raise MappingDecryptionError("mapping table has an unexpected shape")
        return data

    @staticmethod
    def _legacy_xor(key: bytes, nonce: bytes, data: bytes) -> bytes:
        chunks: list[bytes] = []
        counter = 0
        while sum(len(c) for c in chunks) < len(data):
            chunks.append(hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest())
            counter += 1
        stream = b"".join(chunks)[: len(data)]
        return bytes(a ^ b for a, b in zip(data, stream))


_VALUE_KEY_SCHEME = "hmac-sha256-v1"
_VALUE_KEY_PREFIX = "hmac-sha256:"


class TokenStore:
    """Assigns a stable token to each detected value.

    When ``key`` is given (the persisted global store), values are never kept:
    each one is replaced by a keyed HMAC-SHA256 fingerprint, which is enough to
    find a value seen before. Reversibility does not depend on this store; it
    goes through each document's encrypted mapping.
    """

    def __init__(self, file_path: Path | None = None, *, key: bytes | None = None) -> None:
        self.file_path = file_path
        # Domain separation: never use the mapping encryption key directly.
        self._value_key = hmac.new(key, b"docupriv-token-store-v1", hashlib.sha256).digest() if key else None
        self.label_to_value_token: dict[str, dict[str, str]] = {}
        self.label_counters: dict[str, int] = {}
        if self.file_path is not None:
            self._load()

    def _value_id(self, value: str) -> str:
        if self._value_key is None:
            return value
        digest = hmac.new(self._value_key, value.encode("utf-8"), hashlib.sha256).hexdigest()
        return _VALUE_KEY_PREFIX + digest

    def token_for(self, label: str, value: str) -> str:
        value_id = self._value_id(value)
        # Purge value from any existing different label mapping
        for old_label, mapping in list(self.label_to_value_token.items()):
            if old_label != label and value_id in mapping:
                del mapping[value_id]
        by_value = self.label_to_value_token.setdefault(label, {})
        existing = by_value.get(value_id)
        if existing is not None:
            return existing
        next_num = self.label_counters.get(label, 0) + 1
        self.label_counters[label] = next_num
        token = f"[{label}_{next_num:02d}]"
        by_value[value_id] = token
        return token

    def _load(self) -> None:
        if self.file_path is None or not self.file_path.exists():
            return
        data = json.loads(self.file_path.read_text(encoding="utf-8"))
        self.label_to_value_token = data.get("label_to_value_token", {})
        self.label_counters = data.get("label_counters", {})
        if self._value_key is not None and self._has_plaintext_values():
            # Files written before fingerprinting hold original values:
            # convert them and rewrite the file at once.
            self.label_to_value_token = {
                label: {
                    (value if value.startswith(_VALUE_KEY_PREFIX) else self._value_id(value)): token
                    for value, token in mapping.items()
                }
                for label, mapping in self.label_to_value_token.items()
            }
            self.save()

    def _has_plaintext_values(self) -> bool:
        return any(
            not value.startswith(_VALUE_KEY_PREFIX)
            for mapping in self.label_to_value_token.values()
            for value in mapping
        )

    def save(self) -> None:
        if self.file_path is None:
            return
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "label_to_value_token": self.label_to_value_token,
            "label_counters": self.label_counters,
        }
        if self._value_key is not None:
            payload["value_key"] = _VALUE_KEY_SCHEME
        self.file_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )


class Anonymizer:
    def __init__(self, *, work_dir: Path, token_scope: str) -> None:
        self.work_dir = work_dir
        self.scope = TokenScope(token_scope)
        self.batch_store = TokenStore()
        self.mapping_cipher = MappingCipher(work_dir / "mapping.key")
        self.global_store = TokenStore(work_dir / "global_tokens.json", key=self.mapping_cipher.key)

    def apply(
        self,
        *,
        text: str,
        entities: list[DetectedEntity],
        mode: str,
    ) -> AnonymizationResult:
        selected = self._select_non_overlapping(entities)
        anonymization_mode = AnonymizationMode(mode)
        if anonymization_mode == AnonymizationMode.IRREVERSIBLE:
            return self._apply_irreversible(text, selected)
        return self._apply_reversible(text, selected)

    def encrypt_mapping(self, mapping: dict[str, str]) -> dict[str, str]:
        return self.mapping_cipher.encrypt_mapping(mapping)

    def _token_store_for_document(self) -> TokenStore:
        if self.scope == TokenScope.DOCUMENT:
            return TokenStore()
        if self.scope == TokenScope.BATCH:
            return self.batch_store
        return self.global_store

    def _apply_reversible(
        self,
        text: str,
        entities: list[DetectedEntity],
    ) -> AnonymizationResult:
        token_store = self._token_store_for_document()
        chunks: list[str] = []
        mapping: dict[str, str] = {}
        spans: list[dict] = []
        cursor = 0
        replacements = 0
        for entity in entities:
            chunks.append(text[cursor : entity.start])
            token = token_store.token_for(entity.label, entity.text)
            chunks.append(token)
            mapping[token] = entity.text
            spans.append({"start": entity.start, "end": entity.end, "label": entity.label, "token": token})
            cursor = entity.end
            replacements += 1
        chunks.append(text[cursor:])
        if self.scope == TokenScope.GLOBAL:
            token_store.save()
        return AnonymizationResult(
            text="".join(chunks),
            mapping=mapping,
            replacements=replacements,
            spans=spans,
        )

    def _apply_irreversible(
        self,
        text: str,
        entities: list[DetectedEntity],
    ) -> AnonymizationResult:
        chunks: list[str] = []
        spans: list[dict] = []
        cursor = 0
        replacements = 0
        for entity in entities:
            chunks.append(text[cursor : entity.start])
            token = f"[REDACTED:{entity.label}]"
            chunks.append(token)
            spans.append({"start": entity.start, "end": entity.end, "label": entity.label, "token": token})
            cursor = entity.end
            replacements += 1
        chunks.append(text[cursor:])
        return AnonymizationResult(
            text="".join(chunks),
            mapping={},
            replacements=replacements,
            spans=spans,
        )

    def _select_non_overlapping(
        self, entities: list[DetectedEntity]
    ) -> list[DetectedEntity]:
        ranked = sorted(
            entities,
            key=lambda e: (-(e.end - e.start), -e.confidence, e.start),
        )
        kept: list[DetectedEntity] = []
        occupied: list[tuple[int, int]] = []
        for entity in ranked:
            if self._overlaps(entity.start, entity.end, occupied):
                continue
            kept.append(entity)
            occupied.append((entity.start, entity.end))
        return sorted(kept, key=lambda e: e.start)

    def _overlaps(self, start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
        for current_start, current_end in ranges:
            if start < current_end and end > current_start:
                return True
        return False

