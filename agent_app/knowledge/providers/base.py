from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

from agent_app.knowledge.pilot_contracts import OpenSourceCandidate, PilotSourceCategory


DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_BYTES = 5_000_000
DEFAULT_USER_AGENT = "AgentApp-OpenKnowledge/1.0"

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_DNS_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_SAFE_ID_CHARACTER = re.compile(r"[^a-z0-9._:-]+")
_DOI = re.compile(r"^10\.\d{4,9}/[^\s\x00-\x1f\x7f]+$")
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20\d{2}|21\d{2}|2200)(?!\d)")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_HEADER_NAME = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")


class ProviderDiscoveryError(RuntimeError):
    pass


class ProviderDiscoveryTransientError(ProviderDiscoveryError):
    """A provider failure that is safe for the job queue to retry."""


@dataclass(frozen=True)
class DiscoveryQuery:
    query_id: str
    text: str
    language: str
    category: PilotSourceCategory
    max_pages: int = 3
    max_records: int = 50

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not _IDENTIFIER.fullmatch(
            self.query_id
        ):
            raise ValueError("query_id must be a stable identifier")
        _require_nonblank(self.text, "text")
        _require_nonblank(self.language, "language")
        if not isinstance(self.category, PilotSourceCategory):
            raise ValueError("category must be a PilotSourceCategory member")
        _require_bounded_int(self.max_pages, "max_pages", minimum=1, maximum=20)
        _require_bounded_int(self.max_records, "max_records", minimum=1, maximum=500)


@dataclass(frozen=True)
class ProviderPage:
    records: list[dict[str, object]]
    next_url: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.records, list) or any(
            not isinstance(record, dict) for record in self.records
        ):
            raise ValueError("records must be a list of JSON objects")
        if self.next_url:
            try:
                validate_https_url(self.next_url, field_name="next_url")
            except ProviderDiscoveryError as exc:
                raise ValueError(str(exc)) from None


class MetadataTransport(Protocol):
    def get_json(
        self,
        url: str,
        *,
        allowed_hosts: frozenset[str],
        timeout_seconds: float,
        max_bytes: int,
        headers: dict[str, str],
    ) -> object:
        raise NotImplementedError


class DiscoveryProvider(Protocol):
    name: str

    def discover(
        self,
        query: DiscoveryQuery,
        *,
        discovered_at: str,
    ) -> list[tuple[OpenSourceCandidate, dict[str, object]]]:
        raise NotImplementedError


def canonical_json_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ProviderDiscoveryError(
            f"value is not strict JSON: {type(exc).__name__}"
        ) from None


def canonical_json_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def safe_id(value: object, *, fallback: str = "record", max_length: int = 120) -> str:
    if not isinstance(fallback, str) or not _IDENTIFIER.fullmatch(fallback):
        raise ValueError("fallback must be a stable identifier")
    if (
        isinstance(max_length, bool)
        or not isinstance(max_length, int)
        or max_length < 8
    ):
        raise ValueError("max_length must be an integer of at least 8")
    original = str(value)
    text = original.strip()
    lossy = text != original
    parsed = urlsplit(text)
    if parsed.scheme and parsed.hostname:
        path_parts = [unquote(part) for part in parsed.path.split("/") if part]
        text = path_parts[-1] if path_parts else parsed.hostname
        lossy = True
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    folded = normalized.casefold()
    candidate = _SAFE_ID_CHARACTER.sub("-", folded).strip("-._:")
    lossy = lossy or normalized != text or folded != text or candidate != folded
    if not candidate:
        candidate = fallback
        lossy = True
    if not candidate[0].isalnum():
        candidate = f"{fallback}-{candidate}"
        lossy = True
    if lossy or len(candidate) > max_length:
        digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
        digest_length = min(len(digest), max_length - 2)
        prefix_length = max_length - digest_length - 1
        prefix = candidate[:prefix_length].rstrip("-._:") or fallback[:prefix_length]
        candidate = f"{prefix}-{digest[:digest_length]}"
    return candidate


def normalize_host(value: str) -> str:
    _require_nonblank(value, "host")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise ProviderDiscoveryError("host must be a conventional public hostname")
    if any(character in value for character in "/@?#\\*"):
        raise ProviderDiscoveryError("host must be a conventional public hostname")
    candidate = value[:-1] if value.endswith(".") else value
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    elif "[" in candidate or "]" in candidate:
        raise ProviderDiscoveryError("host must be a conventional public hostname")
    try:
        return ipaddress.ip_address(candidate).compressed.casefold()
    except ValueError:
        pass
    try:
        normalized = candidate.encode("idna").decode("ascii").casefold()
    except UnicodeError:
        raise ProviderDiscoveryError(
            "host must be a conventional public hostname"
        ) from None
    labels = normalized.split(".")
    if (
        not normalized
        or len(normalized) > 253
        or any(not _DNS_LABEL.fullmatch(label) for label in labels)
    ):
        raise ProviderDiscoveryError("host must be a conventional public hostname")
    return normalized


def validate_https_url(
    value: str,
    *,
    allowed_hosts: frozenset[str] | None = None,
    field_name: str = "URL",
    allow_empty: bool = False,
) -> str:
    if allow_empty and value == "":
        return ""
    if not isinstance(value, str) or not value.strip():
        raise ProviderDiscoveryError(f"{field_name} must use HTTPS")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise ProviderDiscoveryError(f"{field_name} must use a conventional HTTPS URL")
    if "\\" in value:
        raise ProviderDiscoveryError(f"{field_name} must use a conventional HTTPS URL")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ProviderDiscoveryError(
            f"{field_name} must use a valid HTTPS URL"
        ) from None
    if parsed.scheme.casefold() != "https" or not parsed.hostname:
        raise ProviderDiscoveryError(f"{field_name} must use HTTPS")
    if parsed.username is not None or parsed.password is not None:
        raise ProviderDiscoveryError(f"{field_name} must not contain credentials")
    if parsed.fragment or "#" in value:
        raise ProviderDiscoveryError(f"{field_name} must not contain a fragment")
    if port not in (None, 443):
        raise ProviderDiscoveryError(
            f"{field_name} must use the conventional HTTPS port"
        )
    host = normalize_host(parsed.hostname)
    if allowed_hosts is not None:
        if not isinstance(allowed_hosts, frozenset) or not allowed_hosts:
            raise ProviderDiscoveryError("allowed_hosts must be a non-empty frozenset")
        normalized_allowed = frozenset(normalize_host(item) for item in allowed_hosts)
        if host not in normalized_allowed:
            raise ProviderDiscoveryError(f"{field_name} is not on an allowed host")
    netloc = f"[{host}]" if ":" in host else host
    return urlunsplit(("https", netloc, parsed.path or "", parsed.query, ""))


def extract_authors(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    authors: list[str] = []
    for item in value:
        name = ""
        if isinstance(item, str):
            name = item.strip()
        elif isinstance(item, dict):
            for key in ("name", "display_name", "literal"):
                candidate = item.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    name = candidate.strip()
                    break
            if not name and isinstance(item.get("author"), dict):
                nested = item["author"]
                for key in ("display_name", "name"):
                    candidate = nested.get(key)
                    if isinstance(candidate, str) and candidate.strip():
                        name = candidate.strip()
                        break
            if not name:
                parts = [
                    item.get("given", ""),
                    item.get("family", ""),
                ]
                if all(isinstance(part, str) for part in parts):
                    name = " ".join(part.strip() for part in parts if part.strip())
        if name and name not in authors:
            authors.append(name)
    return authors


def extract_year(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1900 <= value <= 2200 else None
    if isinstance(value, str):
        match = _YEAR.search(value)
        return int(match.group(1)) if match else None
    if isinstance(value, list):
        for item in value:
            result = extract_year(item)
            if result is not None:
                return result
        return None
    if isinstance(value, dict):
        for key in (
            "year",
            "publication_year",
            "publication_date",
            "date-parts",
            "created_at",
            "issued",
            "published",
        ):
            if key in value:
                result = extract_year(value[key])
                if result is not None:
                    return result
    return None


def extract_language(value: object, *, fallback: str) -> str:
    candidate = value.strip() if isinstance(value, str) else ""
    if not candidate:
        candidate = fallback.strip() if isinstance(fallback, str) else ""
    if not candidate:
        return ""
    parts = candidate.replace("_", "-").split("-")
    normalized = [parts[0].casefold()]
    normalized.extend(part.upper() if len(part) == 2 else part for part in parts[1:])
    return "-".join(normalized)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class UrllibMetadataTransport:
    def __init__(self, *, opener: object | None = None) -> None:
        self._opener = opener or urllib.request.build_opener(_NoRedirectHandler())

    def get_json(
        self,
        url: str,
        *,
        allowed_hosts: frozenset[str],
        timeout_seconds: float,
        max_bytes: int,
        headers: dict[str, str],
    ) -> object:
        normalized_url = validate_https_url(
            url,
            allowed_hosts=allowed_hosts,
            field_name="metadata URL",
        )
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
            or timeout_seconds > DEFAULT_TIMEOUT_SECONDS
        ):
            raise ProviderDiscoveryError(
                "timeout_seconds must be positive and no greater than 15 seconds"
            )
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
            or max_bytes > DEFAULT_MAX_BYTES
        ):
            raise ProviderDiscoveryError(
                "max_bytes must be positive and no greater than 5,000,000 bytes"
            )
        normalized_headers = self._validate_headers(headers)

        current_url = normalized_url
        initial_host = urlsplit(normalized_url).hostname
        redirect_count = 0
        while True:
            request = urllib.request.Request(
                current_url,
                headers=normalized_headers,
                method="GET",
            )
            response = self._open(request, float(timeout_seconds))
            try:
                status = self._response_status(response)
                if status in _REDIRECT_STATUSES:
                    if redirect_count >= 5:
                        raise ProviderDiscoveryError(
                            "metadata request followed more than five redirects"
                        )
                    location = self._response_header(response, "Location")
                    if not location:
                        raise ProviderDiscoveryError(
                            "redirect response is missing Location"
                        )
                    try:
                        next_url = validate_https_url(
                            urljoin(current_url, location),
                            allowed_hosts=allowed_hosts,
                            field_name="redirect URL",
                        )
                    except ProviderDiscoveryError as exc:
                        raise ProviderDiscoveryError(
                            f"redirect rejected: {exc}"
                        ) from None
                    if urlsplit(next_url).hostname != initial_host:
                        raise ProviderDiscoveryError(
                            "redirect rejected: redirect URL must remain on initial origin"
                        )
                    current_url = next_url
                    redirect_count += 1
                    continue
                if not 200 <= status <= 299:
                    self._raise_status_error(status)
                final_url = self._response_url(response, current_url)
                normalized_final_url = validate_https_url(
                    final_url,
                    allowed_hosts=allowed_hosts,
                    field_name="final metadata URL",
                )
                if urlsplit(normalized_final_url).hostname != initial_host:
                    raise ProviderDiscoveryError(
                        "final metadata URL must remain on initial origin"
                    )
                try:
                    raw = self._read_bounded(response, max_bytes)
                except (urllib.error.URLError, TimeoutError, OSError):
                    raise ProviderDiscoveryTransientError(
                        "metadata response failed while reading the body"
                    ) from None
                return self._decode_json(raw)
            finally:
                try:
                    response.close()
                except Exception:
                    pass

    def _open(self, request: urllib.request.Request, timeout: float):
        try:
            return self._opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in _REDIRECT_STATUSES:
                return exc
            self._raise_status_error(exc.code)
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError):
            raise ProviderDiscoveryTransientError(
                "metadata request failed before receiving a response"
            ) from None

    @classmethod
    def _raise_status_error(cls, status: int) -> None:
        error_type = (
            ProviderDiscoveryTransientError
            if status in {408, 429} or 500 <= status <= 599
            else ProviderDiscoveryError
        )
        raise error_type(cls._status_error(status))

    @staticmethod
    def _validate_headers(headers: dict[str, str]) -> dict[str, str]:
        if not isinstance(headers, dict):
            raise ProviderDiscoveryError("headers must be a dictionary")
        validated: dict[str, str] = {}
        for name, value in headers.items():
            if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name):
                raise ProviderDiscoveryError("header name is invalid")
            if not isinstance(value, str) or "\r" in value or "\n" in value:
                raise ProviderDiscoveryError(f"header {name} has an invalid value")
            validated[name] = value
        return validated

    @staticmethod
    def _response_status(response: object) -> int:
        status = getattr(response, "status", None)
        if status is None and hasattr(response, "getcode"):
            status = response.getcode()
        if isinstance(status, bool) or not isinstance(status, int):
            raise ProviderDiscoveryError("metadata response has no valid HTTP status")
        return status

    @staticmethod
    def _response_header(response: object, name: str) -> str:
        headers = getattr(response, "headers", None)
        if headers is None or not hasattr(headers, "get"):
            return ""
        value = headers.get(name, "")
        return value if isinstance(value, str) else ""

    @staticmethod
    def _response_url(response: object, fallback: str) -> str:
        if hasattr(response, "geturl"):
            value = response.geturl()
            if isinstance(value, str) and value:
                return value
        value = getattr(response, "url", "")
        return value if isinstance(value, str) and value else fallback

    @staticmethod
    def _read_bounded(response: object, max_bytes: int) -> bytes:
        chunks: list[bytes] = []
        byte_count = 0
        while byte_count <= max_bytes:
            request_size = min(64 * 1024, max_bytes + 1 - byte_count)
            chunk = response.read(request_size)
            if not isinstance(chunk, bytes):
                raise ProviderDiscoveryError("metadata response body must be bytes")
            if not chunk:
                break
            chunks.append(chunk)
            byte_count += len(chunk)
            if byte_count > max_bytes:
                raise ProviderDiscoveryError(
                    "metadata response exceeds maximum response size"
                )
        return b"".join(chunks)

    @staticmethod
    def _decode_json(raw: bytes) -> object:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProviderDiscoveryError(
                f"metadata response is not UTF-8 at byte {exc.start}"
            ) from None
        try:
            payload = json.loads(text, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            detail = (
                f"line {exc.lineno} column {exc.colno}"
                if isinstance(exc, json.JSONDecodeError)
                else "non-finite constant"
            )
            raise ProviderDiscoveryError(
                f"metadata response is invalid JSON at {detail}"
            ) from None
        if type(payload) not in (dict, list):
            raise ProviderDiscoveryError("metadata JSON must be an object or array")
        return payload

    @staticmethod
    def _status_error(status: int) -> str:
        if status == 429:
            return "metadata provider rate limited the request (HTTP 429)"
        if 400 <= status <= 499:
            return f"metadata provider returned a client error (HTTP {status})"
        if 500 <= status <= 599:
            return f"metadata provider returned a server error (HTTP {status})"
        if 300 <= status <= 399:
            return f"metadata provider returned an unusable redirect response (HTTP {status})"
        return f"metadata provider returned a non-success status (HTTP {status})"


class BoundedMetadataProvider:
    name = ""
    api_url = ""
    api_host = ""
    warning_limit = 20

    def __init__(
        self,
        transport: MetadataTransport | None = None,
        *,
        headers: dict[str, str] | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        authorization_token: str | None = None,
    ) -> None:
        if not self.name or not self.api_url or not self.api_host:
            raise TypeError("metadata provider identity is incomplete")
        self.transport = transport or UrllibMetadataTransport()
        self.headers = build_provider_headers(
            headers,
            authorization_token=authorization_token,
        )
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError("max_bytes must be a positive integer")
        self.timeout_seconds = float(timeout_seconds)
        self.max_bytes = max_bytes
        self.allowed_api_hosts = frozenset({normalize_host(self.api_host)})
        self.api_path = urlsplit(self.api_url).path
        self.warnings: list[str] = []

    def discover(
        self,
        query: DiscoveryQuery,
        *,
        discovered_at: str,
    ) -> list[tuple[OpenSourceCandidate, dict[str, object]]]:
        if not isinstance(query, DiscoveryQuery):
            raise ProviderDiscoveryError("query must be a DiscoveryQuery")
        _validate_discovered_at(discovered_at)
        self.warnings = []
        current_url = self._initial_url(query)
        seen_urls: set[str] = set()
        discovered: list[tuple[OpenSourceCandidate, dict[str, object]]] = []
        page_number = 0

        while (
            current_url
            and page_number < query.max_pages
            and len(discovered) < query.max_records
        ):
            current_url = self._validate_pagination_url(current_url)
            if current_url in seen_urls:
                raise ProviderDiscoveryError(f"{self.name} pagination loop detected")
            seen_urls.add(current_url)
            payload = self.transport.get_json(
                current_url,
                allowed_hosts=self.allowed_api_hosts,
                timeout_seconds=self.timeout_seconds,
                max_bytes=self.max_bytes,
                headers=dict(self.headers),
            )
            page_number += 1
            page = self._parse_page(payload, query=query, current_url=current_url)
            for record_index, raw_record in enumerate(page.records, start=1):
                if len(discovered) >= query.max_records:
                    break
                try:
                    candidate = self._normalize_record(
                        raw_record,
                        query=query,
                        discovered_at=discovered_at,
                    )
                except (ProviderDiscoveryError, TypeError, ValueError) as exc:
                    self._warn(record_index, str(exc))
                    continue
                discovered.append((candidate, raw_record))
            if len(discovered) >= query.max_records or not page.next_url:
                break
            current_url = self._validate_pagination_url(page.next_url)
        return discovered

    def _initial_url(self, query: DiscoveryQuery) -> str:
        raise NotImplementedError

    def _parse_page(
        self,
        payload: object,
        *,
        query: DiscoveryQuery,
        current_url: str,
    ) -> ProviderPage:
        raise NotImplementedError

    def _normalize_record(
        self,
        raw_record: dict[str, object],
        *,
        query: DiscoveryQuery,
        discovered_at: str,
    ) -> OpenSourceCandidate:
        raise NotImplementedError

    def _validate_pagination_url(self, value: str) -> str:
        try:
            normalized = validate_https_url(
                value,
                allowed_hosts=self.allowed_api_hosts,
                field_name=f"{self.name} pagination URL",
            )
            if urlsplit(normalized).path != self.api_path:
                raise ProviderDiscoveryError(
                    f"{self.name} pagination URL must use endpoint path {self.api_path}"
                )
            return normalized
        except ProviderDiscoveryError as exc:
            raise ProviderDiscoveryError(
                f"{self.name} pagination rejected: {exc}"
            ) from None

    def _record_objects(self, value: object) -> list[dict[str, object]]:
        if not isinstance(value, list):
            raise ProviderDiscoveryError(f"{self.name} page records must be a list")
        records: list[dict[str, object]] = []
        for index, item in enumerate(value, start=1):
            if isinstance(item, dict):
                records.append(item)
            else:
                self._warn(index, "record is not a JSON object")
        return records

    def _warn(self, record_index: int, message: str) -> None:
        if len(self.warnings) >= self.warning_limit:
            return
        reason = re.sub(r"https?://\S+", "[URL]", message).strip()
        reason = re.sub(r"\s+", " ", reason)[:180]
        self.warnings.append(
            f"{self.name} malformed record {record_index}: {reason or 'invalid metadata'}"
        )


def build_provider_headers(
    headers: dict[str, str] | None,
    *,
    authorization_token: str | None = None,
) -> dict[str, str]:
    if headers is not None and not isinstance(headers, dict):
        raise ValueError("headers must be a dictionary")
    result = {"User-Agent": DEFAULT_USER_AGENT}
    for name, value in (headers or {}).items():
        if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name):
            raise ValueError("provider header name is invalid")
        if name.casefold() in {"authorization", "x-api-key"}:
            raise ValueError(
                f"{name} must be supplied through an explicit provider option"
            )
        if not isinstance(value, str) or "\r" in value or "\n" in value:
            raise ValueError(f"provider header {name} has an invalid value")
        result[name] = value
    if authorization_token is not None:
        if (
            not isinstance(authorization_token, str)
            or not authorization_token.strip()
            or "\r" in authorization_token
            or "\n" in authorization_token
        ):
            raise ValueError("token must be a nonblank single-line string")
        result["Authorization"] = f"Bearer {authorization_token}"
    return result


def validate_pagination_token(
    value: object,
    *,
    provider: str,
    field_name: str,
    max_bytes: int = 2048,
) -> str:
    if type(value) is not str or not value:
        raise ProviderDiscoveryError(
            f"{provider} pagination {field_name} must be a non-empty string"
        )
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ProviderDiscoveryError(
            f"{provider} pagination {field_name} is not valid UTF-8"
        ) from None
    if len(encoded) > max_bytes or any(ord(character) < 32 for character in value):
        raise ProviderDiscoveryError(
            f"{provider} pagination {field_name} exceeds its bounded token size"
        )
    return value


def normalized_doi(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ProviderDiscoveryError("DOI must be a string")
    candidate = value.strip()
    if not candidate:
        return ""
    prefixes = (
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "https://doi.org/",
        "http://doi.org/",
        "dx.doi.org/",
        "doi.org/",
        "doi:",
    )
    stripped = True
    while stripped:
        stripped = False
        for prefix in prefixes:
            if candidate.casefold().startswith(prefix):
                candidate = candidate[len(prefix) :].strip()
                stripped = True
                break
    candidate = candidate.strip().casefold()
    if not candidate or not _DOI.fullmatch(candidate):
        raise ProviderDiscoveryError("DOI is malformed")
    return candidate


def doi_url(doi: object) -> str:
    if doi is None:
        return ""
    if not isinstance(doi, str):
        raise ProviderDiscoveryError("DOI must be a string")
    if doi == "":
        return ""
    normalized = normalized_doi(doi)
    if doi != normalized:
        raise ProviderDiscoveryError("DOI must be normalized before URL construction")
    return validate_https_url(
        f"https://doi.org/{quote(normalized, safe='/:._;()[]')}",
        field_name="DOI URL",
    )


def optional_https_url(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    try:
        return validate_https_url(value.strip(), field_name=field_name)
    except ProviderDiscoveryError:
        return ""


def required_https_url(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ProviderDiscoveryError(f"missing official HTTPS {field_name}")
    try:
        return validate_https_url(value.strip(), field_name=field_name)
    except ProviderDiscoveryError:
        raise ProviderDiscoveryError(f"missing official HTTPS {field_name}") from None


def text_value(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return ""


def license_value(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("id", "spdx_id", "url", "URL", "title", "name"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    if isinstance(value, list):
        for item in value:
            candidate = license_value(item)
            if candidate:
                return candidate
    return ""


def candidate_from_metadata(
    *,
    provider: str,
    provider_record_id: str,
    query_id: str,
    title: str,
    authors: list[str],
    year: int | None,
    language: str,
    category: PilotSourceCategory,
    canonical_url: str,
    landing_page_url: str,
    asset_url: str,
    source_type: str,
    discovered_at: str,
    raw_record: dict[str, object],
    doi: str = "",
    license_hint: str = "",
    abstract: str = "",
) -> OpenSourceCandidate:
    if not title.strip():
        raise ProviderDiscoveryError("title is missing")
    if not authors:
        raise ProviderDiscoveryError("authors are missing")
    if year is None or not 1900 <= year <= 2200:
        raise ProviderDiscoveryError("year is outside 1900..2200")
    if not language.strip():
        raise ProviderDiscoveryError("language is missing")
    if not source_type.strip():
        raise ProviderDiscoveryError("source_type is missing")
    landing_page_url = required_https_url(
        landing_page_url,
        field_name="landing page URL",
    )
    canonical_url = required_https_url(canonical_url, field_name="canonical URL")
    asset_url = optional_https_url(asset_url, field_name="asset URL")
    allowed_host = urlsplit(asset_url or landing_page_url).hostname
    if not allowed_host:
        raise ProviderDiscoveryError("candidate URL has no host")
    record_id = provider_record_id.strip()
    if not _IDENTIFIER.fullmatch(record_id):
        record_id = safe_id(record_id)
    raw_metadata_sha256 = canonical_json_sha256(raw_record)
    return OpenSourceCandidate(
        candidate_id=(
            f"candidate_{safe_id(provider)}_{safe_id(query_id)}_"
            f"{safe_id(record_id)}_{raw_metadata_sha256}"
        ),
        provider=provider,
        provider_record_id=record_id,
        title=title.strip(),
        authors=authors,
        year=year,
        language=language,
        category=category,
        canonical_url=canonical_url,
        landing_page_url=landing_page_url,
        asset_url=asset_url,
        allowed_asset_hosts=[allowed_host],
        source_type=source_type.strip(),
        discovered_at=discovered_at,
        raw_metadata_sha256=raw_metadata_sha256,
        doi=doi,
        license_hint=license_hint.strip(),
        abstract=abstract.strip(),
    )


def _validate_discovered_at(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
        offset = parsed.utcoffset()
    except (TypeError, ValueError):
        raise ProviderDiscoveryError(
            "discovered_at must be a timezone-aware ISO-8601 timestamp"
        ) from None
    if offset is None:
        raise ProviderDiscoveryError(
            "discovered_at must be a timezone-aware ISO-8601 timestamp"
        )


def _reject_json_constant(value: str) -> object:
    raise ValueError(value)


def _require_nonblank(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must not be blank")


def _require_bounded_int(
    value: object, field_name: str, *, minimum: int, maximum: int
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}")
