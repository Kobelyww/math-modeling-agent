from __future__ import annotations

import errno
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import (
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - secure persistence is POSIX-only
    fcntl = None  # type: ignore[assignment]

import fitz

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.infra.paths import ensure_within
from agent_app.knowledge.candidates import CandidateStore
from agent_app.knowledge.licensing import LicenseReviewService
from agent_app.knowledge.pilot_contracts import AcquisitionReport, OpenSourceCandidate


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DOWNLOAD_TEMP = re.compile(r"^\.download-[0-9a-f]{32}\.tmp$")
_PUBLISH_TEMP = re.compile(r"^\.publish-[0-9a-f]{32}\.tmp$")
_PDF_HEADER = re.compile(br"^%PDF-(?:1\.[0-9]|2\.0)(?:\r\n|\r|\n|[ \t])")
_REPORT_MAX_BYTES = 128 * 1024
_DNS_IPC_MAX_BYTES = 16 * 1024
_DNS_MAX_RECORDS = 64
_DNS_MAX_ADDRESS_CHARS = 64
_DNS_SUBPROCESS_GRACE_SECONDS = 0.2
_TEMP_SCAN_MAX_ENTRIES = 4096
_STALE_DOWNLOAD_MAX_COUNT = 64
_VALIDATION_CODES = (
    "status_2xx",
    "content_type_application_pdf",
    "content_length_valid",
    "size_within_limit",
    "pdf_magic_valid",
    "pdf_structure_valid",
    "pdf_not_encrypted",
    "page_count_within_limit",
    "sha256_verified",
)
_SECURE_POSIX_SUPPORTED = (
    os.name == "posix"
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.link in os.supports_dir_fd
    and os.link in os.supports_follow_symlinks
    and fcntl is not None
)

_PROCESS_LOCKS: dict[str, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()

_DNS_HELPER_SCRIPT = r"""
import ipaddress
import json
import socket
import sys

MAX_BYTES = 16384
MAX_RECORDS = 64
MAX_ADDRESS_CHARS = 64

def emit(payload):
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    if len(encoded) > MAX_BYTES:
        encoded = b'{"status":"invalid_result","version":1}'
    sys.stdout.buffer.write(encoded)

host = sys.argv[1]
try:
    records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not isinstance(records, (list, tuple)) or len(records) > MAX_RECORDS:
        payload = {"status": "invalid_result", "version": 1}
    else:
        addresses = []
        for record in records:
            if not isinstance(record, (list, tuple)) or len(record) != 5:
                raise ValueError
            endpoint = record[4]
            if not isinstance(endpoint, (list, tuple)) or not endpoint:
                raise ValueError
            address_text = endpoint[0]
            if (
                not isinstance(address_text, str)
                or not address_text
                or len(address_text) > MAX_ADDRESS_CHARS
                or not address_text.isascii()
            ):
                raise ValueError
            addresses.append(str(ipaddress.ip_address(address_text)))
        payload = {
            "addresses": addresses,
            "record_count": len(records),
            "status": "ok",
            "version": 1,
        }
except (TimeoutError, socket.timeout):
    payload = {"status": "timeout", "version": 1}
except socket.gaierror as error:
    error_number = error.errno if isinstance(error.errno, int) else 0
    payload = {"errno": error_number, "status": "gai_error", "version": 1}
except OSError:
    payload = {"status": "os_error", "version": 1}
except Exception:
    payload = {"status": "invalid_result", "version": 1}
emit(payload)
"""


def _remaining_deadline(deadline: float, monotonic: Callable[[], float]) -> float:
    remaining = deadline - monotonic()
    if not math.isfinite(remaining) or remaining <= 0:
        raise AcquisitionRetryable(
            "acquisition request timed out",
            code="request_timeout",
        )
    return remaining


def _parse_declared_content_length(raw: str, max_bytes: int) -> int | None:
    if not raw:
        return None
    if not raw.isascii() or not raw.isdecimal():
        raise AcquisitionBlocked("Content-Length is malformed", code="invalid_content_length")
    normalized = raw.lstrip("0") or "0"
    max_text = str(max_bytes)
    if len(normalized) > len(max_text) or (
        len(normalized) == len(max_text) and normalized > max_text
    ):
        raise AcquisitionBlocked("download exceeds size limit", code="size_limit")
    return int(normalized)


class AcquisitionBlocked(RuntimeError):
    """A permanent policy, rights, content, or publication failure."""

    def __init__(self, message: str, *, code: str = "acquisition_blocked") -> None:
        super().__init__(message)
        self.code = code


class AcquisitionRetryable(RuntimeError):
    """A transient timeout, connection, or upstream server failure."""

    def __init__(self, message: str, *, code: str = "acquisition_retryable") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AcquisitionPolicy:
    max_bytes: int = 50 * 1024 * 1024
    max_pages: int = 300
    timeout_seconds: float = 30.0
    allowed_mime_types: frozenset[str] = frozenset({"application/pdf"})

    def __post_init__(self) -> None:
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int) or self.max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        if isinstance(self.max_pages, bool) or not isinstance(self.max_pages, int) or self.max_pages < 1:
            raise ValueError("max_pages must be a positive integer")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        if not isinstance(self.allowed_mime_types, frozenset) or not self.allowed_mime_types:
            raise ValueError("allowed_mime_types must be a non-empty frozenset")
        normalized = frozenset(
            value.strip().casefold()
            for value in self.allowed_mime_types
            if isinstance(value, str) and value.strip()
        )
        if normalized != self.allowed_mime_types:
            raise ValueError("allowed_mime_types must contain normalized MIME types")


@dataclass(frozen=True)
class DownloadResponse:
    requested_url: str
    final_url: str
    status_code: int
    headers: dict[str, str]
    body: bytes


class BinaryTransport(Protocol):
    def download(
        self,
        url: str,
        *,
        allowed_hosts: frozenset[str],
        timeout_seconds: float,
        max_bytes: int,
        deadline: float | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> DownloadResponse:
        raise NotImplementedError


class HostResolver(Protocol):
    def resolve(
        self,
        host: str,
        *,
        deadline: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> list[str]:
        raise NotImplementedError


class SocketHostResolver:
    def resolve(
        self,
        host: str,
        *,
        deadline: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> list[str]:
        host = self._validated_host(host)
        if deadline is not None:
            _remaining_deadline(deadline, monotonic)

        process: subprocess.Popen[bytes] | None = None
        timed_out = False
        try:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _DNS_HELPER_SCRIPT, host],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env={},
                shell=False,
            )
            wait_seconds = None if deadline is None else _remaining_deadline(deadline, monotonic)
            try:
                raw_payload, _stderr = process.communicate(timeout=wait_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                raise AcquisitionRetryable(
                    "acquisition request timed out",
                    code="request_timeout",
                ) from None
            if process.returncode != 0:
                raise AcquisitionBlocked(
                    "download host could not be resolved",
                    code="dns_resolution_failed",
                )
            if not isinstance(raw_payload, bytes) or len(raw_payload) > _DNS_IPC_MAX_BYTES:
                raise AcquisitionBlocked(
                    "download host returned invalid DNS results",
                    code="dns_resolution_failed",
                )
            if deadline is not None:
                _remaining_deadline(deadline, monotonic)
        except (AcquisitionBlocked, AcquisitionRetryable):
            raise
        except Exception:
            raise AcquisitionBlocked(
                "download host could not be resolved",
                code="dns_resolution_failed",
            ) from None
        finally:
            if process is not None:
                try:
                    self._reap_subprocess(
                        process,
                        terminate_first=timed_out or process.poll() is None,
                    )
                finally:
                    for stream in (process.stdin, process.stdout, process.stderr):
                        if stream is not None and not stream.closed:
                            stream.close()

        if deadline is not None:
            _remaining_deadline(deadline, monotonic)
        addresses = self._decode_worker_payload(raw_payload)
        if deadline is not None:
            _remaining_deadline(deadline, monotonic)
        return addresses

    @staticmethod
    def _validated_host(host: str) -> str:
        if not isinstance(host, str) or not host or any(ord(character) < 33 for character in host):
            raise AcquisitionBlocked("download host could not be resolved", code="dns_resolution_failed")
        candidate = host[:-1] if host.endswith(".") else host
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError:
            pass
        try:
            normalized = candidate.encode("idna").decode("ascii").casefold()
        except UnicodeError:
            raise AcquisitionBlocked(
                "download host could not be resolved",
                code="dns_resolution_failed",
            ) from None
        labels = normalized.split(".")
        if (
            len(normalized) > 253
            or any(
                not label
                or len(label) > 63
                or label.startswith("-")
                or label.endswith("-")
                or not all(character.isalnum() or character == "-" for character in label)
                for label in labels
            )
        ):
            raise AcquisitionBlocked("download host could not be resolved", code="dns_resolution_failed")
        return normalized

    @staticmethod
    def _reap_subprocess(
        process: subprocess.Popen[bytes],
        *,
        terminate_first: bool,
    ) -> None:
        try:
            if terminate_first and process.poll() is None:
                process.terminate()
            if process.poll() is None:
                try:
                    process.wait(timeout=_DNS_SUBPROCESS_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    process.terminate()
            if process.poll() is None:
                try:
                    process.wait(timeout=_DNS_SUBPROCESS_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
            process.wait()
        except (OSError, subprocess.SubprocessError):
            try:
                if process.poll() is None:
                    process.kill()
                process.wait()
            except (OSError, subprocess.SubprocessError):
                raise AcquisitionRetryable(
                    "DNS resolver cleanup failed",
                    code="dns_timeout",
                ) from None

    @staticmethod
    def _decode_worker_payload(raw_payload: bytes) -> list[str]:
        try:
            payload = json.loads(raw_payload.decode("ascii"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise AcquisitionBlocked(
                "download host returned invalid DNS results",
                code="dns_resolution_failed",
            ) from None
        version = payload.get("version") if isinstance(payload, dict) else None
        if (
            not isinstance(payload, dict)
            or isinstance(version, bool)
            or not isinstance(version, int)
            or version != 1
        ):
            raise AcquisitionBlocked(
                "download host returned invalid DNS results",
                code="dns_resolution_failed",
            )
        status_value = payload.get("status")
        if status_value == "timeout" and set(payload) == {"status", "version"}:
            raise AcquisitionRetryable("DNS resolution timed out", code="dns_timeout")
        if status_value == "gai_error" and set(payload) == {"errno", "status", "version"}:
            error_number = payload.get("errno")
            if (
                isinstance(error_number, bool)
                or not isinstance(error_number, int)
                or not -65536 <= error_number <= 65536
            ):
                raise AcquisitionBlocked(
                    "download host returned invalid DNS results",
                    code="dns_resolution_failed",
                )
            if error_number == socket.EAI_AGAIN:
                raise AcquisitionRetryable(
                    "DNS resolution failed temporarily",
                    code="dns_temporary_failure",
                )
            raise AcquisitionBlocked(
                "download host could not be resolved",
                code="dns_resolution_failed",
            )
        if status_value != "ok" or set(payload) != {
            "addresses",
            "record_count",
            "status",
            "version",
        }:
            raise AcquisitionBlocked(
                "download host returned invalid DNS results",
                code="dns_resolution_failed",
            )
        record_count = payload.get("record_count")
        address_values = payload.get("addresses")
        if (
            isinstance(record_count, bool)
            or not isinstance(record_count, int)
            or record_count < 0
            or record_count > _DNS_MAX_RECORDS
            or not isinstance(address_values, list)
            or len(address_values) != record_count
        ):
            raise AcquisitionBlocked(
                "download host returned invalid DNS results",
                code="dns_resolution_failed",
            )
        addresses: set[str] = set()
        try:
            for value in address_values:
                if (
                    not isinstance(value, str)
                    or not value
                    or len(value) > _DNS_MAX_ADDRESS_CHARS
                    or not value.isascii()
                ):
                    raise ValueError
                addresses.add(str(ipaddress.ip_address(value)))
        except ValueError:
            raise AcquisitionBlocked(
                "download host returned invalid DNS results",
                code="dns_resolution_failed",
            ) from None
        if not addresses:
            raise AcquisitionBlocked(
                "download host resolved to no addresses",
                code="dns_resolution_failed",
            )
        return sorted(addresses)


class UrlSafetyPolicy:
    def __init__(self, resolver: HostResolver | None = None) -> None:
        self.resolver = resolver or SocketHostResolver()

    @staticmethod
    def normalize_host(host: str) -> str:
        if not isinstance(host, str) or not host or any(character.isspace() for character in host):
            raise AcquisitionBlocked("download URL has an invalid host", code="invalid_url")
        candidate = host[:-1] if host.endswith(".") else host
        if not candidate or any(character in candidate for character in "/\\@?#%"):
            raise AcquisitionBlocked("download URL has an invalid host", code="invalid_url")
        try:
            return ipaddress.ip_address(candidate).compressed.casefold()
        except ValueError:
            if ":" in candidate:
                raise AcquisitionBlocked("download URL has an invalid host", code="invalid_url")
        try:
            normalized = candidate.encode("idna").decode("ascii").casefold()
        except UnicodeError:
            raise AcquisitionBlocked("download URL has an invalid host", code="invalid_url") from None
        labels = normalized.split(".")
        if (
            len(normalized) > 253
            or any(
                not label
                or len(label) > 63
                or label.startswith("-")
                or label.endswith("-")
                or not all(character.isalnum() or character == "-" for character in label)
                for label in labels
            )
        ):
            raise AcquisitionBlocked("download URL has an invalid host", code="invalid_url")
        return normalized

    def validate(
        self,
        url: str,
        allowed_hosts: frozenset[str],
        *,
        deadline: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> str:
        host, _addresses = self.validate_with_addresses(
            url,
            allowed_hosts,
            deadline=deadline,
            monotonic=monotonic,
        )
        return host

    def validate_with_addresses(
        self,
        url: str,
        allowed_hosts: frozenset[str],
        *,
        deadline: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> tuple[str, tuple[str, ...]]:
        if deadline is not None:
            _remaining_deadline(deadline, monotonic)
        if not isinstance(url, str) or not url or any(ord(character) < 32 for character in url):
            raise AcquisitionBlocked("download URL is invalid", code="invalid_url")
        try:
            parsed = urlsplit(url)
            host_value = parsed.hostname
            port = parsed.port
        except ValueError:
            raise AcquisitionBlocked("download URL is invalid", code="invalid_url") from None
        if parsed.scheme.casefold() != "https":
            raise AcquisitionBlocked("download URL must use HTTPS", code="invalid_url")
        if not host_value:
            raise AcquisitionBlocked("download URL requires a host", code="invalid_url")
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise AcquisitionBlocked("download URL must not contain credentials", code="invalid_url")
        if "#" in url or parsed.fragment:
            raise AcquisitionBlocked("download URL must not contain a fragment", code="invalid_url")
        if port not in (None, 443):
            raise AcquisitionBlocked("download URL must use port 443", code="invalid_url")

        host = self.normalize_host(host_value)
        normalized_allowed = frozenset(self.normalize_host(value) for value in allowed_hosts)
        if host not in normalized_allowed:
            raise AcquisitionBlocked("download host is not approved", code="unapproved_host")
        try:
            if deadline is None:
                resolved = self.resolver.resolve(host)
            else:
                resolved = self.resolver.resolve(
                    host,
                    deadline=deadline,
                    monotonic=monotonic,
                )
        except (AcquisitionBlocked, AcquisitionRetryable):
            raise
        except Exception:
            raise AcquisitionBlocked(
                "download host could not be resolved",
                code="dns_resolution_failed",
            ) from None
        if deadline is not None:
            _remaining_deadline(deadline, monotonic)
        if not resolved:
            raise AcquisitionBlocked(
                "download host resolved to no addresses",
                code="dns_resolution_failed",
            )
        for value in resolved:
            try:
                address = ipaddress.ip_address(value)
            except ValueError:
                raise AcquisitionBlocked(
                    "download host resolved to an invalid address",
                    code="unsafe_address",
                ) from None
            classified = (
                address.ipv4_mapped
                if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped
                else address
            )
            if (
                not classified.is_global
                or classified.is_loopback
                or classified.is_private
                or classified.is_link_local
                or classified.is_multicast
                or classified.is_reserved
                or classified.is_unspecified
            ):
                raise AcquisitionBlocked(
                    "download host resolved to a non-public address",
                    code="unsafe_address",
                )
        return host, tuple(str(value) for value in resolved)


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        host: str,
        *,
        pinned_addresses: tuple[str, ...],
        monotonic: Callable[[], float] = time.monotonic,
        deadline: float | None = None,
        **kwargs: object,
    ) -> None:
        self._pinned_addresses = pinned_addresses
        self._monotonic = monotonic
        self._deadline = deadline
        super().__init__(host, **kwargs)
        self._create_connection = self._create_pinned_connection

    def _connect_timeout(self, fallback: object) -> object:
        if self._deadline is None:
            return fallback
        remaining = self._deadline - self._monotonic()
        if remaining <= 0:
            raise socket.timeout("connection deadline expired")
        if fallback is socket._GLOBAL_DEFAULT_TIMEOUT:
            return remaining
        try:
            return min(float(fallback), remaining)
        except (TypeError, ValueError):
            return remaining

    def _create_pinned_connection(
        self,
        address: tuple[str, int],
        timeout: object = socket._GLOBAL_DEFAULT_TIMEOUT,
        source_address: tuple[str, int] | None = None,
    ) -> socket.socket:
        errors: list[OSError] = []
        for value in self._pinned_addresses:
            attempt_timeout = self._connect_timeout(timeout)
            parsed = ipaddress.ip_address(value)
            family = socket.AF_INET6 if isinstance(parsed, ipaddress.IPv6Address) else socket.AF_INET
            connection = socket.socket(family, socket.SOCK_STREAM)
            try:
                connection.settimeout(attempt_timeout)
                if source_address is not None:
                    connection.bind(source_address)
                destination: tuple[object, ...]
                if family == socket.AF_INET6:
                    destination = (str(parsed), address[1], 0, 0)
                else:
                    destination = (str(parsed), address[1])
                connection.connect(destination)
                connection.settimeout(self._connect_timeout(timeout))
                return connection
            except OSError as exc:
                errors.append(exc)
                connection.close()
                self._connect_timeout(timeout)
        if errors:
            raise errors[-1]
        raise OSError("no validated address is available")


class _PinnedHTTPSHandler(HTTPSHandler):
    def __init__(
        self,
        addresses: tuple[str, ...],
        *,
        monotonic: Callable[[], float] = time.monotonic,
        deadline: float | None = None,
    ) -> None:
        super().__init__()
        self._addresses = addresses
        self._monotonic = monotonic
        self._deadline = deadline

    def https_open(self, request):  # noqa: ANN001, ANN202
        addresses = self._addresses

        def connection_factory(host: str, **kwargs: object) -> _PinnedHTTPSConnection:
            return _PinnedHTTPSConnection(
                host,
                pinned_addresses=addresses,
                monotonic=self._monotonic,
                deadline=self._deadline,
                **kwargs,
            )

        return self.do_open(connection_factory, request, context=self._context)


class UrllibBinaryTransport:
    MAX_REDIRECTS = 5

    def __init__(
        self,
        *,
        resolver: HostResolver | None = None,
        opener: object | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.resolver = resolver or SocketHostResolver()
        self.url_policy = UrlSafetyPolicy(self.resolver)
        self._opener = opener
        self._monotonic = monotonic

    def download(
        self,
        url: str,
        *,
        allowed_hosts: frozenset[str],
        timeout_seconds: float,
        max_bytes: int,
        deadline: float | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> DownloadResponse:
        monotonic_fn = monotonic or self._monotonic
        effective_deadline = (
            deadline if deadline is not None else monotonic_fn() + timeout_seconds
        )
        self._remaining_timeout(effective_deadline, monotonic_fn)
        original_host = self._validate_url(
            url,
            allowed_hosts,
            effective_deadline,
            monotonic_fn,
        )
        current_url = url
        seen: set[str] = set()
        redirects = 0
        while True:
            self._remaining_timeout(effective_deadline, monotonic_fn)
            current_host, current_addresses = self.url_policy.validate_with_addresses(
                current_url,
                allowed_hosts,
                deadline=effective_deadline,
                monotonic=monotonic_fn,
            )
            self._remaining_timeout(effective_deadline, monotonic_fn)
            if current_host != original_host:
                raise AcquisitionBlocked("redirect host changed", code="redirect_host_changed")
            if current_url in seen:
                raise AcquisitionBlocked("redirect loop detected", code="redirect_loop")
            seen.add(current_url)
            response = self._open(
                current_url,
                self._remaining_timeout(effective_deadline, monotonic_fn),
                current_addresses,
                effective_deadline,
                monotonic_fn,
            )
            try:
                self._remaining_timeout(effective_deadline, monotonic_fn)
                status = self._status(response)
                headers = self._headers(response)
                response_url = self._response_url(response, current_url)
                if response_url != current_url:
                    raise AcquisitionBlocked(
                        "automatic redirect bypassed validation",
                        code="redirect_policy_bypass",
                    )
                if 300 <= status < 400:
                    location = self._header(headers, "location")
                    if not location:
                        raise AcquisitionBlocked(
                            "redirect response is missing Location",
                            code="invalid_redirect",
                        )
                    if redirects >= self.MAX_REDIRECTS:
                        raise AcquisitionBlocked(
                            "redirect limit exceeded",
                            code="redirect_limit",
                        )
                    next_url = urljoin(current_url, location)
                    next_host = self._validate_url(
                        next_url,
                        allowed_hosts,
                        effective_deadline,
                        monotonic_fn,
                    )
                    if next_host != original_host:
                        raise AcquisitionBlocked(
                            "redirect host changed",
                            code="redirect_host_changed",
                        )
                    redirects += 1
                    current_url = next_url
                    continue
                if not 200 <= status <= 299:
                    return DownloadResponse(
                        requested_url=url,
                        final_url=current_url,
                        status_code=status,
                        headers=headers,
                        body=b"",
                    )
                declared_length = self._declared_length(headers, max_bytes)
                body = self._read_bounded(
                    response,
                    max_bytes,
                    effective_deadline,
                    monotonic_fn,
                )
                if declared_length is not None and declared_length != len(body):
                    raise AcquisitionBlocked(
                        "Content-Length contradicts downloaded bytes",
                        code="invalid_content_length",
                    )
                return DownloadResponse(
                    requested_url=url,
                    final_url=current_url,
                    status_code=status,
                    headers=headers,
                    body=body,
                )
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()

    def _open(
        self,
        url: str,
        timeout_seconds: float,
        pinned_addresses: tuple[str, ...],
        deadline: float,
        monotonic: Callable[[], float],
    ):  # noqa: ANN202
        request = Request(
            url,
            headers={
                "Accept": "application/pdf",
                "User-Agent": "agent-app-secure-pdf-acquirer/1",
            },
            method="GET",
        )
        try:
            opener = self._opener or build_opener(
                ProxyHandler({}),
                _NoRedirectHandler(),
                _PinnedHTTPSHandler(
                    pinned_addresses,
                    monotonic=monotonic,
                    deadline=deadline,
                ),
            )
            return opener.open(request, timeout=timeout_seconds)
        except HTTPError as exc:
            return exc
        except (TimeoutError, socket.timeout):
            raise AcquisitionRetryable(
                "acquisition request timed out",
                code="request_timeout",
            ) from None
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                code = "request_timeout"
                message = "acquisition request timed out"
            else:
                code = "connection_failed"
                message = "acquisition connection failed"
            raise AcquisitionRetryable(message, code=code) from None
        except (ConnectionError, OSError):
            raise AcquisitionRetryable(
                "acquisition connection failed",
                code="connection_failed",
            ) from None

    @staticmethod
    def _status(response: object) -> int:
        value = getattr(response, "status", None)
        if value is None:
            value = getattr(response, "code", None)
        if isinstance(value, bool) or not isinstance(value, int):
            raise AcquisitionBlocked("download returned an invalid status", code="invalid_status")
        return value

    @staticmethod
    def _headers(response: object) -> dict[str, str]:
        source = getattr(response, "headers", None)
        if source is None:
            return {}
        try:
            result: dict[str, str] = {}
            seen: set[str] = set()
            for key, value in source.items():
                normalized_key = str(key).casefold()
                if normalized_key in seen and normalized_key in {
                    "content-length",
                    "content-type",
                    "location",
                }:
                    raise AcquisitionBlocked(
                        "duplicate security-sensitive header",
                        code="invalid_headers",
                    )
                seen.add(normalized_key)
                result[str(key)] = str(value)
            return result
        except AcquisitionBlocked:
            raise
        except Exception:
            raise AcquisitionBlocked("download returned invalid headers", code="invalid_headers") from None

    @staticmethod
    def _response_url(response: object, fallback: str) -> str:
        getter = getattr(response, "geturl", None)
        if not callable(getter):
            return fallback
        value = getter()
        return value if isinstance(value, str) else fallback

    @staticmethod
    def _header(headers: dict[str, str], name: str) -> str:
        matches = [value for key, value in headers.items() if key.casefold() == name.casefold()]
        if len(matches) > 1:
            raise AcquisitionBlocked("duplicate security-sensitive header", code="invalid_headers")
        return matches[0].strip() if matches else ""

    @classmethod
    def _declared_length(cls, headers: dict[str, str], max_bytes: int) -> int | None:
        raw = cls._header(headers, "content-length")
        return _parse_declared_content_length(raw, max_bytes)

    def _read_bounded(
        self,
        response: object,
        max_bytes: int,
        deadline: float,
        monotonic: Callable[[], float],
    ) -> bytes:
        read = getattr(response, "read", None)
        if not callable(read):
            raise AcquisitionBlocked("download response is not readable", code="invalid_response")
        chunks: list[bytes] = []
        total = 0
        while total <= max_bytes:
            remaining = max_bytes + 1 - total
            try:
                timeout = self._remaining_timeout(deadline, monotonic)
                self._set_response_socket_timeout(response, timeout)
                chunk = read(min(64 * 1024, remaining))
                self._remaining_timeout(deadline, monotonic)
            except (TimeoutError, socket.timeout):
                raise AcquisitionRetryable(
                    "acquisition request timed out",
                    code="request_timeout",
                ) from None
            except (ConnectionError, OSError):
                raise AcquisitionRetryable(
                    "acquisition connection failed",
                    code="connection_failed",
                ) from None
            if not isinstance(chunk, bytes):
                raise AcquisitionBlocked("download returned non-bytes content", code="invalid_response")
            if not chunk:
                break
            if len(chunk) > remaining:
                raise AcquisitionBlocked("download exceeds size limit", code="size_limit")
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise AcquisitionBlocked("download exceeds size limit", code="size_limit")
        return b"".join(chunks)

    def _validate_url(
        self,
        url: str,
        allowed_hosts: frozenset[str],
        deadline: float,
        monotonic: Callable[[], float],
    ) -> str:
        self._remaining_timeout(deadline, monotonic)
        host = self.url_policy.validate(
            url,
            allowed_hosts,
            deadline=deadline,
            monotonic=monotonic,
        )
        self._remaining_timeout(deadline, monotonic)
        return host

    @staticmethod
    def _remaining_timeout(deadline: float, monotonic: Callable[[], float]) -> float:
        return _remaining_deadline(deadline, monotonic)

    @staticmethod
    def _set_response_socket_timeout(response: object, timeout: float) -> None:
        for path in (
            ("fp", "raw", "_sock"),
            ("fp", "raw", "_connection", "sock"),
            ("fp", "_sock"),
            ("_sock",),
            ("sock",),
        ):
            target = response
            try:
                for attribute in path:
                    target = getattr(target, attribute)
            except (AttributeError, TypeError):
                continue
            setter = getattr(target, "settimeout", None)
            if callable(setter):
                try:
                    setter(timeout)
                except (AttributeError, OSError, TypeError, ValueError):
                    pass
                return


def source_id_for_candidate(candidate_id: str, content_sha256: str) -> str:
    if not isinstance(candidate_id, str) or not _IDENTIFIER.fullmatch(candidate_id):
        raise ValueError("candidate_id must be a stable identifier")
    if not isinstance(content_sha256, str) or not _SHA256.fullmatch(content_sha256):
        raise ValueError("content_sha256 must be a lowercase SHA-256 digest")
    candidate_suffix = candidate_id.removeprefix("candidate_")
    return f"src_open_{candidate_suffix}_{content_sha256[:12]}"


class SecureAcquisitionService:
    ACQUIRER_VERSION = "secure-pdf-acquirer-v1"

    def __init__(
        self,
        knowledge_root: Path | str,
        candidate_store: CandidateStore,
        license_reviews: LicenseReviewService,
        *,
        transport: BinaryTransport | None = None,
        resolver: HostResolver | None = None,
        policy: AcquisitionPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        self.candidate_store = candidate_store
        self.license_reviews = license_reviews
        self.resolver = resolver or SocketHostResolver()
        self.url_policy = UrlSafetyPolicy(self.resolver)
        self.policy = policy or AcquisitionPolicy()
        self.clock = clock or (lambda: datetime.now().astimezone())
        self.monotonic = monotonic
        self.transport = transport or UrllibBinaryTransport(
            resolver=self.resolver,
            monotonic=self.monotonic,
        )
        lock_key = str(self.knowledge_root / "quarantine" / "sources")
        with _PROCESS_LOCKS_GUARD:
            self._process_lock = _PROCESS_LOCKS.setdefault(lock_key, threading.RLock())

    def acquire(self, candidate_id: str) -> AcquisitionReport:
        deadline = self.monotonic() + self.policy.timeout_seconds
        _remaining_deadline(deadline, self.monotonic)
        try:
            candidate = self.candidate_store.get(candidate_id)
        except Exception:
            raise AcquisitionBlocked("candidate is unavailable", code="candidate_unavailable") from None
        if candidate.candidate_id != candidate_id:
            raise AcquisitionBlocked("candidate identity does not match request", code="candidate_unavailable")
        self._require_current_approval(candidate_id)
        return self._download_validate_promote(candidate, deadline)

    def report_path(self, candidate_id: str, content_sha256: str) -> Path:
        self._require_component(candidate_id, "candidate_id")
        self._require_digest(content_sha256)
        return self._confined_path(
            self.knowledge_root
            / "quarantine"
            / "sources"
            / candidate_id
            / content_sha256
            / "acquisition_report.json"
        )

    def _download_validate_promote(
        self,
        candidate: OpenSourceCandidate,
        deadline: float,
    ) -> AcquisitionReport:
        if not candidate.asset_url:
            raise AcquisitionBlocked("candidate has no approved asset URL", code="missing_asset_url")
        allowed_hosts = frozenset(candidate.allowed_asset_hosts)
        original_host = self.url_policy.validate(
            candidate.asset_url,
            allowed_hosts,
            deadline=deadline,
            monotonic=self.monotonic,
        )
        try:
            response = self.transport.download(
                candidate.asset_url,
                allowed_hosts=allowed_hosts,
                timeout_seconds=self.policy.timeout_seconds,
                max_bytes=self.policy.max_bytes,
                deadline=deadline,
                monotonic=self.monotonic,
            )
        except (AcquisitionBlocked, AcquisitionRetryable):
            raise
        except (TimeoutError, socket.timeout):
            raise AcquisitionRetryable(
                "acquisition request timed out",
                code="request_timeout",
            ) from None
        except (ConnectionError, OSError):
            raise AcquisitionRetryable(
                "acquisition connection failed",
                code="connection_failed",
            ) from None
        except Exception:
            raise AcquisitionBlocked("download transport failed", code="transport_failure") from None
        if not isinstance(response, DownloadResponse):
            raise AcquisitionBlocked("download transport returned an invalid response")

        try:
            final_host = self.url_policy.validate(
                response.final_url,
                allowed_hosts,
                deadline=deadline,
                monotonic=self.monotonic,
            )
        except AcquisitionBlocked as exc:
            if not isinstance(response.final_url, str):
                raise exc
            try:
                redirect_host = self.url_policy.normalize_host(
                    urlsplit(response.final_url).hostname or ""
                )
            except (AcquisitionBlocked, TypeError, ValueError):
                raise exc
            if redirect_host != original_host:
                raise AcquisitionBlocked(
                    "redirect host changed",
                    code="redirect_host_changed",
                ) from None
            raise
        if final_host != original_host:
            raise AcquisitionBlocked("redirect host changed", code="redirect_host_changed")
        self._validate_status(response.status_code)
        mime_type = self._normalized_content_type(response.headers)
        if mime_type not in self.policy.allowed_mime_types:
            raise AcquisitionBlocked("download MIME type is not allowed", code="mime_type")
        if not isinstance(response.body, bytes):
            raise AcquisitionBlocked("download body must be bytes", code="invalid_response")
        declared_length = self._declared_length(response.headers)
        actual_length = len(response.body)
        if actual_length > self.policy.max_bytes:
            raise AcquisitionBlocked("download exceeds size limit", code="size_limit")
        if declared_length is not None and declared_length != actual_length:
            raise AcquisitionBlocked(
                "Content-Length contradicts downloaded bytes",
                code="invalid_content_length",
            )

        approval_guard_entered = False
        try:
            with self.license_reviews.current_approved_review_guard(
                candidate.candidate_id
            ):
                approval_guard_entered = True
                # Lock order: license shared lock -> process RLock -> publication flock.
                with self._process_lock:
                    with self._publication_flock():
                        return self._store_validate_publish(
                            candidate,
                            response,
                            mime_type,
                            original_host,
                            deadline,
                        )
        except Exception:
            if not approval_guard_entered:
                raise AcquisitionBlocked(
                    "a current approved license is required",
                    code="license_not_approved",
                ) from None
            raise

    def _require_current_approval(self, candidate_id: str) -> None:
        try:
            self.license_reviews.latest_approved_review(candidate_id)
        except Exception:
            raise AcquisitionBlocked(
                "a current approved license is required",
                code="license_not_approved",
            ) from None

    def _store_validate_publish(
        self,
        candidate: OpenSourceCandidate,
        response: DownloadResponse,
        mime_type: str,
        original_host: str,
        deadline: float,
    ) -> AcquisitionReport:
        self._require_secure_platform()
        candidate_id = candidate.candidate_id
        self._require_component(candidate_id, "candidate_id")
        with self._secure_directory(("quarantine", "sources", candidate_id), create=True) as candidate_fd:
            self._recover_download_temps(candidate_fd)
            temporary_name = f".download-{uuid4().hex}.tmp"
            self._write_new_file(candidate_fd, temporary_name, response.body, mode=0o600)
            try:
                stored_bytes = self._read_regular_file(
                    candidate_fd,
                    temporary_name,
                    max_bytes=self.policy.max_bytes,
                    require_immutable=False,
                )
                if stored_bytes != response.body:
                    raise AcquisitionBlocked("quarantine temporary bytes changed", code="file_changed")
                page_count = self._validate_pdf(stored_bytes)
                content_sha256 = hashlib.sha256(stored_bytes).hexdigest()
                source_id = source_id_for_candidate(candidate_id, content_sha256)
                quarantine_path = self._quarantine_path(candidate_id, content_sha256)
                acquired_path = self._acquired_path(source_id, content_sha256)
                sanitized_final_url = self._sanitized_report_url(response.final_url)
                self._recover_publication_state(candidate_id, source_id, content_sha256)
                existing = self._reuse_existing_report(
                    candidate_id=candidate_id,
                    source_id=source_id,
                    content_sha256=content_sha256,
                    expected_bytes=stored_bytes,
                    expected_page_count=page_count,
                    expected_quarantine_path=quarantine_path,
                    expected_acquired_path=acquired_path,
                    allowed_hosts=frozenset(candidate.allowed_asset_hosts),
                    original_host=original_host,
                    deadline=deadline,
                )
                if existing is not None:
                    return existing

                report = AcquisitionReport(
                    candidate_id=candidate_id,
                    source_id=source_id,
                    final_url=sanitized_final_url,
                    mime_type=mime_type,
                    byte_count=len(stored_bytes),
                    page_count=page_count,
                    content_sha256=content_sha256,
                    quarantine_path=str(quarantine_path),
                    acquired_path=str(acquired_path),
                    acquired_at=self._now_iso(),
                    validation_codes=list(_VALIDATION_CODES),
                )
                self._publish_source(candidate_id, content_sha256, stored_bytes)
                self._publish_acquired(source_id, content_sha256, stored_bytes)
                return self._publish_report(candidate_id, content_sha256, report)
            finally:
                self._unlink_if_present(candidate_fd, temporary_name)

    def _validate_status(self, status_code: int) -> None:
        if isinstance(status_code, bool) or not isinstance(status_code, int):
            raise AcquisitionBlocked("download returned an invalid status", code="invalid_status")
        if 500 <= status_code <= 599:
            raise AcquisitionRetryable("upstream server failed", code="upstream_5xx")
        if 400 <= status_code <= 499:
            raise AcquisitionBlocked("upstream rejected the download", code="upstream_4xx")
        if 300 <= status_code <= 399:
            raise AcquisitionBlocked("redirect was not safely resolved", code="invalid_redirect")
        if not 200 <= status_code <= 299:
            raise AcquisitionBlocked("download returned a non-success status", code="invalid_status")

    def _normalized_content_type(self, headers: dict[str, str]) -> str:
        raw = self._single_header(headers, "content-type")
        return raw.split(";", 1)[0].strip().casefold()

    def _declared_length(self, headers: dict[str, str]) -> int | None:
        raw = self._single_header(headers, "content-length")
        return _parse_declared_content_length(raw, self.policy.max_bytes)

    @staticmethod
    def _single_header(headers: dict[str, str], name: str) -> str:
        if not isinstance(headers, dict):
            raise AcquisitionBlocked("download headers are invalid", code="invalid_headers")
        values = [value for key, value in headers.items() if isinstance(key, str) and key.casefold() == name]
        if len(values) > 1 or any(not isinstance(value, str) for value in values):
            raise AcquisitionBlocked("download headers are invalid", code="invalid_headers")
        return values[0].strip() if values else ""

    def _validate_pdf(self, body: bytes) -> int:
        if body.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
            raise AcquisitionBlocked("archives are not accepted", code="archive_rejected")
        if not body.startswith(b"%PDF-"):
            raise AcquisitionBlocked("download does not have PDF magic", code="pdf_magic")
        if not _PDF_HEADER.match(body[:16]) or b"%%EOF" not in body[-2048:]:
            raise AcquisitionBlocked("PDF header or trailer is malformed", code="pdf_corrupt")
        try:
            document = fitz.open(stream=body, filetype="pdf")
        except Exception:
            raise AcquisitionBlocked("PDF is corrupt", code="pdf_corrupt") from None
        try:
            encrypt_key_type = document.xref_get_key(-1, "Encrypt")[0]
            if document.needs_pass or encrypt_key_type != "null":
                raise AcquisitionBlocked("encrypted PDFs are not accepted", code="pdf_encrypted")
            if document.is_repaired:
                raise AcquisitionBlocked("PDF required structural repair", code="pdf_corrupt")
            page_count = document.page_count
            if page_count < 1:
                raise AcquisitionBlocked("PDF has zero pages", code="page_limit")
            if page_count > self.policy.max_pages:
                raise AcquisitionBlocked("PDF exceeds page limit", code="page_limit")
            return page_count
        except AcquisitionBlocked:
            raise
        except Exception:
            raise AcquisitionBlocked("PDF is corrupt", code="pdf_corrupt") from None
        finally:
            document.close()

    def _reuse_existing_report(
        self,
        *,
        candidate_id: str,
        source_id: str,
        content_sha256: str,
        expected_bytes: bytes,
        expected_page_count: int,
        expected_quarantine_path: Path,
        expected_acquired_path: Path,
        allowed_hosts: frozenset[str],
        original_host: str,
        deadline: float,
    ) -> AcquisitionReport | None:
        with self._secure_directory(
            ("quarantine", "sources", candidate_id, content_sha256),
            create=True,
        ) as digest_fd:
            if not self._entry_exists(digest_fd, "acquisition_report.json"):
                return None
            if not self._entry_exists(digest_fd, "source.pdf"):
                raise AcquisitionBlocked("existing acquisition report has no source", code="existing_conflict")
            source_bytes = self._read_regular_file(
                digest_fd,
                "source.pdf",
                max_bytes=self.policy.max_bytes,
                require_immutable=True,
            )
            if source_bytes != expected_bytes:
                raise AcquisitionBlocked("conflicting existing quarantine source", code="existing_conflict")
            report = self._read_report(digest_fd)
        if (
            report.candidate_id != candidate_id
            or report.source_id != source_id
            or report.content_sha256 != content_sha256
            or report.byte_count != len(expected_bytes)
            or report.page_count != expected_page_count
            or report.mime_type != "application/pdf"
            or report.quarantine_path != str(expected_quarantine_path)
            or report.acquired_path != str(expected_acquired_path)
            or list(report.validation_codes) != list(_VALIDATION_CODES)
        ):
            raise AcquisitionBlocked("conflicting existing acquisition report", code="existing_conflict")
        report_host = self.url_policy.validate(
            report.final_url,
            allowed_hosts,
            deadline=deadline,
            monotonic=self.monotonic,
        )
        if report_host != original_host:
            raise AcquisitionBlocked("existing report has an unsafe URL", code="existing_conflict")
        with self._secure_directory(("acquired", source_id), create=False) as acquired_fd:
            acquired_bytes = self._read_regular_file(
                acquired_fd,
                f"{content_sha256}.pdf",
                max_bytes=self.policy.max_bytes,
                require_immutable=True,
            )
        if acquired_bytes != expected_bytes:
            raise AcquisitionBlocked("conflicting existing acquired source", code="existing_conflict")
        return report

    def _publish_source(self, candidate_id: str, digest: str, body: bytes) -> None:
        with self._secure_directory(
            ("quarantine", "sources", candidate_id, digest),
            create=True,
        ) as directory_fd:
            self._publish_immutable_bytes(directory_fd, "source.pdf", body, self.policy.max_bytes)

    @contextmanager
    def _publication_flock(self) -> Iterator[None]:
        self._require_secure_platform()
        assert fcntl is not None
        lock_name = ".publication.lock"
        with self._secure_directory(("quarantine", "sources"), create=True) as sources_fd:
            created = False
            flags = os.O_RDWR | os.O_NOFOLLOW
            try:
                try:
                    descriptor = os.open(
                        lock_name,
                        flags | os.O_CREAT | os.O_EXCL,
                        0o600,
                        dir_fd=sources_fd,
                    )
                    created = True
                except FileExistsError:
                    descriptor = os.open(lock_name, flags, dir_fd=sources_fd)
            except OSError as exc:
                raise AcquisitionBlocked(
                    "secure publication lock open failed",
                    code="unsafe_path",
                ) from exc
            try:
                if created:
                    os.fchmod(descriptor, 0o600)
                    os.fsync(descriptor)
                    self._fsync_directory(sources_fd)
                self._require_lock_identity(sources_fd, lock_name, descriptor)
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                except OSError as exc:
                    raise AcquisitionBlocked(
                        "publication lock acquisition failed",
                        code="publication_failed",
                    ) from exc
                try:
                    self._require_lock_identity(sources_fd, lock_name, descriptor)
                    yield
                finally:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    @staticmethod
    def _require_lock_identity(directory_fd: int, name: str, descriptor: int) -> None:
        try:
            opened = os.fstat(descriptor)
            path_entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as exc:
            raise AcquisitionBlocked("publication lock identity changed", code="unsafe_path") from exc
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or stat.S_IMODE(opened.st_mode) != 0o600
            or opened.st_dev != path_entry.st_dev
            or opened.st_ino != path_entry.st_ino
        ):
            raise AcquisitionBlocked("publication lock identity changed", code="unsafe_path")

    def _recover_publication_state(
        self,
        candidate_id: str,
        source_id: str,
        digest: str,
    ) -> None:
        with self._secure_directory(
            ("quarantine", "sources", candidate_id, digest),
            create=True,
        ) as digest_fd:
            self._recover_publication_directory(
                digest_fd,
                ("source.pdf", "acquisition_report.json"),
            )
        try:
            with self._secure_directory(("acquired", source_id), create=False) as acquired_fd:
                self._recover_publication_directory(acquired_fd, (f"{digest}.pdf",))
        except AcquisitionBlocked as exc:
            if exc.code != "existing_conflict":
                raise

    def _recover_download_temps(self, directory_fd: int) -> None:
        recognized: list[str] = []
        try:
            with os.scandir(directory_fd) as entries:
                for entry_count, entry in enumerate(entries, start=1):
                    if entry_count > _TEMP_SCAN_MAX_ENTRIES:
                        raise AcquisitionBlocked(
                            "download temporary scan exceeds safety limit",
                            code="unsafe_path",
                        )
                    if _DOWNLOAD_TEMP.fullmatch(entry.name):
                        recognized.append(entry.name)
        except AcquisitionBlocked:
            raise
        except OSError as exc:
            raise AcquisitionBlocked(
                "download temporary recovery inspection failed",
                code="unsafe_path",
            ) from exc
        if len(recognized) > _STALE_DOWNLOAD_MAX_COUNT:
            raise AcquisitionBlocked(
                "download temporary count exceeds safety limit",
                code="unsafe_path",
            )
        for name in sorted(recognized):
            descriptor, metadata = self._open_verified_entry(directory_fd, name)
            try:
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_nlink != 1
                    or stat.S_IMODE(metadata.st_mode) != 0o600
                ):
                    raise AcquisitionBlocked(
                        "stale download temporary is unsafe",
                        code="unsafe_path",
                    )
                self._unlink_verified_entry(directory_fd, name, descriptor, metadata)
            finally:
                os.close(descriptor)

    def _recover_publication_directory(
        self,
        directory_fd: int,
        expected_finals: tuple[str, ...],
    ) -> None:
        try:
            names = sorted(os.listdir(directory_fd))
        except OSError as exc:
            raise AcquisitionBlocked("publication recovery inspection failed", code="unsafe_path") from exc
        for name in names:
            if not _PUBLISH_TEMP.fullmatch(name):
                continue
            temporary_fd, temporary = self._open_verified_entry(directory_fd, name)
            try:
                if not stat.S_ISREG(temporary.st_mode):
                    raise AcquisitionBlocked("stale publication entry is unsafe", code="unsafe_path")
                if stat.S_IMODE(temporary.st_mode) != 0o400:
                    raise AcquisitionBlocked("stale publication entry has unsafe mode", code="unsafe_path")
                if temporary.st_nlink == 1:
                    self._unlink_verified_entry(directory_fd, name, temporary_fd, temporary)
                    continue
                if temporary.st_nlink != 2:
                    raise AcquisitionBlocked("stale publication hardlink is unsafe", code="unsafe_path")

                matching_final: tuple[int, os.stat_result] | None = None
                for final_name in expected_finals:
                    if not self._entry_exists(directory_fd, final_name):
                        continue
                    final_fd, final_metadata = self._open_verified_entry(directory_fd, final_name)
                    if (
                        final_metadata.st_dev == temporary.st_dev
                        and final_metadata.st_ino == temporary.st_ino
                    ):
                        matching_final = (final_fd, final_metadata)
                        break
                    os.close(final_fd)
                if matching_final is None:
                    raise AcquisitionBlocked("stale publication hardlink is unauthorized", code="unsafe_path")
                final_fd, final_metadata = matching_final
                try:
                    if (
                        not stat.S_ISREG(final_metadata.st_mode)
                        or final_metadata.st_nlink != 2
                        or stat.S_IMODE(final_metadata.st_mode) != 0o400
                    ):
                        raise AcquisitionBlocked("immutable publication final is unsafe", code="unsafe_path")
                    self._unlink_verified_entry(directory_fd, name, temporary_fd, temporary)
                    if os.fstat(final_fd).st_nlink != 1:
                        raise AcquisitionBlocked("immutable publication final has extra links", code="unsafe_path")
                finally:
                    os.close(final_fd)
            finally:
                os.close(temporary_fd)
        for final_name in expected_finals:
            if not self._entry_exists(directory_fd, final_name):
                continue
            final_fd, metadata = self._open_verified_entry(directory_fd, final_name)
            try:
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                    raise AcquisitionBlocked(
                        "immutable publication final is not an unlinked regular file",
                        code="unsafe_path",
                    )
                if stat.S_IMODE(metadata.st_mode) != 0o400:
                    raise AcquisitionBlocked("immutable publication final has unsafe mode", code="unsafe_path")
            finally:
                os.close(final_fd)

    @staticmethod
    def _open_verified_entry(directory_fd: int, name: str) -> tuple[int, os.stat_result]:
        try:
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
        except OSError as exc:
            raise AcquisitionBlocked("publication recovery entry is unsafe", code="unsafe_path") from exc
        try:
            opened = os.fstat(descriptor)
            path_entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if opened.st_dev != path_entry.st_dev or opened.st_ino != path_entry.st_ino:
                raise AcquisitionBlocked("publication recovery entry changed", code="unsafe_path")
            return descriptor, opened
        except Exception:
            os.close(descriptor)
            raise

    def _unlink_verified_entry(
        self,
        directory_fd: int,
        name: str,
        descriptor: int,
        expected: os.stat_result,
    ) -> None:
        try:
            current = os.fstat(descriptor)
            path_entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if (
                current.st_dev != expected.st_dev
                or current.st_ino != expected.st_ino
                or current.st_mode != expected.st_mode
                or current.st_nlink != expected.st_nlink
                or current.st_size != expected.st_size
                or current.st_mtime_ns != expected.st_mtime_ns
                or current.st_ctime_ns != expected.st_ctime_ns
                or path_entry.st_dev != expected.st_dev
                or path_entry.st_ino != expected.st_ino
            ):
                raise AcquisitionBlocked("publication recovery entry changed", code="unsafe_path")
            os.unlink(name, dir_fd=directory_fd)
        except AcquisitionBlocked:
            raise
        except OSError as exc:
            raise AcquisitionBlocked("publication recovery cleanup failed", code="cleanup_failed") from exc
        try:
            if os.fstat(descriptor).st_nlink != expected.st_nlink - 1:
                raise AcquisitionBlocked("publication recovery link count changed", code="unsafe_path")
        finally:
            self._fsync_directory(directory_fd)

    def _publish_acquired(self, source_id: str, digest: str, body: bytes) -> None:
        with self._secure_directory(("acquired", source_id), create=True) as directory_fd:
            self._publish_immutable_bytes(
                directory_fd,
                f"{digest}.pdf",
                body,
                self.policy.max_bytes,
            )

    def _publish_report(
        self,
        candidate_id: str,
        digest: str,
        report: AcquisitionReport,
    ) -> AcquisitionReport:
        payload = json.dumps(
            to_json_dict(report),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        with self._secure_directory(
            ("quarantine", "sources", candidate_id, digest),
            create=True,
        ) as directory_fd:
            if self._entry_exists(directory_fd, "acquisition_report.json"):
                existing = self._read_report(directory_fd)
                if not self._reports_describe_same_publication(existing, report):
                    raise AcquisitionBlocked(
                        "conflicting existing acquisition report",
                        code="existing_conflict",
                    )
                return existing
            temporary_name = f".publish-{uuid4().hex}.tmp"
            self._write_new_file(directory_fd, temporary_name, payload, mode=0o400)
            try:
                try:
                    os.link(
                        temporary_name,
                        "acquisition_report.json",
                        src_dir_fd=directory_fd,
                        dst_dir_fd=directory_fd,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    pass
                except OSError as exc:
                    raise AcquisitionBlocked(
                        "immutable report publication failed",
                        code="publication_failed",
                    ) from exc
                self._fsync_directory(directory_fd)
            finally:
                self._unlink_if_present(directory_fd, temporary_name)
            existing = self._read_report(directory_fd)
            if not self._reports_describe_same_publication(existing, report):
                raise AcquisitionBlocked(
                    "conflicting existing acquisition report",
                    code="existing_conflict",
                )
            return existing

    @staticmethod
    def _reports_describe_same_publication(
        existing: AcquisitionReport,
        expected: AcquisitionReport,
    ) -> bool:
        return all(
            getattr(existing, field.name) == getattr(expected, field.name)
            for field in fields(AcquisitionReport)
            if field.name != "acquired_at"
        )

    def _read_report(self, directory_fd: int) -> AcquisitionReport:
        raw = self._read_regular_file(
            directory_fd,
            "acquisition_report.json",
            max_bytes=_REPORT_MAX_BYTES,
            require_immutable=True,
        )
        try:
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError
            expected_fields = {field.name for field in fields(AcquisitionReport)}
            if set(payload) != expected_fields:
                raise ValueError
            report = from_json_dict(AcquisitionReport, payload)
        except Exception:
            raise AcquisitionBlocked("existing acquisition report is invalid", code="existing_conflict") from None
        canonical = json.dumps(
            to_json_dict(report),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        if canonical != raw:
            raise AcquisitionBlocked("existing acquisition report is not canonical", code="existing_conflict")
        return report

    def _publish_immutable_bytes(
        self,
        directory_fd: int,
        final_name: str,
        body: bytes,
        max_bytes: int,
    ) -> None:
        if len(body) > max_bytes:
            raise AcquisitionBlocked("publication exceeds bounded size", code="size_limit")
        if self._entry_exists(directory_fd, final_name):
            existing = self._read_regular_file(
                directory_fd,
                final_name,
                max_bytes=max_bytes,
                require_immutable=True,
            )
            if existing != body:
                raise AcquisitionBlocked("conflicting existing immutable file", code="existing_conflict")
            return
        temporary_name = f".publish-{uuid4().hex}.tmp"
        self._write_new_file(directory_fd, temporary_name, body, mode=0o400)
        try:
            try:
                os.link(
                    temporary_name,
                    final_name,
                    src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except FileExistsError:
                pass
            except OSError as exc:
                raise AcquisitionBlocked("immutable publication failed", code="publication_failed") from exc
            self._fsync_directory(directory_fd)
        finally:
            self._unlink_if_present(directory_fd, temporary_name)
        existing = self._read_regular_file(
            directory_fd,
            final_name,
            max_bytes=max_bytes,
            require_immutable=True,
        )
        if existing != body:
            raise AcquisitionBlocked("conflicting existing immutable file", code="existing_conflict")

    def _write_new_file(self, directory_fd: int, name: str, body: bytes, *, mode: int) -> None:
        try:
            descriptor = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                mode,
                dir_fd=directory_fd,
            )
        except OSError as exc:
            raise AcquisitionBlocked("secure temporary file creation failed", code="unsafe_path") from exc
        try:
            os.fchmod(descriptor, mode)
            written = 0
            while written < len(body):
                count = os.write(descriptor, body[written : written + 64 * 1024])
                if count <= 0:
                    raise OSError("short write")
                written += count
                if written > self.policy.max_bytes and name.startswith(".download-"):
                    raise AcquisitionBlocked("download exceeds size limit", code="size_limit")
            os.fsync(descriptor)
        except Exception:
            os.close(descriptor)
            self._unlink_if_present(directory_fd, name)
            raise
        else:
            os.close(descriptor)

    def _read_regular_file(
        self,
        directory_fd: int,
        name: str,
        *,
        max_bytes: int,
        require_immutable: bool,
    ) -> bytes:
        try:
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
        except OSError as exc:
            raise AcquisitionBlocked("secure file open failed", code="unsafe_path") from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise AcquisitionBlocked("file is not an unlinked regular file", code="unsafe_path")
            if require_immutable and before.st_mode & 0o222:
                raise AcquisitionBlocked("immutable file is writable", code="unsafe_path")
            if before.st_size > max_bytes:
                raise AcquisitionBlocked("stored file exceeds bounded size", code="size_limit")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(descriptor, min(64 * 1024, max_bytes + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    raise AcquisitionBlocked("stored file exceeds bounded size", code="size_limit")
            after = os.fstat(descriptor)
            if (
                before.st_dev != after.st_dev
                or before.st_ino != after.st_ino
                or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns
                or after.st_nlink != 1
            ):
                raise AcquisitionBlocked("stored file changed during verification", code="file_changed")
            body = b"".join(chunks)
            if len(body) != before.st_size:
                raise AcquisitionBlocked("stored file size changed", code="file_changed")
            return body
        finally:
            os.close(descriptor)

    @contextmanager
    def _secure_directory(
        self,
        parts: tuple[str, ...],
        *,
        create: bool,
    ) -> Iterator[int]:
        self._require_secure_platform()
        self.knowledge_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptors: list[int] = []
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            root_fd = os.open(self.knowledge_root, flags)
            descriptors.append(root_fd)
            self._require_directory_descriptor(root_fd)
            current = root_fd
            for part in parts:
                self._require_component(part, "path component")
                if create:
                    try:
                        os.mkdir(part, 0o700, dir_fd=current)
                    except FileExistsError:
                        pass
                    except OSError as exc:
                        raise AcquisitionBlocked(
                            "secure directory creation failed",
                            code="unsafe_path",
                        ) from exc
                    else:
                        self._fsync_directory(current)
                try:
                    child = os.open(part, flags, dir_fd=current)
                except OSError as exc:
                    if not create and exc.errno == errno.ENOENT:
                        raise AcquisitionBlocked("required immutable directory is missing", code="existing_conflict") from exc
                    raise AcquisitionBlocked("secure directory traversal failed", code="unsafe_path") from exc
                descriptors.append(child)
                self._require_directory_descriptor(child)
                current = child
            yield current
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    @staticmethod
    def _require_directory_descriptor(descriptor: int) -> None:
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode):
            raise AcquisitionBlocked("filesystem path is not a directory", code="unsafe_path")

    @staticmethod
    def _entry_exists(directory_fd: int, name: str) -> bool:
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise AcquisitionBlocked("filesystem entry inspection failed", code="unsafe_path") from exc
        return True

    def _unlink_if_present(self, directory_fd: int, name: str) -> None:
        try:
            os.unlink(name, dir_fd=directory_fd)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise AcquisitionBlocked("temporary file cleanup failed", code="cleanup_failed") from exc
        self._fsync_directory(directory_fd)

    @staticmethod
    def _fsync_directory(directory_fd: int) -> None:
        try:
            os.fsync(directory_fd)
        except OSError as exc:
            raise AcquisitionBlocked("directory fsync failed", code="publication_failed") from exc

    def _quarantine_path(self, candidate_id: str, digest: str) -> Path:
        return self._confined_path(
            self.knowledge_root
            / "quarantine"
            / "sources"
            / candidate_id
            / digest
            / "source.pdf"
        )

    def _acquired_path(self, source_id: str, digest: str) -> Path:
        return self._confined_path(
            self.knowledge_root / "acquired" / source_id / f"{digest}.pdf"
        )

    def _confined_path(self, path: Path) -> Path:
        try:
            return ensure_within(path, self.knowledge_root)
        except ValueError:
            raise AcquisitionBlocked("filesystem path escapes knowledge root", code="unsafe_path") from None

    @staticmethod
    def _sanitized_report_url(url: str) -> str:
        parsed = urlsplit(url)
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))

    def _now_iso(self) -> str:
        value = self.clock()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise AcquisitionBlocked("clock must return a timezone-aware datetime", code="invalid_clock")
        return value.replace(microsecond=0).isoformat()

    @staticmethod
    def _require_component(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value) or value in {".", ".."}:
            raise AcquisitionBlocked(f"{field_name} is unsafe", code="unsafe_path")

    @staticmethod
    def _require_digest(value: str) -> None:
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise AcquisitionBlocked("content digest is invalid", code="unsafe_path")

    @staticmethod
    def _require_secure_platform() -> None:
        if not _SECURE_POSIX_SUPPORTED:
            raise AcquisitionBlocked(
                "secure acquisition persistence is unavailable on this platform",
                code="secure_persistence_unavailable",
            )
