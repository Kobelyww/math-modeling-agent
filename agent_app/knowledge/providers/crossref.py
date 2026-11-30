from __future__ import annotations

from urllib.parse import urlencode

from agent_app.knowledge.pilot_contracts import OpenSourceCandidate
from agent_app.knowledge.providers.base import (
    BoundedMetadataProvider,
    DiscoveryQuery,
    MetadataTransport,
    ProviderDiscoveryError,
    ProviderPage,
    candidate_from_metadata,
    doi_url,
    extract_authors,
    extract_language,
    extract_year,
    license_value,
    normalized_doi,
    optional_https_url,
    required_https_url,
    safe_id,
    text_value,
    validate_pagination_token,
)


CROSSREF_API = "https://api.crossref.org/works"


class CrossrefDiscoveryProvider(BoundedMetadataProvider):
    name = "crossref"
    api_url = CROSSREF_API
    api_host = "api.crossref.org"

    def __init__(
        self,
        transport: MetadataTransport | None = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(transport, headers=headers)

    def _initial_url(self, query: DiscoveryQuery) -> str:
        return self._url(query, cursor="*")

    def _url(self, query: DiscoveryQuery, *, cursor: str) -> str:
        query_string = urlencode(
            [
                ("query", query.text),
                ("rows", str(min(query.max_records, 500))),
                ("cursor", cursor),
            ]
        )
        return f"{CROSSREF_API}?{query_string}"

    def _parse_page(
        self,
        payload: object,
        *,
        query: DiscoveryQuery,
        current_url: str,
    ) -> ProviderPage:
        if not isinstance(payload, dict):
            raise ProviderDiscoveryError("crossref payload must be a JSON object")
        message = payload.get("message")
        if not isinstance(message, dict):
            raise ProviderDiscoveryError("crossref message must be a JSON object")
        records = self._record_objects(message.get("items"))
        if message.get("next_url"):
            raise ProviderDiscoveryError(
                "crossref pagination rejects response-supplied URLs"
            )
        next_url = ""
        cursor = message.get("next-cursor", "")
        if cursor is not None and cursor != "":
            cursor = validate_pagination_token(
                cursor,
                provider=self.name,
                field_name="cursor",
            )
            next_url = self._validate_pagination_url(
                self._url(query, cursor=cursor)
            )
        return ProviderPage(records=records, next_url=next_url)

    def _normalize_record(
        self,
        raw_record: dict[str, object],
        *,
        query: DiscoveryQuery,
        discovered_at: str,
    ) -> OpenSourceCandidate:
        landing_page_url = required_https_url(
            raw_record.get("URL"),
            field_name="Crossref landing page URL",
        )
        doi = normalized_doi(raw_record.get("DOI"))
        provider_record_id = safe_id(doi) if doi else f"url-{safe_id(landing_page_url)}"
        asset_url = ""
        links = raw_record.get("link")
        if isinstance(links, list):
            for link in links:
                if not isinstance(link, dict):
                    continue
                content_type = text_value(link.get("content-type")).casefold()
                url = optional_https_url(
                    link.get("URL"),
                    field_name="Crossref asset URL",
                )
                if url and (
                    content_type == "application/pdf" or url.casefold().endswith(".pdf")
                ):
                    asset_url = url
                    break
        license_hint = license_value(raw_record.get("license"))
        if license_hint.startswith("https://"):
            license_hint = optional_https_url(
                license_hint,
                field_name="Crossref license hint URL",
            )
        return candidate_from_metadata(
            provider=self.name,
            provider_record_id=provider_record_id,
            query_id=query.query_id,
            title=text_value(raw_record.get("title")),
            authors=extract_authors(raw_record.get("author")),
            year=extract_year(
                raw_record.get("issued")
                or raw_record.get("published")
                or raw_record.get("published-print")
            ),
            language=extract_language(
                raw_record.get("language"), fallback=query.language
            ),
            category=query.category,
            canonical_url=doi_url(doi) or landing_page_url,
            landing_page_url=landing_page_url,
            asset_url=asset_url,
            source_type=text_value(raw_record.get("type")),
            discovered_at=discovered_at,
            raw_record=raw_record,
            doi=doi,
            license_hint=license_hint,
            abstract=text_value(raw_record.get("abstract")),
        )


__all__ = ["CROSSREF_API", "CrossrefDiscoveryProvider"]
