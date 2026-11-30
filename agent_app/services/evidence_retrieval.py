from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol

from agent_app.domain.contracts import EvidenceItem


class MimoSearchClient(Protocol):
    def search(self, query: str, limit: int) -> list[dict]:
        raise NotImplementedError


class MimoEvidenceRetriever:
    def __init__(self, client: MimoSearchClient, enabled: bool = True) -> None:
        self.client = client
        self.enabled = enabled

    def retrieve(self, query: str, top_k: int = 5, recommended_use: str = "method_reference") -> list[EvidenceItem]:
        if not self.enabled:
            return []
        cards = self.client.search(query, limit=top_k)
        retrieved_at = datetime.now().replace(microsecond=0).isoformat()
        return [
            EvidenceItem(
                evidence_id=f"mimo_{index}",
                title=str(card.get("title", "")).strip(),
                source=str(card.get("url") or card.get("source") or "").strip(),
                summary=str(card.get("summary", "")).strip(),
                relevance=str(card.get("relevance", "")).strip(),
                credibility_risk=str(card.get("credibility_risk", "")).strip(),
                retrieved_at=retrieved_at,
                recommended_use=recommended_use,
            )
            for index, card in enumerate(cards, start=1)
            if card.get("title") and (card.get("url") or card.get("source"))
        ]


class MimoTextSearchClient:
    """Adapt the governed Mimo JSON search API to evidence retrieval."""

    def __init__(self, generator: Any) -> None:
        if not hasattr(generator, "search_json"):
            raise ValueError("Mimo text search requires a search_json generator")
        self.generator = generator

    def search(self, query: str, limit: int) -> list[dict]:
        payload = self.generator.search_json(
            query=query,
            language="zh",
            category="method_reference",
            max_results=limit,
        )
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            return []
        cards = []
        for item in results:
            if not isinstance(item, dict):
                continue
            authors = item.get("authors")
            author_text = ", ".join(authors) if isinstance(authors, list) else ""
            year = item.get("year")
            cards.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("canonical_url") or item.get("asset_url") or "",
                    "summary": f"{author_text} ({year})".strip(),
                    "relevance": f"Potential method reference for: {query}",
                    "credibility_risk": (
                        "Mimo search metadata is unverified; validate the canonical "
                        "source and license before citing factual claims."
                    ),
                }
            )
        return cards
