from __future__ import annotations

import json
from pathlib import Path

from agent_app.knowledge.contracts import (
    CoverageState,
    KnowledgeIndexManifest,
    KnowledgeQuery,
    RetrievalBundle,
)
from agent_app.knowledge.index import KnowledgeIndexService
from agent_app.knowledge.retrieval import CompetitionKnowledgeRetriever
from agent_app.infra.paths import ensure_within, validate_run_id
from agent_app.rag import PaperRAG


class RagService:
    def __init__(
        self,
        index_root: Path,
        embedding_api_key: str | None = None,
        *,
        knowledge_root: Path | None = None,
        knowledge_index_root: Path | None = None,
        retrieval_trace_root: Path | None = None,
    ) -> None:
        self.index_root = Path(index_root).resolve()
        self.embedding_api_key = embedding_api_key
        self._instances: dict[str, PaperRAG] = {}
        self.knowledge_root = Path(knowledge_root).resolve() if knowledge_root else None
        self._knowledge_index_service: KnowledgeIndexService | None = None
        self._knowledge_retriever: CompetitionKnowledgeRetriever | None = None
        if self.knowledge_root is not None:
            structured_index_root = (
                Path(knowledge_index_root).resolve()
                if knowledge_index_root is not None
                else self.index_root / "competition_knowledge"
            )
            self._knowledge_index_service = KnowledgeIndexService(
                self.knowledge_root,
                structured_index_root,
            )
            self._knowledge_retriever = CompetitionKnowledgeRetriever(
                self._knowledge_index_service,
                trace_root=retrieval_trace_root,
            )

    def _index_path(self, run_id: str) -> Path:
        safe_run_id = validate_run_id(run_id)
        return ensure_within(self.index_root / f"{safe_run_id}_rag.pkl", self.index_root)

    def build_index(self, knowledge_dir: Path, run_id: str) -> dict:
        self.index_root.mkdir(parents=True, exist_ok=True)
        index_path = self._index_path(run_id)
        rag = PaperRAG(
            knowledge_dir=Path(knowledge_dir),
            index_path=index_path,
            embedding_api_key=self.embedding_api_key,
        )
        stats = rag.build_index()
        self._instances[run_id] = rag
        return stats

    def query(self, query: str, run_id: str, top_k: int = 6) -> list[str]:
        index_path = self._index_path(run_id)
        rag = self._instances.get(run_id)
        if rag is None:
            rag = PaperRAG(knowledge_dir=self.index_root, index_path=index_path)
            if not rag.load_index():
                return []
            self._instances[run_id] = rag
        return [chunk.content for chunk in rag.query(query, top_k=top_k)]

    def build_knowledge_index(
        self,
        index_version: str,
        coverage_state: CoverageState,
        *,
        owner_id: str = "",
        project_id: str = "",
    ) -> KnowledgeIndexManifest:
        service, _ = self._structured_services()
        return service.build_index(
            index_version,
            coverage_state,
            owner_id=owner_id,
            project_id=project_id,
        )

    def query_bundle(self, query: KnowledgeQuery) -> RetrievalBundle:
        _, retriever = self._structured_services()
        return retriever.retrieve(query)

    def current_knowledge_index_manifest(self) -> KnowledgeIndexManifest:
        service, _ = self._structured_services()
        return service.open_current().manifest

    @staticmethod
    def project_bundle_text(bundle: RetrievalBundle) -> list[str]:
        """Compatibility projection for legacy callers; new code should use the bundle."""
        allowed_fields = (
            "title",
            "purpose",
            "paper_id",
            "applicability",
            "required_inputs",
            "algorithm_strategy",
            "validation_protocol",
            "experiment_to_conclusion_links",
            "rhetorical_moves",
            "anti_patterns",
        )
        projected: list[str] = []
        for item in bundle.items:
            safe_content = {
                field: item.content[field]
                for field in allowed_fields
                if field in item.content
            }
            title = str(
                safe_content.get("title")
                or safe_content.get("purpose")
                or safe_content.get("paper_id")
                or item.item_id
            )
            details = json.dumps(safe_content, ensure_ascii=False, sort_keys=True)
            projected.append(f"[{item.item_id}] {title}\n{details}")
        return projected

    def _structured_services(
        self,
    ) -> tuple[KnowledgeIndexService, CompetitionKnowledgeRetriever]:
        if self._knowledge_index_service is None or self._knowledge_retriever is None:
            raise RuntimeError(
                "structured knowledge is not configured; provide knowledge_root to RagService"
            )
        return self._knowledge_index_service, self._knowledge_retriever
