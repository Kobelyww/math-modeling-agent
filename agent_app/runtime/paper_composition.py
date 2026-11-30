from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion, NewRunEvent, RunEvent
from agent_app.runtime.event_ledger import EventLedger, IdempotencyConflict
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphStore
from agent_app.runtime.paper_contracts import (
    GENERATION_DEPENDENCIES,
    PaperAssembly,
    SectionArtifact,
    SectionAssignment,
    SectionKind,
    SectionState,
    SectionSubmission,
    SymbolEntry,
)
from agent_app.runtime.paper_quality import validate_paper_sections
from agent_app.services.staged_paper import (
    _escape_latex,
    _markdown_body_to_latex,
    _markdown_heading,
)


class PaperCompositionError(RuntimeError):
    pass


_EARLY_SECTION_KINDS = (
    SectionKind.TITLE,
    SectionKind.BACKGROUND,
    SectionKind.PROBLEM_RESTATEMENT,
    SectionKind.GLOBAL_ANALYSIS,
    SectionKind.ASSUMPTIONS,
)


def _paper_section_locator_specs(markdown: str) -> list[dict[str, Any]]:
    lines = markdown.splitlines()
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            continue
        heading = stripped.lstrip("#").strip()
        if not heading:
            continue
        body = "\n".join(lines[index + 1 :]).strip()
        if body:
            return [
                {
                    "locator_kind": "markdown_block",
                    "selector": {"heading": heading, "paragraph_index": 0},
                    "unit": "",
                    "display_precision": None,
                    "evidence_role": "paper_exposition",
                }
            ]
    return []

_SECTION_LAYOUT: dict[SectionKind, tuple[str, str]] = {
    SectionKind.TITLE: ("section_title", "00_title.md"),
    SectionKind.ABSTRACT: ("section_abstract", "01_abstract.md"),
    SectionKind.BACKGROUND: ("section_background", "10_background.md"),
    SectionKind.PROBLEM_RESTATEMENT: (
        "section_problem_restatement",
        "20_problem_restatement.md",
    ),
    SectionKind.GLOBAL_ANALYSIS: (
        "section_global_analysis",
        "30_global_analysis.md",
    ),
    SectionKind.ASSUMPTIONS: ("section_assumptions", "40_assumptions.md"),
    SectionKind.SYMBOLS: ("section_symbols", "50_symbols.md"),
    SectionKind.CONCLUSION: ("section_conclusion", "90_conclusion.md"),
}

_DISPLAY_RANK = {
    kind: rank
    for rank, kind in enumerate(
        (
            SectionKind.TITLE,
            SectionKind.ABSTRACT,
            SectionKind.BACKGROUND,
            SectionKind.PROBLEM_RESTATEMENT,
            SectionKind.GLOBAL_ANALYSIS,
            SectionKind.ASSUMPTIONS,
            SectionKind.SYMBOLS,
            SectionKind.SUBPROBLEM,
            SectionKind.CROSS_PROBLEM_RESULTS,
            SectionKind.ROBUSTNESS,
            SectionKind.MODEL_EVALUATION,
            SectionKind.LIMITATIONS,
            SectionKind.REFERENCES,
            SectionKind.CONCLUSION,
        )
    )
}

_UNIT_EQUIVALENCE = {
    "unit": "resource unit",
    "units": "resource unit",
    "resource unit": "resource unit",
    "resource units": "resource unit",
}


class PaperCompositionService:
    def __init__(
        self,
        *,
        artifact_graph: ArtifactGraph,
        goal_graph_store: GoalGraphStore,
        event_ledger: EventLedger,
    ) -> None:
        database_path = artifact_graph.database.path
        if goal_graph_store.database.path != database_path:
            raise ValueError("paper composition services must share a database")
        if event_ledger.database.path != database_path:
            raise ValueError("paper composition services must share a database")
        self.artifact_graph = artifact_graph
        self.goal_graph_store = goal_graph_store
        self.event_ledger = event_ledger

    def prepare_early_assignments(
        self,
        run_id: str,
    ) -> Sequence[SectionAssignment]:
        graph = self._require_goal_graph(run_id)
        source = self._require_current_artifact(
            run_id,
            graph.source_artifact_id,
            expected_digest=graph.source_digest,
        )
        return tuple(
            self._assignment(
                run_id=run_id,
                kind=kind,
                source_ids=[source.artifact_id],
                source_versions={source.artifact_id: source.version},
                required_inputs=["problem_contract"],
            )
            for kind in _EARLY_SECTION_KINDS
        )

    def prepare_subproblem_assignment(
        self,
        run_id: str,
        goal_id: str,
    ) -> SectionAssignment:
        graph = self._require_goal_graph(run_id)
        self._require_goal(graph, goal_id)
        goal_artifacts = self._goal_artifacts(run_id, goal_id)
        models = [
            artifact
            for artifact in goal_artifacts
            if artifact.kind in {"model", "model_contract"}
        ]
        results = [
            artifact for artifact in goal_artifacts if artifact.kind == "frozen_result"
        ]
        if not models or not results:
            raise PaperCompositionError(
                f"subproblem {goal_id} requires a current model and frozen result"
            )
        if len(models) > 1:
            raise PaperCompositionError(
                f"subproblem {goal_id} has more than one current model contract"
            )
        claims = [artifact for artifact in goal_artifacts if artifact.kind == "claim"]
        symbols = [
            artifact for artifact in goal_artifacts if artifact.kind == "symbol_delta"
        ]
        bundles = [
            artifact for artifact in goal_artifacts if artifact.kind == "solution_bundle"
        ]
        if len(symbols) > 1:
            raise PaperCompositionError(
                f"subproblem {goal_id} has multiple current symbol deltas"
            )
        if len(bundles) > 1:
            raise PaperCompositionError(
                f"subproblem {goal_id} has multiple current solution bundles"
            )
        sources = [models[0], *results, *claims, *symbols, *bundles]
        return self._assignment(
            run_id=run_id,
            kind=SectionKind.SUBPROBLEM,
            subproblem_id=goal_id,
            source_ids=[artifact.artifact_id for artifact in sources],
            source_versions={
                artifact.artifact_id: artifact.version for artifact in sources
            },
            required_inputs=list(GENERATION_DEPENDENCIES[SectionKind.SUBPROBLEM]),
        )

    def submit_section(self, submission: SectionSubmission) -> SectionArtifact:
        assignment = self._assignment_by_id(submission.assignment_id)
        if assignment is None:
            raise PaperCompositionError("section assignment does not exist")
        if submission.section_id != assignment.section_id:
            raise PaperCompositionError("submission does not match the assigned section")
        if submission.writer_role != assignment.writer_role:
            raise PaperCompositionError("submission writer role does not match assignment")
        if submission.source_versions != assignment.source_versions:
            raise PaperCompositionError("submission source versions do not match assignment")
        self._validate_source_versions(
            assignment.run_id,
            assignment.source_artifact_ids,
            assignment.source_versions,
        )
        if assignment.kind in _EARLY_SECTION_KINDS and submission.claim_ids:
            raise PaperCompositionError("early sections cannot contain result claims")
        if assignment.kind is SectionKind.ABSTRACT:
            self._require_accepted_conclusion_source(
                assignment.run_id,
                assignment.source_artifact_ids,
            )

        verified_claim_ids = self._verified_claim_ids(assignment.run_id)
        unsupported_claim_ids = sorted(set(submission.claim_ids) - verified_claim_ids)
        if unsupported_claim_ids:
            raise PaperCompositionError(
                "unsupported claim IDs: " + ", ".join(unsupported_claim_ids)
            )
        locked_ids = {
            *submission.formula_ids,
            *submission.table_ids,
            *submission.figure_ids,
        }
        missing_locked_ids = sorted(locked_ids - set(submission.locked_tokens))
        if missing_locked_ids:
            raise PaperCompositionError(
                "locked IDs are missing from locked_tokens: "
                + ", ".join(missing_locked_ids)
            )

        target = self.artifact_graph.run_dir / assignment.logical_path
        target.parent.mkdir(parents=True, exist_ok=True)
        current = self.artifact_graph.current(assignment.run_id, assignment.logical_path)
        existing_record = self._section_record(assignment.section_id)
        submission_digest = hashlib.sha256(
            submission.markdown.encode("utf-8")
        ).hexdigest()
        if existing_record is not None:
            existing_run_id, existing = existing_record
            if (
                existing_run_id == assignment.run_id
                and existing.state is SectionState.ACCEPTED
                and existing.logical_path == assignment.logical_path
                and existing.digest == submission_digest
                and existing.source_versions == assignment.source_versions
                and current is not None
                and current.state is ArtifactState.VALID
                and current.version == existing.version
                and current.digest == existing.digest
            ):
                return existing
        self._atomic_write(target, submission.markdown)
        event_id_seed = self._digest(
            {
                "assignment_id": assignment.assignment_id,
                "submission": submission.to_json_dict(),
            }
        )
        produced_by_event_id = f"event_paper_section_draft_{event_id_seed[:24]}"
        metadata = {
            "assignment_id": assignment.assignment_id,
            "section_id": assignment.section_id,
            "kind": assignment.kind.value,
            "subproblem_id": assignment.subproblem_id,
            "claim_ids": list(submission.claim_ids),
            "symbol_ids": list(submission.symbol_ids),
            "formula_ids": list(submission.formula_ids),
            "table_ids": list(submission.table_ids),
            "figure_ids": list(submission.figure_ids),
            "locked_tokens": list(submission.locked_tokens),
            "locator_specs": _paper_section_locator_specs(submission.markdown),
        }
        if current is None:
            artifact = self.artifact_graph.register_file(
                assignment.run_id,
                assignment.logical_path,
                "paper_section",
                produced_by_event_id,
                metadata,
            )
        else:
            artifact, _ = self.artifact_graph.register_replacement(
                assignment.run_id,
                assignment.logical_path,
                current.kind,
                produced_by_event_id,
                "paper section was redrafted from current evidence",
                metadata,
                expected_artifact_id=current.artifact_id,
                expected_version=current.version,
                expected_digest=current.digest,
            )

        for parent_id in self._dependency_artifact_ids(
            assignment.run_id,
            assignment.source_artifact_ids,
        ):
            self.artifact_graph.add_dependency(parent_id, artifact.artifact_id)

        section = SectionArtifact(
            section_id=assignment.section_id,
            kind=assignment.kind,
            subproblem_id=assignment.subproblem_id,
            logical_path=assignment.logical_path,
            version=artifact.version,
            digest=artifact.digest,
            source_artifact_ids=list(assignment.source_artifact_ids),
            source_versions=dict(assignment.source_versions),
            claim_ids=list(submission.claim_ids),
            symbol_ids=list(submission.symbol_ids),
            citation_ids=list(submission.citation_ids),
            formula_ids=list(submission.formula_ids),
            table_ids=list(submission.table_ids),
            figure_ids=list(submission.figure_ids),
            locked_tokens=list(submission.locked_tokens),
            writer_role=submission.writer_role,
            created_by_event_id=produced_by_event_id,
            state=SectionState.DRAFT,
            model_route="section_writer:evidence_first",
            review_finding_ids=[],
        )
        self.event_ledger.append(
            NewRunEvent(
                event_id=produced_by_event_id,
                run_id=assignment.run_id,
                event_type="paper.section_drafted",
                actor_id="paper_composition",
                payload={"section": self._section_event_payload(section)},
                causation_id=assignment.created_by_event_id,
                idempotency_key=f"paper-section-draft:{event_id_seed}",
            )
        )
        return section

    def accept_section(
        self,
        section_id: str,
        review_finding_ids: Sequence[str] = (),
    ) -> SectionArtifact:
        record = self._section_record(section_id)
        if record is None:
            raise PaperCompositionError("section does not exist")
        run_id, section = record
        findings = list(review_finding_ids)
        if section.state is SectionState.ACCEPTED:
            if section.review_finding_ids != findings:
                raise PaperCompositionError(
                    "accepted section review findings cannot be changed"
                )
            return section
        if section.state not in {SectionState.DRAFT, SectionState.REVIEWED}:
            raise PaperCompositionError("only a current draft or reviewed section can be accepted")
        self._validate_source_versions(
            run_id,
            section.source_artifact_ids,
            section.source_versions,
        )
        current = self.artifact_graph.current(run_id, section.logical_path)
        if (
            current is None
            or current.state is not ArtifactState.VALID
            or current.version != section.version
            or current.digest != section.digest
        ):
            raise PaperCompositionError("section artifact is no longer current")

        fingerprint = self._digest(
            {
                "section_id": section.section_id,
                "version": section.version,
                "digest": section.digest,
                "review_finding_ids": findings,
            }
        )
        event_id = f"event_paper_section_accept_{fingerprint[:24]}"
        accepted = replace(
            section,
            created_by_event_id=event_id,
            state=SectionState.ACCEPTED,
            review_finding_ids=findings,
        )
        try:
            self.event_ledger.append(
                NewRunEvent(
                    event_id=event_id,
                    run_id=run_id,
                    event_type="paper.section_accepted",
                    actor_id="paper_composition",
                    payload={"section": self._section_event_payload(accepted)},
                    causation_id=section.created_by_event_id,
                    idempotency_key=f"paper-section-accept:{fingerprint}",
                )
            )
        except IdempotencyConflict:
            winner_record = self._section_record(section_id)
            if winner_record is None:
                raise
            winner_run_id, winner = winner_record
            if (
                winner_run_id != run_id
                or winner.state is not SectionState.ACCEPTED
                or winner.version != section.version
                or winner.digest != section.digest
                or winner.review_finding_ids != findings
            ):
                raise
            return winner
        return accepted

    def merge_symbols(self, run_id: str) -> Sequence[SymbolEntry]:
        graph = self._require_goal_graph(run_id)
        deltas = self._symbol_deltas(run_id, graph)
        accepted_sections = [
            section
            for section in self._current_sections(run_id).values()
            if section.kind is SectionKind.SUBPROBLEM
            and section.state is SectionState.ACCEPTED
        ]
        used_by_symbol: dict[str, list[str]] = {}
        markdown_by_section: dict[str, str] = {}
        for section in accepted_sections:
            for symbol_id in section.symbol_ids:
                used_by_symbol.setdefault(symbol_id, []).append(section.section_id)
            try:
                markdown_by_section[section.section_id] = (
                    self.artifact_graph.run_dir / section.logical_path
                ).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise PaperCompositionError(
                    f"accepted section Markdown is unreadable: {section.section_id}"
                ) from exc

        entries: list[tuple[SymbolEntry, int | None, int | None]] = []
        for goal_id in graph.topological_order():
            artifact = deltas[goal_id]
            for raw_symbol in self._symbol_payload(artifact):
                if not isinstance(raw_symbol, dict):
                    raise PaperCompositionError("symbol delta entries must be objects")
                payload = {
                    key: raw_symbol.get(key)
                    for key in (
                        "symbol_id",
                        "symbol",
                        "meaning",
                        "unit",
                        "source_subproblem_id",
                        "definition_locator_id",
                        "first_use_locator_id",
                    )
                }
                if payload["source_subproblem_id"] != goal_id:
                    raise PaperCompositionError(
                        "symbol delta source_subproblem_id does not match its goal"
                    )
                symbol_id = payload["symbol_id"]
                used_in = used_by_symbol.get(symbol_id, [])
                try:
                    entry = SymbolEntry(
                        **payload,
                        used_in_section_ids=list(dict.fromkeys(used_in)),
                    )
                except (TypeError, ValueError) as exc:
                    raise PaperCompositionError(f"invalid symbol delta: {exc}") from exc
                for section_id, markdown in markdown_by_section.items():
                    if self._symbol_literal_present(markdown, entry.symbol):
                        used_by_symbol.setdefault(entry.symbol, []).append(section_id)
                entries.append(
                    (
                        entry,
                        self._optional_order(raw_symbol.get("definition_order")),
                        self._optional_order(raw_symbol.get("first_use_order")),
                    )
                )

        entries, canonical_usage = self._reconcile_symbol_registry(
            entries,
            used_by_symbol,
        )
        self._validate_symbol_registry(entries, canonical_usage)
        symbols = tuple(entry for entry, _, _ in entries)
        fingerprint = self._digest(
            {
                "symbols": [entry.to_json_dict() for entry in symbols],
                "source_versions": {
                    artifact.artifact_id: artifact.version
                    for artifact in deltas.values()
                },
            }
        )
        self.event_ledger.append(
            NewRunEvent(
                event_id=f"event_paper_symbols_{fingerprint[:24]}",
                run_id=run_id,
                event_type="paper.symbols_merged",
                actor_id="paper_composition",
                payload={
                    "symbols": [entry.to_json_dict() for entry in symbols],
                    "source_versions": {
                        artifact.artifact_id: artifact.version
                        for artifact in deltas.values()
                    },
                },
                idempotency_key=f"paper-symbols:{fingerprint}",
            )
        )
        return symbols

    def prepare_final_assignments(
        self,
        run_id: str,
    ) -> Sequence[SectionAssignment]:
        graph = self._require_goal_graph(run_id)
        current_sections = self._current_sections(run_id)
        assignments: list[SectionAssignment] = []

        try:
            deltas = self._symbol_deltas(run_id, graph)
        except PaperCompositionError:
            deltas = {}
        if len(deltas) == len(graph.nodes):
            symbols = current_sections.get("section_symbols")
            if symbols is None or symbols.state is not SectionState.ACCEPTED:
                sources = [deltas[goal_id] for goal_id in graph.topological_order()]
                assignments.append(
                    self._assignment(
                        run_id=run_id,
                        kind=SectionKind.SYMBOLS,
                        source_ids=[artifact.artifact_id for artifact in sources],
                        source_versions={
                            artifact.artifact_id: artifact.version
                            for artifact in sources
                        },
                        required_inputs=list(
                            GENERATION_DEPENDENCIES[SectionKind.SYMBOLS]
                        ),
                    )
                )

        accepted_subproblems = {
            section.subproblem_id: section
            for section in current_sections.values()
            if section.kind is SectionKind.SUBPROBLEM
            and section.state is SectionState.ACCEPTED
        }
        claim_sources, verified_claim_ids = self._verified_claim_sources(run_id)
        conclusion = current_sections.get("section_conclusion")
        all_subproblems_accepted = set(accepted_subproblems) == {
            node.goal_id for node in graph.nodes
        }
        if (
            all_subproblems_accepted
            and verified_claim_ids
            and (conclusion is None or conclusion.state is not SectionState.ACCEPTED)
        ):
            section_sources = [
                accepted_subproblems[goal_id]
                for goal_id in graph.topological_order()
            ]
            section_artifacts = [
                self._section_artifact(run_id, section)
                for section in section_sources
            ]
            assignments.append(
                self._assignment(
                    run_id=run_id,
                    kind=SectionKind.CONCLUSION,
                    source_ids=[
                        *(artifact.artifact_id for artifact in claim_sources),
                        *(artifact.artifact_id for artifact in section_artifacts),
                    ],
                    source_versions={
                        **{
                            artifact.artifact_id: artifact.version
                            for artifact in claim_sources
                        },
                        **{
                            artifact.artifact_id: artifact.version
                            for artifact in section_artifacts
                        },
                    },
                    required_inputs=list(
                        GENERATION_DEPENDENCIES[SectionKind.CONCLUSION]
                    ),
                )
            )

        if conclusion is not None and conclusion.state is SectionState.ACCEPTED:
            abstract = current_sections.get("section_abstract")
            if abstract is None or abstract.state is not SectionState.ACCEPTED:
                conclusion_artifact = self._section_artifact(run_id, conclusion)
                assignments.append(
                    self._assignment(
                        run_id=run_id,
                        kind=SectionKind.ABSTRACT,
                        source_ids=[conclusion_artifact.artifact_id],
                        source_versions={
                            conclusion_artifact.artifact_id: conclusion_artifact.version
                        },
                        required_inputs=list(
                            GENERATION_DEPENDENCIES[SectionKind.ABSTRACT]
                        ),
                    )
                )
        return tuple(assignments)

    def assemble(self, run_id: str) -> PaperAssembly:
        graph = self._require_goal_graph(run_id)
        section_events = self._section_events(run_id)
        current_sections = self._current_sections(run_id)
        accepted_goal_ids = {
            section.subproblem_id
            for section in current_sections.values()
            if section.kind is SectionKind.SUBPROBLEM
            and section.state is SectionState.ACCEPTED
        }
        missing_goal_ids = [
            goal_id
            for goal_id in graph.topological_order()
            if goal_id not in accepted_goal_ids
        ]
        if missing_goal_ids:
            raise PaperCompositionError(
                "paper assembly requires accepted subproblem sections for: "
                + ", ".join(missing_goal_ids)
            )
        conclusion = current_sections.get("section_conclusion")
        if conclusion is None or conclusion.state is not SectionState.ACCEPTED:
            raise PaperCompositionError(
                "paper assembly requires a current accepted conclusion"
            )
        abstract = current_sections.get("section_abstract")
        if abstract is None or abstract.state is not SectionState.ACCEPTED:
            raise PaperCompositionError(
                "paper assembly requires a current accepted abstract"
            )
        symbols = list(self.merge_symbols(run_id))
        accepted = [
            section
            for section in current_sections.values()
            if section.state is SectionState.ACCEPTED
        ]
        if not accepted:
            raise PaperCompositionError("paper has no accepted sections")
        for section in accepted:
            if section.kind is SectionKind.ABSTRACT:
                self._require_accepted_conclusion_source(
                    run_id,
                    section.source_artifact_ids,
                )

        goal_positions = {
            goal_id: index for index, goal_id in enumerate(graph.topological_order())
        }
        accepted.sort(
            key=lambda section: (
                _DISPLAY_RANK[section.kind],
                goal_positions.get(section.subproblem_id, -1),
                section.section_id,
            )
        )
        source_artifact = self._require_current_artifact(
            run_id,
            graph.source_artifact_id,
            expected_digest=graph.source_digest,
        )
        source_text = (self.artifact_graph.run_dir / source_artifact.logical_path).read_text(
            encoding="utf-8"
        )
        quality_issues = validate_paper_sections(
            run_dir=self.artifact_graph.run_dir,
            sections=accepted,
            current_artifacts=self.artifact_graph.list_current(run_id),
            source_text=source_text,
        )
        if quality_issues:
            raise PaperCompositionError(
                "paper quality validation failed:\n- "
                + "\n- ".join(issue.render() for issue in quality_issues)
            )
        display_order = [section.section_id for section in accepted]
        accepted_sequence = {
            section.section_id: sequence
            for sequence, _, section in section_events
            if section.state is SectionState.ACCEPTED
            and current_sections.get(section.section_id) == section
        }
        generation_order = [
            section.section_id
            for section in sorted(
                accepted,
                key=lambda item: (
                    accepted_sequence.get(item.section_id, 2**63 - 1),
                    item.section_id,
                ),
            )
        ]
        fingerprint = self._digest(
            {
                "section_digests": {
                    section.section_id: section.digest for section in accepted
                },
                "symbols": [symbol.to_json_dict() for symbol in symbols],
                "display_order": display_order,
                "generation_order": generation_order,
            }
        )
        event_id = f"event_paper_assembled_{fingerprint[:24]}"
        created_at = self._assembly_timestamp(section_events, accepted)
        assembly = PaperAssembly(
            assembly_id=f"assembly_{fingerprint[:24]}",
            run_id=run_id,
            sections=accepted,
            symbols=symbols,
            display_order=display_order,
            generation_order=generation_order,
            markdown_path=Path("paper/paper.md"),
            latex_path=Path("paper/paper.tex"),
            created_by_event_id=event_id,
            created_at=created_at,
        )

        markdown = self._render_markdown(assembly)
        latex = self._render_latex(assembly)
        manifest = assembly.to_json_dict()
        manifest["section_digests"] = assembly.section_digests
        output_specs = (
            (assembly.markdown_path, "paper_markdown", markdown),
            (assembly.latex_path, "paper_latex", latex),
            (
                Path("paper/paper_assembly.json"),
                "paper_assembly",
                json.dumps(
                    manifest,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            ),
        )
        section_artifact_ids = [
            self._section_artifact_id(run_id, section) for section in accepted
        ]
        output_artifacts: list[ArtifactVersion] = []
        for path, kind, content in output_specs:
            metadata = {"assembly_id": assembly.assembly_id, "digest": assembly.digest}
            if kind == "paper_markdown":
                metadata["locator_specs"] = _paper_section_locator_specs(content)
            output_artifact = self._write_output_artifact(
                run_id,
                path,
                kind,
                content,
                event_id,
                metadata,
            )
            output_artifacts.append(output_artifact)
            for parent_id in section_artifact_ids:
                self.artifact_graph.add_dependency(parent_id, output_artifact.artifact_id)

        self.event_ledger.append(
            NewRunEvent(
                event_id=event_id,
                run_id=run_id,
                event_type="paper.assembled",
                actor_id="paper_composition",
                payload={
                    "assembly_id": assembly.assembly_id,
                    "assembly_digest": assembly.digest,
                    "section_digests": assembly.section_digests,
                    "artifact_ids": [
                        artifact.artifact_id for artifact in output_artifacts
                    ],
                },
                idempotency_key=f"paper-assembly:{fingerprint}",
            )
        )
        return assembly

    def _assignment(
        self,
        *,
        run_id: str,
        kind: SectionKind,
        source_ids: list[str],
        source_versions: dict[str, int],
        required_inputs: list[str],
        subproblem_id: str = "",
    ) -> SectionAssignment:
        if kind is SectionKind.SUBPROBLEM:
            section_id = f"section_{subproblem_id}"
            filename = f"60_{subproblem_id}.md"
        else:
            section_id, filename = _SECTION_LAYOUT[kind]
        logical_path = Path("paper/sections") / filename
        fingerprint = self._digest(
            {
                "run_id": run_id,
                "section_id": section_id,
                "source_versions": source_versions,
            }
        )
        assignment_id = f"assignment_{section_id}_{fingerprint[:16]}"
        event_id = f"event_paper_assignment_{fingerprint[:24]}"
        assignment = SectionAssignment(
            assignment_id=assignment_id,
            run_id=run_id,
            section_id=section_id,
            kind=kind,
            subproblem_id=subproblem_id,
            logical_path=logical_path,
            source_artifact_ids=list(source_ids),
            source_versions=dict(source_versions),
            required_inputs=list(required_inputs),
            writer_role="section_writer",
            created_by_event_id=event_id,
        )
        self.event_ledger.append(
            NewRunEvent(
                event_id=event_id,
                run_id=run_id,
                event_type="paper.section_assigned",
                actor_id="paper_composition",
                payload={"assignment": assignment.to_json_dict()},
                idempotency_key=f"paper-assignment:{fingerprint}",
            )
        )
        return assignment

    def _require_goal_graph(self, run_id: str) -> GoalGraph:
        graph = self.goal_graph_store.current(run_id)
        if graph is None:
            raise PaperCompositionError("run does not have a current goal graph")
        return graph

    @staticmethod
    def _require_goal(graph: GoalGraph, goal_id: str) -> None:
        if goal_id not in {node.goal_id for node in graph.nodes}:
            raise PaperCompositionError(f"unknown goal_id: {goal_id}")

    def _goal_artifacts(self, run_id: str, goal_id: str) -> list[ArtifactVersion]:
        return [
            artifact
            for artifact in self._valid_current_artifacts(run_id)
            if self._artifact_goal_id(artifact) == goal_id
        ]

    @staticmethod
    def _artifact_goal_id(artifact: ArtifactVersion) -> str:
        value = artifact.metadata.get("goal_id")
        if not isinstance(value, str) or not value:
            value = artifact.metadata.get("subproblem_id")
        return value if isinstance(value, str) else ""

    def _valid_current_artifacts(self, run_id: str) -> list[ArtifactVersion]:
        return [
            artifact
            for artifact in self.artifact_graph.list_current(run_id)
            if artifact.state is ArtifactState.VALID
        ]

    def _require_current_artifact(
        self,
        run_id: str,
        artifact_id: str,
        *,
        expected_digest: str | None = None,
    ) -> ArtifactVersion:
        current = {
            artifact.artifact_id: artifact
            for artifact in self._valid_current_artifacts(run_id)
        }.get(artifact_id)
        if current is None:
            raise PaperCompositionError(
                f"source artifact {artifact_id} is not current and valid"
            )
        if expected_digest is not None and current.digest != expected_digest:
            raise PaperCompositionError("goal graph source digest is no longer current")
        return current

    def _assignment_by_id(self, assignment_id: str) -> SectionAssignment | None:
        for event in self._all_events():
            if event.event_type != "paper.section_assigned":
                continue
            payload = event.payload.get("assignment")
            if not isinstance(payload, dict):
                continue
            assignment = SectionAssignment.from_json_dict(payload)
            if assignment.assignment_id == assignment_id:
                return assignment
        return None

    def _section_record(self, section_id: str) -> tuple[str, SectionArtifact] | None:
        found: tuple[str, SectionArtifact] | None = None
        for event in self._all_events():
            if event.event_type not in {
                "paper.section_drafted",
                "paper.section_accepted",
            }:
                continue
            payload = event.payload.get("section")
            if not isinstance(payload, dict):
                continue
            section = self._section_from_event_payload(payload)
            if section.section_id == section_id:
                if found is not None and self._keeps_accepted_terminal(
                    found[0], found[1], event.run_id, section
                ):
                    continue
                found = (event.run_id, section)
        if found is None:
            return None
        run_id, section = found
        return run_id, self._with_runtime_state(run_id, section)

    def _current_sections(self, run_id: str) -> dict[str, SectionArtifact]:
        sections: dict[str, SectionArtifact] = {}
        for _, _, section in self._section_events(run_id):
            current = sections.get(section.section_id)
            if current is not None and self._keeps_accepted_terminal(
                run_id, current, run_id, section
            ):
                continue
            sections[section.section_id] = section
        return {
            section_id: self._with_runtime_state(run_id, section)
            for section_id, section in sections.items()
        }

    @staticmethod
    def _keeps_accepted_terminal(
        current_run_id: str,
        current: SectionArtifact,
        candidate_run_id: str,
        candidate: SectionArtifact,
    ) -> bool:
        return (
            current_run_id == candidate_run_id
            and current.state is SectionState.ACCEPTED
            and candidate.state is not SectionState.ACCEPTED
            and current.version == candidate.version
            and current.digest == candidate.digest
        )

    def _section_events(
        self,
        run_id: str,
    ) -> list[tuple[int, str, SectionArtifact]]:
        records: list[tuple[int, str, SectionArtifact]] = []
        for event in self._events(run_id):
            if event.event_type not in {
                "paper.section_drafted",
                "paper.section_accepted",
            }:
                continue
            payload = event.payload.get("section")
            if not isinstance(payload, dict):
                continue
            records.append(
                (
                    event.sequence_id,
                    event.created_at,
                    self._section_from_event_payload(payload),
                )
            )
        return records

    @staticmethod
    def _section_event_payload(section: SectionArtifact) -> dict[str, Any]:
        payload = section.to_json_dict()
        payload["locked_values"] = payload.pop("locked_tokens")
        return payload

    @staticmethod
    def _section_from_event_payload(payload: dict[str, Any]) -> SectionArtifact:
        restored = dict(payload)
        if "locked_values" in restored:
            restored["locked_tokens"] = restored.pop("locked_values")
        return SectionArtifact.from_json_dict(restored)

    def _with_runtime_state(
        self,
        run_id: str,
        section: SectionArtifact,
    ) -> SectionArtifact:
        artifact = self.artifact_graph.current(run_id, section.logical_path)
        if (
            artifact is None
            or artifact.state is ArtifactState.STALE
            or artifact.version != section.version
            or artifact.digest != section.digest
        ):
            return replace(section, state=SectionState.STALE)
        return section

    def _validate_source_versions(
        self,
        run_id: str,
        source_ids: Iterable[str],
        source_versions: dict[str, int],
    ) -> None:
        artifacts = {
            artifact.artifact_id: artifact
            for artifact in self._valid_current_artifacts(run_id)
        }
        sections = self._current_sections(run_id)
        for source_id in source_ids:
            artifact = artifacts.get(source_id)
            if artifact is not None:
                if artifact.version != source_versions.get(source_id):
                    raise PaperCompositionError("source versions are no longer current")
                continue
            section = sections.get(source_id)
            if (
                section is None
                or section.state is not SectionState.ACCEPTED
                or section.version != source_versions.get(source_id)
            ):
                raise PaperCompositionError("source versions are no longer current")

    def _dependency_artifact_ids(
        self,
        run_id: str,
        source_ids: Iterable[str],
    ) -> list[str]:
        artifacts = {
            artifact.artifact_id: artifact
            for artifact in self._valid_current_artifacts(run_id)
        }
        sections = self._current_sections(run_id)
        dependency_ids: list[str] = []
        for source_id in source_ids:
            if source_id in artifacts:
                dependency_ids.append(source_id)
                continue
            section = sections.get(source_id)
            if section is None or section.state is not SectionState.ACCEPTED:
                raise PaperCompositionError("section dependency is not accepted")
            dependency_ids.append(self._section_artifact_id(run_id, section))
        return list(dict.fromkeys(dependency_ids))

    def _section_artifact_id(
        self,
        run_id: str,
        section: SectionArtifact,
    ) -> str:
        return self._section_artifact(run_id, section).artifact_id

    def _require_accepted_conclusion_source(
        self,
        run_id: str,
        source_artifact_ids: Sequence[str],
    ) -> None:
        conclusion = self._current_sections(run_id).get("section_conclusion")
        if conclusion is None or conclusion.state is not SectionState.ACCEPTED:
            raise PaperCompositionError("abstract requires an accepted conclusion")
        conclusion_artifact_id = self._section_artifact_id(run_id, conclusion)
        if conclusion_artifact_id not in source_artifact_ids:
            raise PaperCompositionError(
                "abstract source artifacts must include the accepted conclusion"
            )

    def _section_artifact(
        self,
        run_id: str,
        section: SectionArtifact,
    ) -> ArtifactVersion:
        artifact = self.artifact_graph.current(run_id, section.logical_path)
        if (
            artifact is None
            or artifact.state is not ArtifactState.VALID
            or artifact.version != section.version
            or artifact.digest != section.digest
        ):
            raise PaperCompositionError("accepted section artifact is not current")
        return artifact

    def _verified_claim_ids(self, run_id: str) -> set[str]:
        return self._verified_claim_sources(run_id)[1]

    def _verified_claim_sources(
        self,
        run_id: str,
    ) -> tuple[list[ArtifactVersion], set[str]]:
        sources: list[ArtifactVersion] = []
        claim_ids: set[str] = set()
        for artifact in self._valid_current_artifacts(run_id):
            if artifact.kind not in {"claim", "verified_claim_map"}:
                continue
            verified = artifact.kind == "verified_claim_map" or (
                artifact.metadata.get("verified") is True
                or artifact.metadata.get("status") == "verified"
                or artifact.metadata.get("verification_state") == "verified"
            )
            if not verified:
                continue
            ids = self._artifact_claim_ids(artifact)
            if ids:
                sources.append(artifact)
                claim_ids.update(ids)
        return sources, claim_ids

    def _artifact_claim_ids(self, artifact: ArtifactVersion) -> set[str]:
        raw_ids = artifact.metadata.get("claim_ids")
        ids = {
            item for item in raw_ids if isinstance(item, str) and item
        } if isinstance(raw_ids, list) else set()
        if ids:
            return ids
        try:
            payload = json.loads(
                (self.artifact_graph.run_dir / artifact.logical_path).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, UnicodeError, json.JSONDecodeError):
            return set()
        return self._claim_ids_from_payload(payload)

    @classmethod
    def _claim_ids_from_payload(cls, payload: Any) -> set[str]:
        if isinstance(payload, list):
            result: set[str] = set()
            for item in payload:
                result.update(cls._claim_ids_from_payload(item))
            return result
        if not isinstance(payload, dict):
            return set()
        result = set()
        claim_id = payload.get("claim_id")
        if isinstance(claim_id, str) and claim_id:
            result.add(claim_id)
        claim_ids = payload.get("claim_ids")
        if isinstance(claim_ids, list):
            result.update(
                item for item in claim_ids if isinstance(item, str) and item
            )
        for value in payload.values():
            if isinstance(value, (dict, list)):
                result.update(cls._claim_ids_from_payload(value))
        return result

    def _symbol_deltas(
        self,
        run_id: str,
        graph: GoalGraph,
    ) -> dict[str, ArtifactVersion]:
        deltas: dict[str, ArtifactVersion] = {}
        for artifact in self._valid_current_artifacts(run_id):
            if artifact.kind != "symbol_delta":
                continue
            goal_id = self._artifact_goal_id(artifact)
            if goal_id not in {node.goal_id for node in graph.nodes}:
                continue
            if goal_id in deltas:
                raise PaperCompositionError(
                    f"goal {goal_id} has multiple current symbol deltas"
                )
            deltas[goal_id] = artifact
        missing = [goal_id for goal_id in graph.topological_order() if goal_id not in deltas]
        if missing:
            raise PaperCompositionError(
                "symbol deltas are missing for goals: " + ", ".join(missing)
            )
        return deltas

    def _symbol_payload(self, artifact: ArtifactVersion) -> list[Any]:
        symbols = artifact.metadata.get("symbols")
        if isinstance(symbols, list):
            return symbols
        try:
            payload = json.loads(
                (self.artifact_graph.run_dir / artifact.logical_path).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise PaperCompositionError("symbol delta is not valid JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("symbols"), list):
            raise PaperCompositionError("symbol delta must contain a symbols list")
        return payload["symbols"]

    @staticmethod
    def _optional_order(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise PaperCompositionError("symbol locator order must be nonnegative")
        return value

    @staticmethod
    def _normalized_symbol_text(value: str) -> str:
        return " ".join(value.casefold().split())

    @classmethod
    def _normalized_symbol_unit(cls, value: str) -> str:
        normalized = cls._normalized_symbol_text(value)
        return _UNIT_EQUIVALENCE.get(normalized, normalized)

    @staticmethod
    def _symbol_literal_present(markdown: str, symbol: str) -> bool:
        if symbol in markdown:
            return True

        def surface(value: str) -> str:
            return (
                value.replace("\\text{", "")
                .replace("{", "")
                .replace("}", "")
                .replace("$", "")
                .replace(" ", "")
            )

        return surface(symbol) in surface(markdown)

    @classmethod
    def _reconcile_symbol_registry(
        cls,
        entries: Sequence[tuple[SymbolEntry, int | None, int | None]],
        used_by_symbol: dict[str, list[str]],
    ) -> tuple[
        list[tuple[SymbolEntry, int | None, int | None]],
        dict[str, list[str]],
    ]:
        signatures_by_literal: dict[str, set[tuple[str, str]]] = {}
        for entry, _, _ in entries:
            signatures_by_literal.setdefault(entry.symbol, set()).add(
                (
                    cls._normalized_symbol_text(entry.meaning),
                    cls._normalized_symbol_unit(entry.unit),
                )
            )
        conflicted_literals = {
            symbol
            for symbol, signatures in signatures_by_literal.items()
            if len(signatures) > 1
        }
        used_by_symbol = {
            key: list(value)
            for key, value in used_by_symbol.items()
            if key not in conflicted_literals
        }
        entries = [
            (
                replace(
                    entry,
                    symbol=cls._paper_symbol_alias(
                        entry.symbol,
                        entry.source_subproblem_id,
                    ),
                )
                if entry.symbol in conflicted_literals
                else entry,
                definition_order,
                first_use_order,
            )
            for entry, definition_order, first_use_order in entries
        ]

        reconciled: list[tuple[SymbolEntry, int | None, int | None]] = []
        index_by_symbol: dict[str, int] = {}
        canonical_usage: dict[str, list[str]] = {}
        symbol_by_id: dict[str, SymbolEntry] = {}

        for entry, definition_order, first_use_order in entries:
            existing_id = symbol_by_id.get(entry.symbol_id)
            if existing_id is not None and existing_id.symbol != entry.symbol:
                raise PaperCompositionError(
                    f"symbol ID {entry.symbol_id!r} refers to both "
                    f"{existing_id.symbol!r} ({existing_id.source_subproblem_id}) and "
                    f"{entry.symbol!r} ({entry.source_subproblem_id})"
                )
            symbol_by_id[entry.symbol_id] = entry

            existing_index = index_by_symbol.get(entry.symbol)
            if existing_index is None:
                index_by_symbol[entry.symbol] = len(reconciled)
                reconciled.append((entry, definition_order, first_use_order))
                usage = list(dict.fromkeys(used_by_symbol.get(entry.symbol_id, [])))
                if usage:
                    canonical_usage[entry.symbol_id] = usage
                continue

            existing, _, _ = reconciled[existing_index]
            same_meaning = cls._normalized_symbol_text(
                existing.meaning
            ) == cls._normalized_symbol_text(entry.meaning)
            same_unit = cls._normalized_symbol_unit(
                existing.unit
            ) == cls._normalized_symbol_unit(entry.unit)
            if not same_meaning or not same_unit:
                raise PaperCompositionError(
                    "one symbol has conflicting meanings or units: "
                    f"symbol {entry.symbol!r} conflicts between "
                    f"{existing.source_subproblem_id} "
                    f"(meaning={existing.meaning!r}, unit={existing.unit!r}) and "
                    f"{entry.source_subproblem_id} "
                    f"(meaning={entry.meaning!r}, unit={entry.unit!r})"
                )

            merged_usage = list(
                dict.fromkeys(
                    [
                        *canonical_usage.get(existing.symbol_id, []),
                        *used_by_symbol.get(entry.symbol_id, []),
                    ]
                )
            )
            if merged_usage:
                canonical_usage[existing.symbol_id] = merged_usage
            reconciled[existing_index] = (
                replace(existing, used_in_section_ids=merged_usage),
                reconciled[existing_index][1],
                reconciled[existing_index][2],
            )

        for index, (entry, definition_order, first_use_order) in enumerate(reconciled):
            literal_usage = used_by_symbol.get(entry.symbol, [])
            if not literal_usage:
                continue
            merged_usage = list(
                dict.fromkeys(
                    [
                        *canonical_usage.get(entry.symbol_id, []),
                        *literal_usage,
                    ]
                )
            )
            canonical_usage[entry.symbol_id] = merged_usage
            reconciled[index] = (
                replace(entry, used_in_section_ids=merged_usage),
                definition_order,
                first_use_order,
            )

        defined_alias_ids = {
            value
            for entry, _, _ in entries
            for value in (entry.symbol_id, entry.symbol)
        }
        for symbol_id, section_ids in used_by_symbol.items():
            if symbol_id not in defined_alias_ids:
                canonical_usage[symbol_id] = section_ids
        reconciled = [
            item for item in reconciled if item[0].symbol_id in canonical_usage
        ]
        return reconciled, canonical_usage

    @staticmethod
    def _validate_symbol_registry(
        entries: Sequence[tuple[SymbolEntry, int | None, int | None]],
        used_by_symbol: dict[str, list[str]],
    ) -> None:
        by_id: dict[str, SymbolEntry] = {}
        by_symbol: dict[str, SymbolEntry] = {}
        by_meaning: dict[tuple[str, str], SymbolEntry] = {}
        for entry, definition_order, first_use_order in entries:
            if entry.symbol_id in by_id:
                raise PaperCompositionError("duplicate symbol ID")
            by_id[entry.symbol_id] = entry
            existing_symbol = by_symbol.get(entry.symbol)
            if existing_symbol is not None:
                if (
                    existing_symbol.meaning != entry.meaning
                    or existing_symbol.unit != entry.unit
                ):
                    raise PaperCompositionError(
                        "one symbol has conflicting meanings or units"
                    )
                raise PaperCompositionError("duplicate symbol")
            by_symbol[entry.symbol] = entry
            meaning_key = (
                entry.meaning.casefold(),
                PaperCompositionService._normalized_symbol_unit(entry.unit),
            )
            if meaning_key in by_meaning:
                raise PaperCompositionError("duplicate meaning")
            by_meaning[meaning_key] = entry
            if (
                entry.symbol_id in used_by_symbol
                and definition_order is not None
                and first_use_order is not None
                and first_use_order < definition_order
            ):
                raise PaperCompositionError(
                    f"use before definition for symbol {entry.symbol_id}"
                )

        undefined = sorted(set(used_by_symbol) - set(by_id))
        if undefined:
            raise PaperCompositionError("undefined symbol IDs: " + ", ".join(undefined))
        unused = sorted(set(by_id) - set(used_by_symbol))
        if unused:
            raise PaperCompositionError("unused symbol IDs: " + ", ".join(unused))

    @staticmethod
    def _paper_symbol_alias(symbol: str, source_subproblem_id: str) -> str:
        return f"{symbol}^{{({source_subproblem_id})}}"

    def _write_output_artifact(
        self,
        run_id: str,
        path: Path,
        kind: str,
        content: str,
        event_id: str,
        metadata: dict[str, Any],
    ) -> ArtifactVersion:
        target = self.artifact_graph.run_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        current = self.artifact_graph.current(run_id, path)
        self._atomic_write(target, content)
        if current is None:
            return self.artifact_graph.register_file(
                run_id,
                path,
                kind,
                event_id,
                metadata,
            )
        artifact, _ = self.artifact_graph.register_replacement(
            run_id,
            path,
            current.kind,
            event_id,
            "accepted paper sections changed",
            metadata,
            expected_artifact_id=current.artifact_id,
            expected_version=current.version,
            expected_digest=current.digest,
        )
        return artifact

    def _render_markdown(self, assembly: PaperAssembly) -> str:
        by_id = {section.section_id: section for section in assembly.sections}
        aliases = self._symbol_aliases_by_goal(assembly)
        parts = []
        for section_id in assembly.display_order:
            section = by_id[section_id]
            text = (self.artifact_graph.run_dir / section.logical_path).read_text(
                encoding="utf-8"
            )
            text = self._apply_symbol_aliases(
                text,
                aliases.get(section.subproblem_id, {}),
            )
            parts.append(
                f"<!-- section: {section.section_id} digest: {section.digest} -->\n"
                + text.strip()
            )
        return "\n\n".join(parts) + "\n"

    def _render_latex(self, assembly: PaperAssembly) -> str:
        by_id = {section.section_id: section for section in assembly.sections}
        aliases = self._symbol_aliases_by_goal(assembly)
        body: list[str] = []
        for section_id in assembly.display_order:
            section = by_id[section_id]
            text = (self.artifact_graph.run_dir / section.logical_path).read_text(
                encoding="utf-8"
            )
            text = self._apply_symbol_aliases(
                text,
                aliases.get(section.subproblem_id, {}),
            )
            heading = _markdown_heading(text, fallback=section.kind.value)
            locked_audit = "".join(
                f"% locked-token: {token}\n" for token in section.locked_tokens
            )
            body.append(
                f"% section: {section.section_id} digest: {section.digest}\n"
                + locked_audit
                + "\\section{"
                + _escape_latex(heading)
                + "}\n"
                + _markdown_body_to_latex(text)
            )
        return (
            "\\documentclass[UTF8]{ctexart}\n"
            "\\usepackage{booktabs}\n"
            "\\begin{document}\n"
            + "\n".join(body)
            + "\n\\end{document}\n"
        )

    def _symbol_aliases_by_goal(
        self,
        assembly: PaperAssembly,
    ) -> dict[str, dict[str, str]]:
        graph = self._require_goal_graph(assembly.run_id)
        originals: dict[str, str] = {}
        for artifact in self._symbol_deltas(assembly.run_id, graph).values():
            for raw_symbol in self._symbol_payload(artifact):
                if isinstance(raw_symbol, dict):
                    symbol_id = raw_symbol.get("symbol_id")
                    symbol = raw_symbol.get("symbol")
                    if isinstance(symbol_id, str) and isinstance(symbol, str):
                        originals[symbol_id] = symbol
        aliases: dict[str, dict[str, str]] = {}
        for entry in assembly.symbols:
            original = originals.get(entry.symbol_id)
            if original and original != entry.symbol:
                aliases.setdefault(entry.source_subproblem_id, {})[original] = entry.symbol
        return aliases

    @staticmethod
    def _apply_symbol_aliases(text: str, aliases: dict[str, str]) -> str:
        for original in sorted(aliases, key=len, reverse=True):
            text = text.replace(original, aliases[original])
        return text

    @staticmethod
    def _assembly_timestamp(
        section_events: Sequence[tuple[int, str, SectionArtifact]],
        accepted: Sequence[SectionArtifact],
    ) -> str:
        accepted_ids = {section.section_id for section in accepted}
        timestamps = [
            created_at
            for _, created_at, section in section_events
            if section.section_id in accepted_ids
            and section.state is SectionState.ACCEPTED
        ]
        if timestamps:
            return max(timestamps)
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    def _events(self, run_id: str) -> list[RunEvent]:
        events: list[RunEvent] = []
        sequence_id = 0
        while True:
            page = self.event_ledger.list_after(run_id, sequence_id, limit=1000)
            if not page:
                break
            events.extend(page)
            sequence_id = page[-1].sequence_id
            if len(page) < 1000:
                break
        return events

    def _all_events(self) -> list[RunEvent]:
        with self.event_ledger.database.connection() as connection:
            run_ids = [
                row["run_id"]
                for row in connection.execute(
                    "SELECT DISTINCT run_id FROM events ORDER BY run_id"
                ).fetchall()
            ]
        return [event for run_id in run_ids for event in self._events(run_id)]

    @staticmethod
    def _digest(payload: Any) -> str:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
