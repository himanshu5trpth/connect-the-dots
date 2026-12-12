"""Data models for Connect the Dots neurosymbolic literature-based discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EntityType(str, Enum):
    CONCEPT = "Concept"
    METHOD = "Method"
    DATASET = "Dataset"
    FINDING = "Finding"


class AliasStatus(str, Enum):
    CANONICAL = "CANONICAL"
    CANDIDATE_ALIAS = "CANDIDATE_ALIAS"
    REJECTED_ALIAS = "REJECTED_ALIAS"


class BridgeStatus(str, Enum):
    VERIFIED_BRIDGE = "VERIFIED_BRIDGE"
    HYPOTHESIS_CANDIDATE = "HYPOTHESIS_CANDIDATE"
    COINCIDENCE_REJECTED = "COINCIDENCE_REJECTED"


@dataclass(frozen=True)
class PaperRecord:
    paper_id: str
    title: str
    domain: str
    year: int
    authors: tuple[str, ...]
    abstract: str
    concepts: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    outcomes: tuple[str, ...] = ()
    negative_notes: tuple[str, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "domain": self.domain,
            "year": self.year,
            "authors": list(self.authors),
            "abstract": self.abstract,
            "concepts": list(self.concepts),
            "methods": list(self.methods),
            "datasets": list(self.datasets),
            "findings": list(self.findings),
            "conditions": list(self.conditions),
            "outcomes": list(self.outcomes),
            "negative_notes": list(self.negative_notes),
            "provenance": dict(self.provenance),
        }


@dataclass
class EntityNode:
    node_id: str
    label: str
    entity_type: EntityType
    domains: set[str] = field(default_factory=set)
    paper_ids: set[str] = field(default_factory=set)
    aliases: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "entity_type": self.entity_type.value,
            "domains": sorted(self.domains),
            "paper_ids": sorted(self.paper_ids),
            "aliases": sorted(self.aliases),
        }


@dataclass(frozen=True)
class AliasCandidate:
    surface_a: str
    surface_b: str
    similarity: float
    status: AliasStatus
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_a": self.surface_a,
            "surface_b": self.surface_b,
            "similarity": round(self.similarity, 4),
            "status": self.status.value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class Hyperedge:
    edge_id: str
    paper_id: str
    domain: str
    method: str
    dataset: str
    condition: str
    outcome: str
    concepts: tuple[str, ...]
    finding: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "paper_id": self.paper_id,
            "domain": self.domain,
            "method": self.method,
            "dataset": self.dataset,
            "condition": self.condition,
            "outcome": self.outcome,
            "concepts": list(self.concepts),
            "finding": self.finding,
        }


@dataclass(frozen=True)
class BridgeCandidate:
    bridge_id: str
    source_concept: str
    source_domain: str
    bridge_term: str
    target_concept: str
    target_domain: str
    source_papers: tuple[str, ...]
    target_papers: tuple[str, ...]
    raw_cooccurrence_score: float
    adamic_adar_penalty: float
    idf_specificity: float
    specificity_score: float
    shared_motif: str
    status: BridgeStatus
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bridge_id": self.bridge_id,
            "source_concept": self.source_concept,
            "source_domain": self.source_domain,
            "bridge_term": self.bridge_term,
            "target_concept": self.target_concept,
            "target_domain": self.target_domain,
            "source_papers": list(self.source_papers),
            "target_papers": list(self.target_papers),
            "raw_cooccurrence_score": round(self.raw_cooccurrence_score, 4),
            "adamic_adar_penalty": round(self.adamic_adar_penalty, 4),
            "idf_specificity": round(self.idf_specificity, 4),
            "specificity_score": round(self.specificity_score, 4),
            "shared_motif": self.shared_motif,
            "status": self.status.value,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class ValidationAudit:
    bridge_id: str
    scope_compatible: bool
    provenance_disjoint: bool
    hub_dominated: bool
    supporting_passages: tuple[str, ...]
    negative_passages: tuple[str, ...]
    final_status: BridgeStatus
    proposed_checks: tuple[str, ...]
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bridge_id": self.bridge_id,
            "scope_compatible": self.scope_compatible,
            "provenance_disjoint": self.provenance_disjoint,
            "hub_dominated": self.hub_dominated,
            "supporting_passages": list(self.supporting_passages),
            "negative_passages": list(self.negative_passages),
            "final_status": self.final_status.value,
            "proposed_checks": list(self.proposed_checks),
            "notes": self.notes,
        }


@dataclass
class ResearchPassport:
    run_id: str
    seed: int
    corpus_size: int
    domains: tuple[str, ...]
    nodes: list[EntityNode]
    aliases: list[AliasCandidate]
    hyperedges: list[Hyperedge]
    bridges: list[BridgeCandidate]
    audits: list[ValidationAudit]
    digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "corpus_size": self.corpus_size,
            "domains": list(self.domains),
            "nodes": [n.to_dict() for n in self.nodes],
            "aliases": [a.to_dict() for a in self.aliases],
            "hyperedges": [h.to_dict() for h in self.hyperedges],
            "bridges": [b.to_dict() for b in self.bridges],
            "audits": [a.to_dict() for a in self.audits],
            "digest": self.digest,
        }
