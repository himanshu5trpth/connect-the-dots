"""Neurosymbolic discovery engine for Connect the Dots."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .models import (
    AliasCandidate,
    AliasStatus,
    BridgeCandidate,
    BridgeStatus,
    EntityNode,
    EntityType,
    Hyperedge,
    PaperRecord,
    ResearchPassport,
    ValidationAudit,
)

GENERIC_HUB_TERMS = frozenset(
    {
        "machine learning",
        "optimization",
        "accuracy",
        "deep learning",
        "neural network",
        "performance",
        "algorithm",
        "model",
        "data",
        "analysis",
        "simulation",
    }
)


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-]", " ", text.lower())).strip()


def _bigrams(text: str) -> set[str]:
    cleaned = f" {_norm_key(text)} "
    if len(cleaned) < 2:
        return {cleaned}
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def surface_similarity(a: str, b: str) -> float:
    """Compute blended token-Jaccard + character-bigram Dice similarity."""
    na, nb = _norm_key(a), _norm_key(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = set(na.split()), set(nb.split())
    jacc = len(ta & tb) / max(1, len(ta | tb))
    ba, bb = _bigrams(na), _bigrams(nb)
    dice = (2.0 * len(ba & bb)) / max(1, len(ba) + len(bb))
    return 0.55 * jacc + 0.45 * dice


def _stable_id(prefix: str, *parts: str) -> str:
    raw = "|".join(parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def get_demo_corpus() -> list[PaperRecord]:
    """Curated cross-domain corpus: Ecological Resilience, Queueing Networks, Distributed Consensus."""
    return [
        PaperRecord(
            paper_id="eco-01",
            title="Autocorrelation Rise Precedes Shallow Lake Eutrophication",
            domain="Ecological Resilience",
            year=2019,
            authors=("M. Scheffer", "S. Carpenter"),
            abstract=(
                "As shallow lakes approach a tipping point under nutrient loading, recovery from small "
                "perturbations slows down. Lag-1 autocorrelation and variance of chlorophyll time series "
                "increase sharply before regime shift. Optimization of monitoring intervals improves accuracy."
            ),
            concepts=("tipping point", "critical slowing down", "lag-1 autocorrelation", "regime shift", "optimization"),
            methods=("AR(1) rolling window estimator", "detrended fluctuation analysis"),
            datasets=("Lake Mendota sensor series",),
            findings=("Lag-1 autocorrelation rises 40% prior to eutrophication bifurcation.",),
            conditions=("slowly driven nonlinear dynamical system", "additive stochastic noise"),
            outcomes=("early warning before regime shift",),
        ),
        PaperRecord(
            paper_id="eco-02",
            title="Variance Scaling in Semi-Arid Vegetation Collapse",
            domain="Ecological Resilience",
            year=2021,
            authors=("V. Dakos", "E. van Nes"),
            abstract=(
                "Spatial and temporal variance scaling signals critical slowing down near desertification "
                "thresholds. Lag-1 autocorrelation remains robust even when optimization of sensor placement "
                "is constrained by sparse field accuracy."
            ),
            concepts=("desertification threshold", "critical slowing down", "lag-1 autocorrelation", "optimization", "accuracy"),
            methods=("AR(1) rolling window estimator", "spatial Kendall tau"),
            datasets=("Sahel NDVI 20-year panel",),
            findings=("Critical slowing down generalizes across spatial vegetation patches.",),
            conditions=("slowly driven nonlinear dynamical system", "coupled spatial patches"),
            outcomes=("early warning before regime shift",),
        ),
        PaperRecord(
            paper_id="queue-01",
            title="Heavy-Traffic Congestion Collapse in Microservice Queueing Networks",
            domain="Queueing Networks",
            year=2022,
            authors=("R. Srikant", "L. Ying"),
            abstract=(
                "Near capacity saturation, retry storms push microservice queues across a metastable "
                "bifurcation. Queue-length lag-1 autocorrelation exhibits critical slowing down minutes "
                "before throughput collapse. Optimization of thread pools improves steady-state accuracy."
            ),
            concepts=("metastable bifurcation", "critical slowing down", "lag-1 autocorrelation", "retry storm", "optimization"),
            methods=("AR(1) rolling window estimator", "Lyapunov drift analysis"),
            datasets=("CloudRPC 10M trace",),
            findings=("Lag-1 autocorrelation spikes 90 seconds before queue throughput collapse.",),
            conditions=("slowly driven nonlinear dynamical system", "state-dependent retry feedback"),
            outcomes=("early warning before throughput collapse",),
        ),
        PaperRecord(
            paper_id="queue-02",
            title="Bufferbloat Oscillation Under Adaptive Admission Control",
            domain="Queueing Networks",
            year=2023,
            authors=("K. Jagannathan", "A. Eryilmaz"),
            abstract=(
                "Adaptive admission controllers can induce limit-cycle oscillations when feedback delay "
                "exceeds round-trip time. We evaluate optimization heuristics and accuracy metrics."
            ),
            concepts=("bufferbloat", "limit-cycle oscillation", "optimization", "accuracy"),
            methods=("fluid-limit ODE",),
            datasets=("Datacenter P99 telemetry",),
            findings=("Delayed feedback triggers oscillatory queue spikes.",),
            conditions=("fixed-delay feedback loop",),
            outcomes=("bounded queue oscillation",),
            negative_notes=("Purely deterministic delay oscillations do not always exhibit stochastic AR(1) drift.",),
        ),
        PaperRecord(
            paper_id="cons-01",
            title="View-Change Cascading Stalls in Partially Synchronous Consensus",
            domain="Distributed Consensus",
            year=2024,
            authors=("D. Malkhi", "I. Abraham"),
            abstract=(
                "Under fluctuating network latency, leader election view-changes can enter a metastable "
                "livelock. Commit-latency lag-1 autocorrelation and recovery-time variance reveal critical "
                "slowing down prior to consensus stall. Optimization of timeout backoff improves accuracy."
            ),
            concepts=("consensus livelock", "critical slowing down", "lag-1 autocorrelation", "optimization", "accuracy"),
            methods=("AR(1) rolling window estimator", "TLA+ stochastic model checking"),
            datasets=("BFT-Bench WAN trace",),
            findings=("Commit-latency AR(1) rises monotonically before view-change livelock.",),
            conditions=("slowly driven nonlinear dynamical system", "adversarial latency drift"),
            outcomes=("early warning before consensus stall",),
        ),
        PaperRecord(
            paper_id="cons-02",
            title="Quorum Intersection Under Byzantine Churn",
            domain="Distributed Consensus",
            year=2020,
            authors=("C. Cachin", "M. Vukolic"),
            abstract=(
                "We analyze quorum intersection invariants under node churn. Optimization of gossip "
                "fanout preserves safety and message accuracy."
            ),
            concepts=("quorum intersection", "Byzantine churn", "optimization", "accuracy"),
            methods=("probabilistic quorum proof",),
            datasets=("GeoBFT synthetic cluster",),
            findings=("Fanout O(log N) preserves quorum intersection with high probability.",),
            conditions=("asynchronous churn",),
            outcomes=("safety invariant preservation",),
        ),
    ]


def load_corpus(path: Path | str) -> list[PaperRecord]:
    """Load PaperRecord entries from a JSON or JSONL file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        raw_items = data["papers"] if isinstance(data, dict) and "papers" in data else data
    records: list[PaperRecord] = []
    for item in raw_items:
        records.append(
            PaperRecord(
                paper_id=str(item["paper_id"]),
                title=str(item["title"]),
                domain=str(item["domain"]),
                year=int(item.get("year", 2024)),
                authors=tuple(item.get("authors", ())),
                abstract=str(item.get("abstract", "")),
                concepts=tuple(item.get("concepts", ())),
                methods=tuple(item.get("methods", ())),
                datasets=tuple(item.get("datasets", ())),
                findings=tuple(item.get("findings", ())),
                conditions=tuple(item.get("conditions", ())),
                outcomes=tuple(item.get("outcomes", ())),
                negative_notes=tuple(item.get("negative_notes", ())),
                provenance=dict(item.get("provenance", {})),
            )
        )
    return records


def ingest_corpus(records: Iterable[PaperRecord], seed: int = 42) -> tuple[list[EntityNode], list[AliasCandidate], list[Hyperedge]]:
    """Extract typed nodes, flag CANDIDATE_ALIAS pairs without silent merging, and build role-typed hyperedges."""
    rng = random.Random(seed)
    _ = rng.random()  # deterministic seed anchor

    nodes_by_key: dict[tuple[str, str], EntityNode] = {}
    hyperedges: list[Hyperedge] = []

    def register(label: str, etype: EntityType, domain: str, paper_id: str) -> None:
        key = (etype.value, _norm_key(label))
        if not key[1]:
            return
        if key not in nodes_by_key:
            nodes_by_key[key] = EntityNode(
                node_id=_stable_id(etype.value[:3].lower(), etype.value, key[1]),
                label=label.strip(),
                entity_type=etype,
            )
        node = nodes_by_key[key]
        node.domains.add(domain)
        node.paper_ids.add(paper_id)
        node.aliases.add(label.strip())

    for rec in records:
        for c in rec.concepts:
            register(c, EntityType.CONCEPT, rec.domain, rec.paper_id)
        for m in rec.methods:
            register(m, EntityType.METHOD, rec.domain, rec.paper_id)
        for d in rec.datasets:
            register(d, EntityType.DATASET, rec.domain, rec.paper_id)
        for f in rec.findings:
            register(f, EntityType.FINDING, rec.domain, rec.paper_id)

        method = rec.methods[0] if rec.methods else "unspecified method"
        dataset = rec.datasets[0] if rec.datasets else "unspecified dataset"
        condition = "; ".join(rec.conditions) if rec.conditions else "unspecified condition"
        outcome = rec.outcomes[0] if rec.outcomes else "unspecified outcome"
        finding = rec.findings[0] if rec.findings else rec.title
        hyperedges.append(
            Hyperedge(
                edge_id=_stable_id("he", rec.paper_id, method, dataset),
                paper_id=rec.paper_id,
                domain=rec.domain,
                method=method,
                dataset=dataset,
                condition=condition,
                outcome=outcome,
                concepts=rec.concepts,
                finding=finding,
            )
        )

    # Detect surface-similar alias candidates without silently merging them
    node_list = sorted(nodes_by_key.values(), key=lambda n: (n.entity_type.value, n.label.lower()))
    aliases: list[AliasCandidate] = []
    for i in range(len(node_list)):
        for j in range(i + 1, len(node_list)):
            na, nb = node_list[i], node_list[j]
            if na.entity_type != nb.entity_type:
                continue
            sim = surface_similarity(na.label, nb.label)
            if 0.50 <= sim < 1.0:
                aliases.append(
                    AliasCandidate(
                        surface_a=na.label,
                        surface_b=nb.label,
                        similarity=sim,
                        status=AliasStatus.CANDIDATE_ALIAS,
                        reason="Surface similarity detected; preserved as CANDIDATE_ALIAS pending explicit curation.",
                    )
                )

    return node_list, aliases, hyperedges


def find_bridges(
    records: list[PaperRecord],
    nodes: list[EntityNode],
    hyperedges: list[Hyperedge],
    min_specificity: float = 0.0,
) -> list[BridgeCandidate]:
    """Discover Swanson-style ABC cross-domain bridges with Adamic-Adar & IDF hub penalties."""
    paper_map = {r.paper_id: r for r in records}
    n_papers = max(1, len(records))

    # Map normalized concept/method -> papers and domains
    term_papers: dict[str, set[str]] = defaultdict(set)
    term_label: dict[str, str] = {}
    concept_domains: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        all_terms = list(rec.concepts) + list(rec.methods)
        for t in all_terms:
            k = _norm_key(t)
            if not k:
                continue
            term_papers[k].add(rec.paper_id)
            term_label.setdefault(k, t)
        for c in rec.concepts:
            ck = _norm_key(c)
            if ck:
                concept_domains[ck].add(rec.domain)

    # Co-occurrence between terms within the same paper
    cooccur_papers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for rec in records:
        terms = sorted({_norm_key(t) for t in list(rec.concepts) + list(rec.methods) if _norm_key(t)})
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                cooccur_papers[(terms[i], terms[j])].add(rec.paper_id)
                cooccur_papers[(terms[j], terms[i])].add(rec.paper_id)

    # Term degree in concept/method co-occurrence graph
    term_degree: dict[str, int] = defaultdict(int)
    for (u, v), pset in cooccur_papers.items():
        if pset:
            term_degree[u] += 1

    # Hyperedge lookup by paper_id for shared relational motif detection
    edge_by_paper = {he.paper_id: he for he in hyperedges}

    candidates: list[BridgeCandidate] = []
    seen_triples: set[tuple[str, str, str]] = set()
    concept_keys = sorted(concept_domains.keys())

    for a_key in concept_keys:
        for c_key in concept_keys:
            if a_key >= c_key:
                continue
            # Must be in disjoint domain clusters and never co-occur directly
            if cooccur_papers.get((a_key, c_key)):
                continue
            dom_a = concept_domains[a_key]
            dom_c = concept_domains[c_key]
            if not (dom_a and dom_c and dom_a.isdisjoint(dom_c)):
                continue

            # Find bridging term B
            for b_key, b_papers in term_papers.items():
                if b_key in (a_key, c_key):
                    continue
                p_ab = cooccur_papers.get((a_key, b_key), set())
                p_bc = cooccur_papers.get((b_key, c_key), set())
                if not p_ab or not p_bc:
                    continue

                # Restrict to papers in dom_a for A and dom_c for C
                src_papers = sorted(pid for pid in p_ab if paper_map[pid].domain in dom_a)
                tgt_papers = sorted(pid for pid in p_bc if paper_map[pid].domain in dom_c)
                if not src_papers or not tgt_papers:
                    continue

                triple = (a_key, b_key, c_key)
                if triple in seen_triples:
                    continue
                seen_triples.add(triple)

                # Shared hyperedge motif (method/condition alignment)
                src_methods = { _norm_key(edge_by_paper[pid].method) for pid in src_papers if pid in edge_by_paper }
                tgt_methods = { _norm_key(edge_by_paper[pid].method) for pid in tgt_papers if pid in edge_by_paper }
                shared_methods = src_methods & tgt_methods
                src_conds = { _norm_key(edge_by_paper[pid].condition) for pid in src_papers if pid in edge_by_paper }
                tgt_conds = { _norm_key(edge_by_paper[pid].condition) for pid in tgt_papers if pid in edge_by_paper }
                motif_parts = sorted(shared_methods)
                if any("nonlinear dynamical" in sc for sc in src_conds) and any("nonlinear dynamical" in tc for tc in tgt_conds):
                    motif_parts.append("nonlinear dynamical regime")
                shared_motif = "; ".join(motif_parts) if motif_parts else "co-citation bridge only"
                motif_bonus = 0.45 if shared_methods else 0.0

                raw_score = math.sqrt(len(src_papers) * len(tgt_papers)) + motif_bonus
                deg_b = max(1, term_degree.get(b_key, 1))
                aa_penalty = 1.0 / math.log(1.0 + deg_b)
                df_b = len(b_papers)
                idf_spec = max(0.02, math.log((n_papers + 1.0) / (df_b + 0.5)))
                is_hub = b_key in GENERIC_HUB_TERMS or idf_spec < 0.30
                specificity = raw_score * aa_penalty * idf_spec * (0.25 if is_hub else 1.0)

                if specificity < min_specificity:
                    continue

                dom_a_label = sorted(dom_a)[0]
                dom_c_label = sorted(dom_c)[0]
                status = BridgeStatus.COINCIDENCE_REJECTED if is_hub else BridgeStatus.HYPOTHESIS_CANDIDATE
                rationale = (
                    f"Demoted generic hub '{term_label[b_key]}' (df={df_b}/{n_papers}, deg={deg_b})."
                    if is_hub
                    else f"Cross-domain bridge via '{term_label[b_key]}' with motif '{shared_motif}'."
                )

                candidates.append(
                    BridgeCandidate(
                        bridge_id=_stable_id("br", a_key, b_key, c_key),
                        source_concept=term_label[a_key],
                        source_domain=dom_a_label,
                        bridge_term=term_label[b_key],
                        target_concept=term_label[c_key],
                        target_domain=dom_c_label,
                        source_papers=tuple(src_papers),
                        target_papers=tuple(tgt_papers),
                        raw_cooccurrence_score=raw_score,
                        adamic_adar_penalty=aa_penalty,
                        idf_specificity=idf_spec,
                        specificity_score=specificity,
                        shared_motif=shared_motif,
                        status=status,
                        rationale=rationale,
                    )
                )

    candidates.sort(key=lambda b: (-b.specificity_score, b.bridge_id))
    return candidates


def validate_bridges(
    records: list[PaperRecord],
    hyperedges: list[Hyperedge],
    bridges: list[BridgeCandidate],
) -> tuple[list[BridgeCandidate], list[ValidationAudit]]:
    """Audit candidate bridges for scope compatibility, disjoint provenance, and hub dominance."""
    paper_map = {r.paper_id: r for r in records}
    edge_map = {he.paper_id: he for he in hyperedges}

    updated_bridges: list[BridgeCandidate] = []
    audits: list[ValidationAudit] = []

    for br in bridges:
        src_authors = {a for pid in br.source_papers for a in paper_map[pid].authors}
        tgt_authors = {a for pid in br.target_papers for a in paper_map[pid].authors}
        provenance_disjoint = (
            set(br.source_papers).isdisjoint(set(br.target_papers))
            and src_authors.isdisjoint(tgt_authors)
        )

        src_conds = " ".join(edge_map[pid].condition.lower() for pid in br.source_papers if pid in edge_map)
        tgt_conds = " ".join(edge_map[pid].condition.lower() for pid in br.target_papers if pid in edge_map)
        scope_compatible = (
            ("nonlinear dynamical" in src_conds and "nonlinear dynamical" in tgt_conds)
            or br.shared_motif != "co-citation bridge only"
        )

        hub_dominated = (
            _norm_key(br.bridge_term) in GENERIC_HUB_TERMS
            or br.idf_specificity < 0.30
            or br.adamic_adar_penalty < 0.28
        )

        supporting: list[str] = []
        negative: list[str] = []
        for pid in list(br.source_papers) + list(br.target_papers):
            rec = paper_map[pid]
            supporting.append(f"[{rec.paper_id} | {rec.domain}] {rec.findings[0] if rec.findings else rec.title}")
            for note in rec.negative_notes:
                negative.append(f"[{rec.paper_id}] {note}")

        if hub_dominated or not provenance_disjoint or not scope_compatible:
            final_status = BridgeStatus.COINCIDENCE_REJECTED
            notes = "Rejected by Coincidence Filter: "
            reasons = []
            if hub_dominated:
                reasons.append("generic hub dominance")
            if not provenance_disjoint:
                reasons.append("overlapping provenance")
            if not scope_compatible:
                reasons.append("incompatible dynamical scope")
            notes += ", ".join(reasons) + "."
        elif br.specificity_score >= 0.20 and len(supporting) >= 2 and not negative:
            final_status = BridgeStatus.VERIFIED_BRIDGE
            notes = "Verified cross-domain structural bridge with disjoint provenance and aligned hyperedge motif."
        else:
            final_status = BridgeStatus.HYPOTHESIS_CANDIDATE
            notes = "Plausible cross-domain bridge; labeled HYPOTHESIS_CANDIDATE pending direct cross-domain test."

        proposed_checks = (
            f"Run {br.shared_motif} on {br.target_domain} telemetry to test {br.source_concept} -> {br.target_concept}.",
            f"Check false-positive rate of '{br.bridge_term}' under stationary null surrogates.",
        )

        updated_bridges.append(
            BridgeCandidate(
                bridge_id=br.bridge_id,
                source_concept=br.source_concept,
                source_domain=br.source_domain,
                bridge_term=br.bridge_term,
                target_concept=br.target_concept,
                target_domain=br.target_domain,
                source_papers=br.source_papers,
                target_papers=br.target_papers,
                raw_cooccurrence_score=br.raw_cooccurrence_score,
                adamic_adar_penalty=br.adamic_adar_penalty,
                idf_specificity=br.idf_specificity,
                specificity_score=br.specificity_score,
                shared_motif=br.shared_motif,
                status=final_status,
                rationale=notes,
            )
        )
        audits.append(
            ValidationAudit(
                bridge_id=br.bridge_id,
                scope_compatible=scope_compatible,
                provenance_disjoint=provenance_disjoint,
                hub_dominated=hub_dominated,
                supporting_passages=tuple(supporting),
                negative_passages=tuple(negative),
                final_status=final_status,
                proposed_checks=proposed_checks,
                notes=notes,
            )
        )

    return updated_bridges, audits


def run_pipeline(records: list[PaperRecord], seed: int = 42, min_specificity: float = 0.0) -> ResearchPassport:
    """Run the full Connect the Dots pipeline and return a signed ResearchPassport."""
    nodes, aliases, hyperedges = ingest_corpus(records, seed=seed)
    raw_bridges = find_bridges(records, nodes, hyperedges, min_specificity=min_specificity)
    bridges, audits = validate_bridges(records, hyperedges, raw_bridges)

    domains = tuple(sorted({r.domain for r in records}))
    run_id = _stable_id("run", str(seed), str(len(records)), *domains)
    passport = ResearchPassport(
        run_id=run_id,
        seed=seed,
        corpus_size=len(records),
        domains=domains,
        nodes=nodes,
        aliases=aliases,
        hyperedges=hyperedges,
        bridges=bridges,
        audits=audits,
    )
    canonical = json.dumps(passport.to_dict(), sort_keys=True, separators=(",", ":"))
    passport.digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return passport
