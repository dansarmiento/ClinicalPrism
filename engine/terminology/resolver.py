"""End-to-end Milestone M3 ConceptResolver coordinating Stages 1 through 5."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from engine.contracts import CacheMode, ConceptSetContract, EnvironmentManifest, OMOPDomain
from engine.terminology.cache import PhraseCache, build_cache_key
from engine.terminology.config import MANIFESTS_DIR, ResolutionMode, TerminologyConfig
from engine.terminology.db import PostgresTerminologyRepository, TerminologyRepository
from engine.terminology.disambiguator import ClinicalDisambiguator, TerminologyLLMClient
from engine.terminology.embeddings import EmbeddingBackend, SapBERTEmbedder
from engine.terminology.extractor import (
    ExtractedEntity,
    analyze_entity_span,
    extract_clinical_entities,
)
from engine.terminology.retriever import HybridTerminologyRetriever, RetrievalBundle
from engine.terminology.rollup import ConceptRollupEngine


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    """Validated C4 ConceptSetContract paired with lightweight M3 execution telemetry."""

    contract: ConceptSetContract
    cache_hit: bool
    cache_key: str
    resolution_mode: ResolutionMode
    cache_mode: CacheMode
    tier_used: int
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_guardrail_fallback: bool = False


def load_environment_manifest(manifest_path: Path | None = None) -> EnvironmentManifest:
    """Load and strictly validate C1 EnvironmentManifest from disk."""
    path = manifest_path or (MANIFESTS_DIR / "environment_manifest.json")
    return EnvironmentManifest.model_validate_json(path.read_text(encoding="utf-8"))


class ConceptResolver:
    """Headless Clinical Concept Resolution Engine (Stages 1-5 -> validated C4)."""

    def __init__(
        self,
        *,
        manifest: EnvironmentManifest,
        repository: TerminologyRepository | None = None,
        embedder: EmbeddingBackend | None = None,
        cache: PhraseCache | None = None,
        llm_client: TerminologyLLMClient | None = None,
        config: TerminologyConfig | None = None,
        local_files_only: bool = True,
        fallback_on_llm_error: bool = False,
    ) -> None:
        self._config = config or TerminologyConfig()
        self._manifest = manifest
        self._owns_repo = repository is None
        self._repo: TerminologyRepository = repository or PostgresTerminologyRepository(
            self._config
        )
        self._embedder: EmbeddingBackend = embedder or SapBERTEmbedder(
            model_id=self._config.model_id,
            model_revision=self._config.model_revision,
            max_token_length=self._config.max_token_length,
            batch_size=self._config.batch_size,
            local_files_only=local_files_only,
        )
        self._owns_cache = cache is None
        self._cache = cache or PhraseCache(self._config.cache_path)
        self._retriever = HybridTerminologyRetriever(
            self._repo,
            self._embedder,
            self._config.rrf,
        )
        self._disambiguator = ClinicalDisambiguator(
            self._repo,
            self._retriever,
            llm_client=llm_client,
            fallback_on_llm_error=fallback_on_llm_error,
        )
        self._rollup = ConceptRollupEngine(self._repo, self._config)

    @property
    def manifest(self) -> EnvironmentManifest:
        return self._manifest

    @property
    def cache(self) -> PhraseCache:
        return self._cache

    def close(self) -> None:
        if self._owns_cache:
            self._cache.close()
        if self._owns_repo and hasattr(self._repo, "close"):
            self._repo.close()

    def __enter__(self) -> ConceptResolver:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _resolve_extracted_entity(
        self,
        entity: ExtractedEntity,
        *,
        domain_hint: OMOPDomain | None,
        cache_mode: CacheMode,
        resolution_mode: ResolutionMode,
    ) -> ResolutionResult:
        start_ts = time.perf_counter()

        cache_phrase = (
            f"{entity.raw_span} => {entity.canonical_query}"
            if entity.canonical_query != entity.raw_span
            else entity.raw_span
        )
        if entity.context_text.casefold() != entity.raw_span.casefold():
            cache_phrase = f"{cache_phrase} | ctx:{entity.context_text}"

        effective_domain = domain_hint or entity.inferred_domain
        embeddings_fp = self._repo.fetch_embeddings_fingerprint()
        cache_key = build_cache_key(
            manifest=self._manifest,
            embedding_model_id=self._embedder.model_id,
            embedding_model_revision=self._embedder.model_revision,
            embeddings_fingerprint=embeddings_fp,
            rrf_config=self._config.rrf,
            procedure_min_levels_limit=self._config.procedure_min_levels_limit,
            pipeline_rules_version=self._config.pipeline_rules_version,
            llm_mode=self._disambiguator.llm_mode,
            resolution_mode=resolution_mode,
            normalized_phrase=cache_phrase,
            domain_hint=effective_domain,
        )

        cached = self._cache.get(
            cache_key,
            cache_mode=cache_mode,
            expected_manifest_id=self._manifest.manifest_id,
        )
        if cached is not None:
            elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
            return ResolutionResult(
                contract=cached,
                cache_hit=True,
                cache_key=cache_key,
                resolution_mode=resolution_mode,
                cache_mode=cache_mode,
                tier_used=0,
                latency_ms=elapsed_ms,
            )

        if (
            entity.is_out_of_scope
            or (entity.is_homonym_ambiguous and resolution_mode == ResolutionMode.CHAMPION)
            or (entity.atc_class_codes and resolution_mode == ResolutionMode.CHAMPION)
            or not entity.canonical_query
        ):
            empty_bundle = RetrievalBundle(
                query_text=entity.canonical_query,
                domain_filter=effective_domain,
                tier_used=1,
                tier1_candidates=(),
                tier2_candidates=(),
                active_candidates=(),
            )
            outcome = self._disambiguator.disambiguate(
                entity,
                empty_bundle,
                resolution_mode=resolution_mode,
            )
        else:
            bundle = self._retriever.retrieve(
                entity.canonical_query,
                domain=effective_domain,
                allow_tier2_fallback=True,
                max_candidates=15,
            )
            outcome = self._disambiguator.disambiguate(
                entity,
                bundle,
                resolution_mode=resolution_mode,
            )

        contract = self._rollup.build_contract(
            entity,
            outcome,
            resolution_mode=resolution_mode,
        )

        if not outcome.llm_guardrail_fallback:
            self._cache.put(
                cache_key,
                manifest_id=self._manifest.manifest_id,
                contract=contract,
                cache_mode=cache_mode,
            )

        elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
        return ResolutionResult(
            contract=contract,
            cache_hit=False,
            cache_key=cache_key,
            resolution_mode=resolution_mode,
            cache_mode=cache_mode,
            tier_used=outcome.tier_used,
            latency_ms=elapsed_ms,
            prompt_tokens=outcome.prompt_tokens,
            completion_tokens=outcome.completion_tokens,
            llm_guardrail_fallback=outcome.llm_guardrail_fallback,
        )

    def resolve_phrase(
        self,
        phrase: str,
        *,
        context_text: str | None = None,
        domain_hint: OMOPDomain | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
        resolution_mode: ResolutionMode = ResolutionMode.CHAMPION,
    ) -> ResolutionResult:
        """Resolve a single clinical entity span into a validated C4 ConceptSetContract."""
        entity = analyze_entity_span(
            phrase,
            context_text=context_text,
            domain_hint=domain_hint,
        )
        return self._resolve_extracted_entity(
            entity,
            domain_hint=domain_hint,
            cache_mode=cache_mode,
            resolution_mode=resolution_mode,
        )

    def resolve_query(
        self,
        query_text: str,
        *,
        domain_hint: OMOPDomain | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
        resolution_mode: ResolutionMode = ResolutionMode.CHAMPION,
    ) -> tuple[ResolutionResult, ...]:
        """Extract clinical entities from a natural-language query and resolve each to C4."""
        entities = extract_clinical_entities(query_text, domain_hint=domain_hint)
        return tuple(
            self._resolve_extracted_entity(
                entity,
                domain_hint=domain_hint,
                cache_mode=cache_mode,
                resolution_mode=resolution_mode,
            )
            for entity in entities
        )
