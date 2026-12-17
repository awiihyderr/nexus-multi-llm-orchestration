"""Agentic RAG: chunking, embeddings, BM25, hybrid fusion, ACLs and grounding."""

from __future__ import annotations

import pytest

from nexus.rag.chunking import chunk_document, split_sections, split_sentences
from nexus.rag.corpus import corpus_stats, load_corpus
from nexus.rag.embeddings import HashingEmbedder, cosine_similarity
from nexus.rag.grounding import (
    split_claim_sentences,
    used_citations,
    validate_grounding,
)
from nexus.rag.lexical import BM25Index, tokenize
from nexus.rag.retriever import AccessContext
from nexus.schemas.rag import Citation, DocumentACL
from tests.conftest import CORPUS_DIR

# --- Chunking ---------------------------------------------------------------


class TestChunking:
    MARKDOWN = """# Doc Title

## 1 Purpose

This standard governs lateral systems. It applies to new construction.

## 3 Design

### 3.1 Heights

Buildings over 20 m need a dual system. Peer review applies over 75 m.
"""

    def test_sections_carry_their_heading_path(self) -> None:
        sections = split_sections(self.MARKDOWN)
        paths = [s.path for s in sections]
        assert "Doc Title > 1 Purpose" in paths
        assert "Doc Title > 3 Design > 3.1 Heights" in paths

    def test_markdown_without_headings_still_chunks(self) -> None:
        sections = split_sections("Just a paragraph of prose with no heading at all.")
        assert len(sections) == 1
        assert sections[0].path == "Document body"

    def test_chunk_ids_are_stable_and_ordered(self) -> None:
        first = chunk_document(doc_id="X-1", markdown=self.MARKDOWN)
        second = chunk_document(doc_id="X-1", markdown=self.MARKDOWN)
        assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
        assert first[0].chunk_id == "X-1::c001"
        assert [c.ordinal for c in first] == sorted(c.ordinal for c in first)

    def test_every_chunk_knows_its_section(self) -> None:
        for chunk in chunk_document(doc_id="X-1", markdown=self.MARKDOWN):
            assert chunk.section, "a citation is only auditable if the section is known"
            assert chunk.doc_id == "X-1"
            assert chunk.token_estimate > 0

    def test_long_sections_split_with_sentence_overlap(self) -> None:
        body = "## S\n\n" + " ".join(f"Sentence number {i} says something." for i in range(120))
        chunks = chunk_document(doc_id="L", markdown=body, target_tokens=60, overlap_sentences=1)
        assert len(chunks) > 1
        # Consecutive chunks must share text, or a boundary-spanning claim is lost.
        first_tail = chunks[0].text.split(". ")[-1]
        assert first_tail[:20] in chunks[1].text

    def test_sentence_splitter_keeps_decimals_and_codes_intact(self) -> None:
        sentences = split_sentences("Drift is 0.020 times height. ASCE 7-22 Ch. 27 applies.")
        assert any("0.020" in s for s in sentences)

    def test_trivial_fragments_are_dropped(self) -> None:
        assert chunk_document(doc_id="T", markdown="## H\n\nShort.") == []


# --- Embeddings -------------------------------------------------------------


class TestHashingEmbedder:
    @pytest.fixture
    def embedder(self) -> HashingEmbedder:
        return HashingEmbedder(dim=384)

    def test_embeddings_are_deterministic(self, embedder: HashingEmbedder) -> None:
        assert embedder.embed("lateral system") == embedder.embed("lateral system")

    def test_vectors_are_unit_length(self, embedder: HashingEmbedder) -> None:
        vector = embedder.embed("dual lateral system with shear walls")
        assert sum(v * v for v in vector) == pytest.approx(1.0, abs=1e-9)

    def test_dimension_is_respected(self) -> None:
        assert len(HashingEmbedder(dim=64).embed("text")) == 64

    def test_empty_text_yields_a_zero_vector(self, embedder: HashingEmbedder) -> None:
        assert set(embedder.embed("")) == {0.0}

    def test_related_text_scores_above_unrelated(self, embedder: HashingEmbedder) -> None:
        query = embedder.embed("lateral system for tall buildings")
        related = embedder.embed("dual lateral system required for buildings over 20 m")
        unrelated = embedder.embed("inspection request deadlines for temporary power")
        assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)

    def test_morphological_variants_are_near_each_other(
        self, embedder: HashingEmbedder
    ) -> None:
        # Character trigrams are what make this work; pure word hashing would score 0.
        a = embedder.embed("setback requirement")
        b = embedder.embed("setbacks requirements")
        assert cosine_similarity(a, b) > 0.4

    def test_tiny_dimension_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            HashingEmbedder(dim=8)

    def test_cosine_rejects_mismatched_lengths(self) -> None:
        with pytest.raises(ValueError):
            cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


# --- BM25 -------------------------------------------------------------------


class TestBM25:
    def test_tokenizer_preserves_identifiers(self) -> None:
        tokens = tokenize("Per ASCE 7-22 Table 12.2-1 and IBC/2021")
        assert "7-22" in tokens
        assert "12.2-1" in tokens
        assert "ibc/2021" in tokens

    def test_tokenizer_removes_stopwords(self) -> None:
        assert "the" not in tokenize("the beam and the column")

    @pytest.fixture
    def index(self):
        documents = load_corpus(CORPUS_DIR)
        index = BM25Index()
        index.index_chunks(
            [c for d in documents for c in d.chunks], {d.meta.doc_id: d.meta for d in documents}
        )
        return index

    def test_index_reports_its_statistics(self, index: BM25Index) -> None:
        stats = index.stats()
        assert stats["chunks"] > 0
        assert stats["vocabulary"] > 100
        assert stats["avg_doc_length"] > 0

    def test_exact_identifier_query_ranks_the_right_document_first(
        self, index: BM25Index
    ) -> None:
        hits = index.search("ASCE 7-22 Table 12.2-1 response modification", top_k=3)
        assert hits
        assert hits[0][0].document.doc_id == "ENG-014"
        assert hits[0][1] > 0

    def test_rarer_terms_carry_more_weight(self, index: BM25Index) -> None:
        assert index.idf("pressurisation") > index.idf("design")

    def test_unmatched_query_returns_nothing(self, index: BM25Index) -> None:
        assert index.search("quantum chromodynamics lepton", top_k=5) == []

    def test_acl_prefilter_excludes_documents_from_ranking(self, index: BM25Index) -> None:
        unfiltered = index.search("billable rate principal engineer", top_k=5)
        assert any(r.document.doc_id == "ENG-030" for r, _ in unfiltered)
        filtered = index.search(
            "billable rate principal engineer",
            top_k=5,
            where=lambda r: r.document.doc_id != "ENG-030",
        )
        assert all(r.document.doc_id != "ENG-030" for r, _ in filtered)

    def test_deleting_a_document_removes_its_chunks(self, index: BM25Index) -> None:
        before = index.count()
        removed = index.delete_document("ENG-030")
        assert removed > 0
        assert index.count() == before - removed
        assert index.search("billable rate principal engineer", top_k=5) == [] or all(
            r.document.doc_id != "ENG-030"
            for r, _ in index.search("billable rate principal engineer", top_k=5)
        )


# --- Corpus -----------------------------------------------------------------


class TestCorpus:
    def test_all_sample_documents_load(self) -> None:
        documents = load_corpus(CORPUS_DIR)
        assert len(documents) == 10
        assert {d.meta.doc_id for d in documents} == {
            "ARCH-001", "ARCH-002", "ENG-014", "ENG-021", "ENG-030",
            "SOP-014", "SOP-022", "PERM-101", "PERM-115", "SOP-GX-007",
        }

    def test_readme_is_skipped_not_rejected(self) -> None:
        # The corpus README has no front matter; it is notes, not a document.
        assert all(d.meta.doc_id != "README" for d in load_corpus(CORPUS_DIR))

    def test_every_document_carries_acl_and_version_metadata(self) -> None:
        for doc in load_corpus(CORPUS_DIR):
            assert doc.meta.acl.tenant_id
            assert doc.meta.version.startswith("v")
            assert doc.meta.acl.classification in {
                "public", "internal", "confidential", "restricted"
            }
            assert doc.meta.checksum
            assert doc.chunks

    def test_unscoped_document_is_rejected(self, tmp_path) -> None:
        from nexus.errors import RetrievalError

        bad = tmp_path / "bad.md"
        bad.write_text("---\ndoc_id: X\ntitle: X\n---\n\n# X\n\nBody text here.\n", encoding="utf-8")
        with pytest.raises(RetrievalError, match="tenant_id"):
            load_corpus(tmp_path)

    def test_stats_summarise_the_corpus(self) -> None:
        stats = corpus_stats(load_corpus(CORPUS_DIR))
        assert stats["documents"] == 10
        assert stats["by_tenant"]["acme-engineering"] == 7
        assert stats["by_tenant"]["globex-construction"] == 3
        assert stats["by_classification"]["restricted"] == 1


# --- ACL evaluation ---------------------------------------------------------


class TestDocumentACL:
    ACL = DocumentACL(
        tenant_id="t1", allowed_groups=["eng-structural"], allowed_roles=["eng-lead", "engineer"]
    )

    def test_matching_tenant_role_and_group_is_permitted(self) -> None:
        assert self.ACL.permits(tenant_id="t1", role="engineer", groups=["eng-structural"])

    def test_wrong_tenant_is_denied(self) -> None:
        assert not self.ACL.permits(tenant_id="t2", role="engineer", groups=["eng-structural"])

    def test_wrong_role_is_denied(self) -> None:
        assert not self.ACL.permits(tenant_id="t1", role="contractor", groups=["eng-structural"])

    def test_wrong_group_is_denied(self) -> None:
        assert not self.ACL.permits(tenant_id="t1", role="engineer", groups=["eng-all"])

    def test_wildcard_group_grants_access(self) -> None:
        assert self.ACL.permits(tenant_id="t1", role="engineer", groups=["*"])

    def test_empty_restrictions_mean_tenant_wide_access(self) -> None:
        open_acl = DocumentACL(tenant_id="t1")
        assert open_acl.permits(tenant_id="t1", role="anyone", groups=[])


# --- Hybrid retrieval -------------------------------------------------------


class TestHybridRetrieval:
    def access(self, demo_keys, key: str) -> AccessContext:
        attrs = demo_keys[key]
        return AccessContext(
            tenant_id=attrs["tenant_id"], role=attrs["role"], groups=tuple(attrs["groups"])
        )

    def test_both_retrievers_contribute(self, retriever, demo_keys) -> None:
        result = retriever.retrieve(
            "dual lateral system drift limit",
            access=self.access(demo_keys, "nexus-demo-acme-lead"),
        )
        assert result.hits
        retrievers = {r for hit in result.hits for r in hit.retrievers}
        assert "dense" in retrievers
        assert "bm25" in retrievers

    def test_hits_are_ordered_by_fused_score(self, retriever, demo_keys) -> None:
        result = retriever.retrieve(
            "permit submittal documents", access=self.access(demo_keys, "nexus-demo-globex-permit")
        )
        scores = [h.fused_score for h in result.hits]
        assert scores == sorted(scores, reverse=True)

    def test_retrieval_is_deterministic(self, retriever, demo_keys) -> None:
        access = self.access(demo_keys, "nexus-demo-acme-lead")
        first = retriever.retrieve("drift limit", access=access)
        second = retriever.retrieve("drift limit", access=access)
        assert [h.chunk.chunk_id for h in first.hits] == [h.chunk.chunk_id for h in second.hits]

    def test_dense_weight_one_ignores_bm25_ranks(self, retriever, demo_keys) -> None:
        access = self.access(demo_keys, "nexus-demo-acme-lead")
        dense_only = retriever.retrieve("ASCE 7-22 Table 12.2-1", access=access, dense_weight=1.0)
        lexical_only = retriever.retrieve("ASCE 7-22 Table 12.2-1", access=access, dense_weight=0.0)
        assert dense_only.dense_weight == 1.0
        assert lexical_only.dense_weight == 0.0
        assert [h.chunk.chunk_id for h in dense_only.hits] != [
            h.chunk.chunk_id for h in lexical_only.hits
        ], "the two signals must genuinely rank differently"

    def test_citations_are_numbered_in_rank_order(self, retriever, demo_keys) -> None:
        result = retriever.retrieve(
            "drift limit Risk Category", access=self.access(demo_keys, "nexus-demo-acme-lead")
        )
        citations = result.citations()
        assert [c.marker for c in citations] == [f"[{i + 1}]" for i in range(len(citations))]
        for citation in citations:
            assert citation.doc_id and citation.version and citation.excerpt

    # --- Permission enforcement --------------------------------------------

    def test_visible_chunk_count_decreases_with_privilege(self, retriever, demo_keys) -> None:
        query = "lateral system drift limit"
        lead = retriever.retrieve(query, access=self.access(demo_keys, "nexus-demo-acme-lead"))
        engineer = retriever.retrieve(
            query, access=self.access(demo_keys, "nexus-demo-acme-engineer")
        )
        contractor = retriever.retrieve(
            query, access=self.access(demo_keys, "nexus-demo-acme-contractor")
        )
        assert lead.total_candidates > engineer.total_candidates > contractor.total_candidates
        assert contractor.acl_filtered_count > lead.acl_filtered_count

    def test_restricted_rate_card_is_invisible_to_a_contractor(
        self, retriever, demo_keys
    ) -> None:
        query = "billable rate for a principal engineer"
        contractor = retriever.retrieve(
            query, access=self.access(demo_keys, "nexus-demo-acme-contractor")
        )
        assert all(h.document.doc_id != "ENG-030" for h in contractor.hits)

        lead = retriever.retrieve(query, access=self.access(demo_keys, "nexus-demo-acme-lead"))
        assert any(h.document.doc_id == "ENG-030" for h in lead.hits), (
            "the control case: the lead must be able to see it"
        )

    def test_confidential_document_is_invisible_to_a_contractor(
        self, retriever, demo_keys
    ) -> None:
        query = "ASCE 7-22 wind exposure category internal pressure"
        contractor = retriever.retrieve(
            query, access=self.access(demo_keys, "nexus-demo-acme-contractor")
        )
        assert all(h.document.doc_id != "ENG-014" for h in contractor.hits)
        engineer = retriever.retrieve(
            query, access=self.access(demo_keys, "nexus-demo-acme-engineer")
        )
        assert any(h.document.doc_id == "ENG-014" for h in engineer.hits)

    def test_cross_tenant_documents_never_surface(self, retriever, demo_keys) -> None:
        globex = retriever.retrieve(
            "lateral system drift limit Risk Category",
            access=self.access(demo_keys, "nexus-demo-globex-permit"),
        )
        assert globex.hits, "globex must still get its own results"
        assert all(h.document.acl.tenant_id == "globex-construction" for h in globex.hits)

        acme = retriever.retrieve(
            "permit submittal review timeline",
            access=self.access(demo_keys, "nexus-demo-acme-lead"),
        )
        assert all(h.document.acl.tenant_id == "acme-engineering" for h in acme.hits)

    def test_document_catalog_respects_permissions(self, retriever, demo_keys) -> None:
        lead = retriever.document_catalog(self.access(demo_keys, "nexus-demo-acme-lead"))
        contractor = retriever.document_catalog(
            self.access(demo_keys, "nexus-demo-acme-contractor")
        )
        assert {d["doc_id"] for d in contractor} < {d["doc_id"] for d in lead}
        assert "ENG-030" not in {d["doc_id"] for d in contractor}

    def test_domain_filter_narrows_results(self, retriever, demo_keys) -> None:
        result = retriever.retrieve(
            "review and sign-off procedure",
            access=self.access(demo_keys, "nexus-demo-acme-lead"),
            domain="sop",
        )
        assert result.hits
        assert all(h.document.domain == "sop" for h in result.hits)

    def test_index_stats_describe_the_backend(self, retriever) -> None:
        stats = retriever.stats()
        assert stats["dense"]["backend"] == "in_memory_exact"
        assert stats["lexical"]["backend"] == "bm25_okapi"
        assert stats["dense"]["chunks"] == stats["lexical"]["chunks"]


# --- Grounding --------------------------------------------------------------


CITATIONS = [
    Citation(
        marker="[1]",
        doc_id="ARCH-001",
        title="Lateral System Design Standard",
        chunk_id="ARCH-001::c004",
        section="3.1 Height Thresholds",
        version="v3.1",
        excerpt="Buildings taller than 20 m shall employ a dual lateral system combining "
        "moment frames with shear walls or braced frames.",
    ),
    Citation(
        marker="[2]",
        doc_id="ARCH-001",
        title="Lateral System Design Standard",
        chunk_id="ARCH-001::c006",
        section="4.1 Drift Limits",
        version="v3.1",
        excerpt="Inter-storey drift under the design earthquake shall not exceed 0.020 "
        "times the storey height for Risk Category II structures.",
    ),
]


class TestGrounding:
    def test_fully_cited_answer_is_grounded(self) -> None:
        answer = (
            "Buildings taller than 20 m shall employ a dual lateral system combining moment "
            "frames with shear walls [1]. Inter-storey drift shall not exceed 0.020 times the "
            "storey height for Risk Category II structures [2]."
        )
        report = validate_grounding(answer, CITATIONS)
        assert report.grounded
        assert report.coverage == 1.0
        assert report.faithfulness > 0.7
        assert report.cited_markers == ["[1]", "[2]"]
        assert not report.uncited_claims

    def test_uncited_claims_fail_grounding(self) -> None:
        answer = (
            "All buildings may use a single lateral system at any height. No peer review is "
            "required for tall structures."
        )
        report = validate_grounding(answer, CITATIONS)
        assert not report.grounded
        assert report.coverage == 0.0
        assert len(report.uncited_claims) == 2

    def test_partial_citation_fails_the_coverage_floor(self) -> None:
        answer = (
            "Buildings taller than 20 m need a dual lateral system [1]. Foundations must be "
            "piled to bedrock in every case. Facades require triple glazing throughout."
        )
        report = validate_grounding(answer, CITATIONS)
        assert report.coverage < 0.8
        assert not report.grounded

    def test_dangling_marker_is_detected(self) -> None:
        report = validate_grounding("A dual lateral system is required [7].", CITATIONS)
        assert not report.grounded
        assert "no matching evidence" in report.notes

    def test_mis_citation_lowers_faithfulness(self) -> None:
        faithful = validate_grounding(
            "Inter-storey drift shall not exceed 0.020 times the storey height for Risk "
            "Category II structures [2].",
            CITATIONS,
        )
        unfaithful = validate_grounding(
            "Curtain wall glazing must be laminated and argon filled on every elevation [2].",
            CITATIONS,
        )
        assert faithful.faithfulness > unfaithful.faithfulness
        assert unfaithful.faithfulness < 0.35

    def test_honest_refusal_counts_as_grounded(self) -> None:
        report = validate_grounding(
            "I could not answer this from the available evidence. No documents matched the "
            "query under the caller's permissions.",
            [],
        )
        assert report.grounded
        assert report.coverage == 1.0

    def test_hedging_boilerplate_is_not_treated_as_a_claim(self) -> None:
        answer = (
            "A dual lateral system is required above 20 m [1]. This should be confirmed "
            "against the latest revision before issue."
        )
        report = validate_grounding(answer, CITATIONS)
        assert report.coverage == 1.0
        assert report.grounded

    def test_claim_splitter_ignores_questions(self) -> None:
        claims = split_claim_sentences(
            "What lateral system is required? A dual system is required above 20 m [1]."
        )
        assert len(claims) == 1
        assert "[1]" in claims[0]

    def test_used_citations_drops_unreferenced_sources(self) -> None:
        used = used_citations("Only the first source is referenced [1].", CITATIONS)
        assert [c.marker for c in used] == ["[1]"]

    def test_empty_answer_is_not_grounded(self) -> None:
        assert not validate_grounding("", CITATIONS).grounded
