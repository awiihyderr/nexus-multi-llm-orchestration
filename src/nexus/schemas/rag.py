"""Retrieval contracts: documents, ACLs, chunks, hits and citations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentACL(BaseModel):
    """Permission metadata carried alongside every document.

    Mirrors the shape SharePoint/Graph exposes (``roleAssignments`` +
    sensitivity labels) so the mock connector and a real one are interchangeable.
    Enforcement happens *pre-retrieval*: unauthorised chunks never enter the
    candidate set, so they can never leak through a citation or a summary.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    allowed_groups: list[str] = Field(default_factory=list)
    allowed_roles: list[str] = Field(default_factory=list)
    classification: Literal["public", "internal", "confidential", "restricted"] = "internal"
    owner: str = ""

    def permits(self, *, tenant_id: str, role: str, groups: list[str]) -> bool:
        """Deny-by-default ACL evaluation."""
        if tenant_id != self.tenant_id:
            return False
        if self.allowed_roles and role not in self.allowed_roles and "*" not in self.allowed_roles:
            return False
        if self.allowed_groups:
            # A document that names groups is readable only by their members.
            return any(g in self.allowed_groups for g in groups) or "*" in groups
        return True


class DocumentMeta(BaseModel):
    """A versioned source document in the corpus."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    source_system: str = Field(
        default="sharepoint_mock", description="Originating connector, e.g. 'sharepoint_mock'."
    )
    source_path: str = ""
    domain: str = Field(default="general", description="architecture|engineering|permitting|sop")
    version: str = Field(default="v1.0", description="Document version as reported by the source.")
    last_modified: str = ""
    acl: DocumentACL
    checksum: str = ""


class DocumentChunk(BaseModel):
    """An indexed, retrievable slice of a document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    section: str = Field(default="", description="Heading path, e.g. 'Section 4.2 - Setbacks'.")
    ordinal: int = 0
    text: str
    token_estimate: int = 0


class RetrievalHit(BaseModel):
    """One scored chunk, with the per-retriever scores that produced the rank."""

    chunk: DocumentChunk
    document: DocumentMeta
    fused_score: float
    dense_score: float = 0.0
    lexical_score: float = 0.0
    dense_rank: int | None = None
    lexical_rank: int | None = None
    retrievers: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Everything the retriever learned about one query -- including what it blocked."""

    query: str
    hits: list[RetrievalHit] = Field(default_factory=list)
    total_candidates: int = 0
    acl_filtered_count: int = Field(
        default=0, description="Chunks excluded by tenant/role/group ACL evaluation."
    )
    dense_weight: float = 0.5
    latency_ms: float = 0.0

    def citations(self) -> list["Citation"]:
        """Project hits into citation records (stable ordering = rank order)."""
        return [
            Citation(
                marker=f"[{i + 1}]",
                doc_id=h.document.doc_id,
                title=h.document.title,
                chunk_id=h.chunk.chunk_id,
                section=h.chunk.section,
                version=h.document.version,
                source_system=h.document.source_system,
                excerpt=h.chunk.text[:280].strip(),
                score=round(h.fused_score, 6),
            )
            for i, h in enumerate(self.hits)
        ]


class Citation(BaseModel):
    """A grounded reference attached to an answer.

    Carries document identity *and* version so an answer remains auditable even
    after the source document is revised.
    """

    model_config = ConfigDict(frozen=True)

    marker: str = Field(description="In-text marker, e.g. '[1]'.")
    doc_id: str
    title: str
    chunk_id: str
    section: str = ""
    version: str = ""
    source_system: str = ""
    excerpt: str = ""
    score: float = 0.0


class GroundingReport(BaseModel):
    """Output of the citation-grounding validator."""

    grounded: bool
    citation_count: int = 0
    cited_markers: list[str] = Field(default_factory=list)
    uncited_claims: list[str] = Field(default_factory=list)
    coverage: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Fraction of claim sentences carrying a citation."
    )
    faithfulness: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Lexical overlap between cited excerpts and the answer's claims.",
    )
    notes: str = ""
