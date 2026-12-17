"""Corpus loading: sample documents with ACL / version front matter.

Every sample document carries YAML front matter describing the metadata a real
enterprise connector would supply -- document id, title, owning tenant, ACL
groups and roles, sensitivity classification, version and last-modified stamp::

    ---
    doc_id: ARCH-001
    title: Lateral System Design Standard
    tenant_id: acme-engineering
    domain: architecture
    version: v3.1
    classification: internal
    allowed_groups: [eng-all, eng-structural]
    allowed_roles: [eng-lead, engineer]
    ---

Loading is a pure function of the files on disk, so the index is reproducible
and the ACL assertions in the test suite are checking real metadata rather than
fixtures invented in the test itself.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from nexus.errors import RetrievalError
from nexus.observability import get_logger
from nexus.rag.chunking import chunk_document
from nexus.schemas.rag import DocumentACL, DocumentChunk, DocumentMeta

log = get_logger(__name__)

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(?P<yaml>.*?)\n---\s*\n", re.DOTALL)


@dataclass
class LoadedDocument:
    """A parsed document: metadata, body and its chunks."""

    meta: DocumentMeta
    body: str
    chunks: list[DocumentChunk]


def _parse_front_matter(raw: str) -> tuple[dict[str, object], str]:
    """Split YAML front matter from the body.

    A deliberately small parser (scalars + inline ``[a, b]`` lists) rather than a
    YAML dependency: the schema is fixed and known, and a narrow parser cannot
    execute anything from a document file.
    """
    match = _FRONT_MATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, object] = {}
    for line in match.group("yaml").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if value.startswith("[") and value.endswith("]"):
            items = [v.strip().strip("'\"") for v in value[1:-1].split(",")]
            meta[key] = [v for v in items if v]
        else:
            meta[key] = value.strip("'\"")
    return meta, raw[match.end() :]


def _as_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value:
        return [value]
    return []


def load_document(path: Path) -> LoadedDocument:
    """Parse one Markdown document into metadata + chunks."""
    raw = path.read_text(encoding="utf-8")
    front, body = _parse_front_matter(raw)
    body = body.strip()

    doc_id = str(front.get("doc_id") or path.stem.upper())
    tenant_id = str(front.get("tenant_id") or "")
    if not tenant_id:
        # Fail closed: an unscoped document could be retrieved by any tenant,
        # so it is rejected rather than defaulted into one.
        raise RetrievalError(
            f"Document '{path.name}' is missing a tenant_id in its front matter; "
            "refusing to index an unscoped document",
            path=str(path),
        )

    classification = str(front.get("classification") or "internal")
    if classification not in {"public", "internal", "confidential", "restricted"}:
        classification = "internal"

    acl = DocumentACL(
        tenant_id=tenant_id,
        allowed_groups=_as_list(front.get("allowed_groups")),
        allowed_roles=_as_list(front.get("allowed_roles")),
        classification=classification,  # type: ignore[arg-type]
        owner=str(front.get("owner") or ""),
    )
    meta = DocumentMeta(
        doc_id=doc_id,
        title=str(front.get("title") or doc_id),
        source_system=str(front.get("source_system") or "sharepoint_mock"),
        source_path=str(front.get("source_path") or f"/sites/{tenant_id}/{path.name}"),
        domain=str(front.get("domain") or "general"),
        version=str(front.get("version") or "v1.0"),
        last_modified=str(front.get("last_modified") or ""),
        acl=acl,
        checksum=hashlib.sha256(body.encode("utf-8")).hexdigest()[:16],
    )
    return LoadedDocument(meta=meta, body=body, chunks=chunk_document(doc_id=doc_id, markdown=body))


def is_corpus_document(path: Path) -> bool:
    """Whether ``path`` is a corpus document rather than repo documentation.

    Files with no YAML front matter (such as the corpus ``README.md``) are not
    documents -- they are notes *about* the corpus, so they are skipped rather
    than rejected.
    """
    if path.name.lower() in {"readme.md", "index.md", "_index.md"}:
        return False
    try:
        head = path.read_text(encoding="utf-8")[:4096]
    except OSError:
        return False
    return bool(_FRONT_MATTER_RE.match(head))


def load_corpus(directory: str | Path) -> list[LoadedDocument]:
    """Load every front-matter-bearing ``*.md`` document in ``directory``.

    Iteration is sorted so indexing order -- and therefore every score tie-break
    downstream -- is reproducible.
    """
    root = Path(directory)
    if not root.exists():
        raise RetrievalError(f"Sample corpus directory not found: {root}", path=str(root))

    documents: list[LoadedDocument] = []
    for path in sorted(root.glob("*.md")):
        if not is_corpus_document(path):
            log.debug("corpus.skipped", path=str(path), reason="no front matter")
            continue
        try:
            documents.append(load_document(path))
        except RetrievalError:
            raise
        except Exception as exc:
            log.error("corpus.load_failed", path=str(path), error=str(exc))
    log.info(
        "corpus.loaded",
        documents=len(documents),
        chunks=sum(len(d.chunks) for d in documents),
        directory=str(root),
    )
    return documents


def corpus_stats(documents: list[LoadedDocument]) -> dict[str, object]:
    """Summary used by the CLI, the ingest endpoint and the portfolio brief."""
    by_tenant: dict[str, int] = {}
    by_domain: dict[str, int] = {}
    by_classification: dict[str, int] = {}
    for doc in documents:
        by_tenant[doc.meta.acl.tenant_id] = by_tenant.get(doc.meta.acl.tenant_id, 0) + 1
        by_domain[doc.meta.domain] = by_domain.get(doc.meta.domain, 0) + 1
        label = doc.meta.acl.classification
        by_classification[label] = by_classification.get(label, 0) + 1
    return {
        "documents": len(documents),
        "chunks": sum(len(d.chunks) for d in documents),
        "by_tenant": by_tenant,
        "by_domain": by_domain,
        "by_classification": by_classification,
        "versions": {d.meta.doc_id: d.meta.version for d in documents},
    }
