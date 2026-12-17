# Sample document corpus

These ten Markdown documents are **synthetic**. They were written for this build
to exercise hybrid retrieval, ACL enforcement and citation grounding; they are
not reproductions of any real standard, code or client document, and the
identifiers, rates and timelines in them are invented.

Each file carries YAML front matter describing the metadata a real Microsoft 365
/ SharePoint connector would supply:

| Field | Meaning |
| --- | --- |
| `doc_id` | stable document identifier used in citations |
| `tenant_id` | owning tenant — hard isolation boundary |
| `domain` | `architecture` / `engineering` / `permitting` / `sop` |
| `version` | version string reported by the source system |
| `classification` | `public` / `internal` / `confidential` / `restricted` |
| `allowed_groups` | ACL groups permitted to read the document |
| `allowed_roles` | roles permitted to read the document |
| `source_system` / `source_path` | provenance for the citation trail |

## Why the ACLs are deliberately uneven

The permission matrix is designed so isolation is *demonstrable*, not merely
claimed:

- `ENG-014` (confidential, `eng-structural` only) is invisible to the external
  contractor principal, so the same question returns a smaller evidence set for
  that caller.
- `ENG-030` (restricted, `eng-leadership` only) is invisible to every principal
  except the engineering lead and the admin — it is the control case for "an
  internal rate card must never leak into an answer".
- `SOP-014` requires the `sop-authors` or `eng-leadership` group.
- Every `globex-construction` document is invisible to every `acme-engineering`
  principal regardless of role, which is the cross-tenant isolation test.

| Document | Tenant | Domain | Class | Groups |
| --- | --- | --- | --- | --- |
| ARCH-001 | acme-engineering | architecture | internal | eng-all, eng-structural |
| ARCH-002 | acme-engineering | architecture | internal | eng-all |
| ENG-014 | acme-engineering | engineering | confidential | eng-structural |
| ENG-021 | acme-engineering | engineering | internal | eng-all, eng-structural |
| ENG-030 | acme-engineering | engineering | restricted | eng-leadership |
| SOP-014 | acme-engineering | sop | internal | sop-authors, eng-leadership |
| SOP-022 | acme-engineering | sop | internal | eng-all, sop-authors |
| PERM-101 | globex-construction | permitting | internal | gx-permitting |
| PERM-115 | globex-construction | permitting | internal | gx-permitting, gx-field |
| SOP-GX-007 | globex-construction | sop | internal | gx-field |
