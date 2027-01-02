# Preliminary Licensing Review (AFT-047)

| | |
| --- | --- |
| **Status** | Preliminary review complete; **AFT-047 remains open** |
| **Date** | 2026-12-12 |
| **Updated** | 2026-12-15: AFT-011 dependency boundary (sections 2, 3, 8a and 10). 2026-12-16: AFT-012 database dependencies (section 8b); AFT-013 local storage of publication text and embeddings (section 6). No licensing conclusion changed |
| **Scope** | Repository, Python and frontend dependencies, PyMuPDF usage, ATP 7-22.02 rights notices |
| **Decision** | The repository license (MIT) and PyMuPDF are **unchanged**. No public deployment until the blockers below are resolved |

> This is an engineering record, not legal advice, and it does not establish
> compliance. Items marked **Legal question** need qualified legal advice or
> vendor clarification.

Each item below is labeled as one of:

- **Verified:** an engineering finding checked directly in the repository or the installed environment on the date above.
- **Proposed:** an architectural change that has not been implemented or approved.
- **Legal question:** unresolved; needs legal or vendor input.

## 1. PyMuPDF and PyMuPDF4LLM licensing

**Verified:**
- `pymupdf` 2.2 is a direct **runtime** dependency in `backend/pyproject.toml` (`>=2.2,<2.3`). Its metadata says: "Dual Licensed - GNU AFFERO GPL 3.0 or Artifex Commercial License".
- PyMuPDF4LLM and the layout engine ship **inside** the `pymupdf` wheel. Their source headers (`pymupdf4llm/helpers/*.py`) state AGPL with commercial licensing from Artifex.
- The separate `pymupdf4llm` 2.2 and `pymupdf_layout` 2.2 packages are empty placeholders with **no license metadata**. License scanners report them as unknown.
- The project's own code is MIT (`LICENSE`). `backend/pyproject.toml` declares no `license` field.

**Legal question:** AGPL-3.0 applies to any distributed or network-served program that includes PyMuPDF (§13, network use). Artifex states that applications using PyMuPDF must be AGPL-licensed unless a commercial license is bought. How this applies to this project's planned architecture (section 3) is unresolved.

## 2. Indirect PDF-library imports

**Verified:**

| Module | Imports |
| --- | --- |
| `backend/src/backend/ingestion/pdf_extractor.py` | `pymupdf`, `pymupdf4llm` |
| `backend/src/backend/ingestion/metadata.py` | `pymupdf` |
| Tests: `conftest.py`, `test_pdf_extractor.py`, `test_pdf_extractor_integration.py` | `pymupdf`; `pymupdf4llm` in the extractor test |
| Notebooks `01a_pymupdf_basics`, `01b_pdf_extraction_exploration` | `pymupdf` |

- `backend/ingestion/__init__.py` imports `pdf_extractor` and `metadata` eagerly. As a result, `import backend.ingestion.schema` or `import backend.ingestion.contextual` loads **both** `pymupdf` and `pymupdf4llm`. This was checked with `sys.modules`.
- The JSON-only stages (cleaning, segmentation, chunking, contextualization) reuse helpers defined in PyMuPDF-importing modules:
  - from `pdf_extractor.py`: `parse_checkpoint_json`, `write_json_atomic`
  - from `metadata.py`: `document_to_dict`, `ProtectedPathError`, `SourceMismatchError`

So today, code that only reads processed JSON still loads AGPL code.

**Update, AFT-011 (verified 2026-12-15):**
- `pdf_extractor.py` and `metadata.py` no longer import PyMuPDF at module level. The libraries are imported only inside two helpers in `pdf_extractor.py`, each called only by a function that opens a PDF:
  - `pdf_libraries()` imports `pymupdf` and `pymupdf4llm`; it is called by `extract_pdf`.
  - `pymupdf_library()` imports `pymupdf` only; it is called by the source-PDF page-count check in `metadata.fingerprint_source`.

  Both raise `PDFDependencyError` when the `pdf` group is missing. `tests/conftest.py` imports `pymupdf` only inside the synthetic-PDF fixture.
- So `backend.ingestion`, `contextual`, `schema`, `backend.embeddings` and the experiment runner now import **without** loading either library. `tests/test_pdf_free_runtime.py` checks this in a fresh interpreter on every test run.
- The shared JSON helpers (`parse_checkpoint_json`, `write_json_atomic`, `document_to_dict`, …) still **live** in these two modules. They were not moved, because the lazy imports make that unnecessary for runtime separation.
- Verified in a separate environment built without the `pdf` group (`uv sync --no-default-groups --group embeddings`): `pymupdf`, `pymupdf4llm` and `fitz` were not installed, and the contextual checkpoint loaded and was embedded with the real model.

## 3. Separating offline ingestion from the production RAG runtime

**Verified:** the schema 2.5 contextual checkpoint (AFT-009) contains everything retrieval and citation need: chunk text, `embedding_text`, page labels, document metadata and provenance hashes. Nothing at query time needs to parse a PDF.

**Proposed** (not implemented; no existing story covers it):
1. Two distributions:
   - an **offline ingestion** package, containing extraction and the pipeline CLI, which declares PyMuPDF
   - a **runtime** package, containing the API and RAG code, with no PyMuPDF dependency
2. Move the shared schema, JSON I/O and metadata helpers into PyMuPDF-free modules, and remove the eager imports from `backend/ingestion/__init__.py`.
3. Add a CI guard that fails if importing the runtime puts `pymupdf` or `pymupdf4llm` in `sys.modules`. Build separate container images, and audit the runtime image's dependency list.
4. Possibly license the ingestion package AGPL-3.0-or-later and keep its exact source public. Never expose ingestion as a network service (for example, user PDF uploads) without meeting AGPL §13.

**Partly implemented in AFT-011 (engineering only):**
- **Step 2:** PyMuPDF imports are lazy, as described in the section 2 update. The eager imports in `backend/ingestion/__init__.py` remain, but no longer load PyMuPDF.
- **Packaging:** `pymupdf` moved from `[project].dependencies` to a `pdf` dependency group. It is a default group, so `uv sync` and the ingestion CLI work as before, and a runtime environment can leave it out.
- **Step 3:** the import guard exists as a test in the normal suite, not yet in CI. There is no CI workflow yet.
- **Not done:** separate distributions (step 1).

**Update, AFT-025 (verified 2026-12-31):**
- `backend/Dockerfile` builds an API image without the `pdf` and `dev` groups. In the built image, PyMuPDF and PyMuPDF4LLM are neither installed nor present as files, and importing the API loads neither. Ingestion still runs on the host; there is no ingestion image.
- The audit found 58 installed distributions. By their package metadata, none is under the GPL or AGPL. `psycopg` and `psycopg-binary` are LGPL-3.0-only (section 8b), and `tqdm` is MPL-2.0 AND MIT. The base image's Debian packages were not audited.
- The model weights are not in the image. They are downloaded into a local volume.
- The images are for local use and are not distributed by this project. Distributing them would raise the open questions in sections 6 and 8b.

This technical separation does **not** answer the legal question below, and it does not resolve any AGPL obligation.

**Legal question:** whether a separately packaged MIT runtime that consumes JSON produced by an AGPL tool is a separate work. Separate folders, private data files or offline execution do **not** settle this by themselves. If the answer is unfavorable, the options are an Artifex commercial license or another extractor (section 9).

## 4. ONNX models and vendored code

**Verified:**
- The `pymupdf` wheel bundles 10 ONNX models under `pymupdf/layout/resources/onnx/`, for example `layout_rf2.4.1.onnx` and `table_grid_model_v4.onnx`. No separate license or notice file for them was found.
- `pymupdf/layout/presidio/` contains vendored code, presumably from Microsoft Presidio, which is MIT upstream. No license or notice file was found in that folder.

**Legal questions:**
- Are the models covered by PyMuPDF's dual license, or by separate terms (including restrictions from training data)?
- What attribution does the vendored code require?

Both are to be confirmed with Artifex.

## 5. Pose Method copyright (chapter 7)

**Verified:**
- The Acknowledgements page of ATP 7-22.02 (PDF page 19, printed xvii) states: "The copyright owners listed here have granted permission to reproduce material from their works."
- It also states: "Running drills discussed in chapter 7 courtesy Dr. Nicholas Romanov and Severin Romanov, Pose Method, Inc. **Copyright © 2020 Pose Method Publishing, Inc.**"
- Photos are credited to the U.S. Army Center for Initial Military Training (Enterprise Media Center, Fort Eustis).
- Chapter 7 makes up 60 of the 414 segmented sections in the processed checkpoints.

## 6. Publication rights before public retrieval and image distribution

**Verified:** the publication is marked "DISTRIBUTION RESTRICTION: Approved for public release; distribution is unlimited." No PDF or processed artifact is tracked in Git or in its history. Only `.gitkeep` files exist under `data/`, and `.gitignore` covers `*.pdf`, `data/raw/*` and `data/processed/*`.

**Legal questions:**
- Distribution A is not a copyright waiver for third-party material. The permission was granted to the Army, not necessarily to downstream redistributors.
- Before any **public** retrieval, quotation or image distribution, decide whether the chapter 7 Pose Method content, and any other third-party content (section 7), may be stored, embedded, quoted or shown. If not, how should it be excluded or attributed?
- Images and figures are not served today. Serving them needs the same decision.
- Since AFT-013, the full chunk text and embeddings of ingested publications (including chapter 7) are stored in the **local development database** volume. They are not in Git and are not served. Storing them locally does not settle whether they may be stored, embedded or retrieved in a deployed or public system; no chapter or content class is excluded at ingestion.

**Requirement:** resolve these before public retrieval or image distribution (AFT-047).

## 7. Source Notes review (remaining)

**Verified:** the Acknowledgements page refers to Source Notes for "other sources of quotations and photographs". The segmented checkpoint has a `source-notes` region (one section). Its contents were **not** reviewed in the preliminary timebox.

**Open:** list every quotation and photograph source from the Source Notes, and add each to the rights decision in section 6.

## 8. Third-party notices and dependency license verification

**Verified:**
- **Python:** 122 installed distributions. Items needing review:
  - `certifi` and `fqdn`: MPL-2.0. MPL applies per file and is generally fine when files are unmodified. They come in through httpx, requests and jsonschema.
  - `isoduration` and `ptyprocess`: report `UNKNOWN` license metadata. Upstream they are believed to be ISC. They come in through Jupyter, so dev only.
  - `pymupdf4llm` and `pymupdf_layout`: no license metadata.
- **Frontend:**
  - Production dependencies are only `react`, `react-dom` and `scheduler`, all MIT.
  - Dev and build packages include `lightningcss` (12 platform packages, MPL-2.0) and one CC-BY-4.0 package. Neither is expected in the built bundle.
- **Repository metadata:**
  - The `LICENSE` holder line reads "Baboucarr", which appears incomplete.
  - `pyproject.toml` has no `license` field.
  - There is no third-party notices file.
  - These findings come from installed package metadata and lockfile fields only. Transitive license texts were not reviewed.

**Required before public deployment:**
- Third-party notices generated for the Python runtime and for the shipped frontend bundle.
- The unknown and missing license entries resolved.
- The `LICENSE` holder and `pyproject.toml` license metadata completed. This is a license-metadata change and needs explicit approval.
- The check repeated on every dependency upgrade.

### 8a. Embedding experiment dependencies and models (AFT-010, added 2026-12-13)

**Verified** (package metadata, lockfile and the model cards in the local
Hugging Face cache, at the pinned revisions):
- The ML packages are in a separate `embeddings` dependency group, not in
  the production `dependencies`. Since AFT-011 the same group also serves
  the production embedding service (`backend.embeddings`), so these packages
  and models will be part of a deployed runtime; the legal questions below
  apply to that deployment. PyTorch is the CPU-only wheel
  (`torch 2.15.0+cpu` from download.pytorch.org/whl/cpu): the same version
  as before, without the CUDA and Triton packages.
- `all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`: the
  model card front matter says `license: apache-2.0`. The snapshot has no
  LICENSE or NOTICE file.
- `bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`: the
  model card front matter says `license: mit`. The snapshot has no LICENSE
  file, so there is no copyright line to reproduce.
- Both models use safetensors weights and no custom code; they load with
  `trust_remote_code=False`.
- Direct libraries:

  | Package | Version | License metadata |
  | --- | --- | --- |
  | sentence-transformers | 6.3.0 | Apache-2.0, ships a `NOTICE.txt` |
  | torch | 2.15.0+cpu | Apache-2.0 and bundled permissive licenses (BSD-2/3, BSL-1.0, ISC, MIT, Zlib, LLVM exception) |
  | transformers | 5.27.1 | Apache 2.0 |
  | huggingface-hub | 2.7.0 | Apache-2.0 |
  | tokenizers | 0.23.3 | Apache classifier only; no license file installed |
  | safetensors | 0.8.0 | Apache classifier only |
  | numpy | 2.5.5 | BSD-3-Clause and others |

- Transitive packages needing attention: `tqdm` is MPL-2.0 AND MIT;
  `kernels` (Apache-2.0 metadata) installs no license file. The other added
  packages report BSD, MIT, ISC or Apache-2.0.

**Legal questions (not resolved here):**
- Whether the model-card license alone is enough to distribute or deploy
  the weights, given that neither snapshot contains a license file.
- The terms of the training data behind both models, which the model
  licenses do not settle.
- The Apache-2.0 `NOTICE` obligations (sentence-transformers) and the
  MPL-2.0 file obligations (tqdm) if these packages are ever shipped.

**Not changed:** the repository license and PyMuPDF. In AFT-011, `pymupdf`
moved from the production dependencies to the `pdf` dependency group, and the
ingestion and runtime imports were separated (see sections 2 and 3). No
package, model or version was added or changed.

### 8b. Database dependencies (AFT-012, added 2026-12-16)

**Verified** (installed package metadata and the image's own files):
- `psycopg` and `psycopg-binary` 3.3.10, in a separate `db` dependency group:
  `License-Expression: LGPL-3.0-only`, each with a `LICENSE.txt`. The binary
  wheel bundles shared libraries, among them libpq, OpenSSL (`libssl`,
  `libcrypto`), Kerberos, OpenLDAP and Cyrus SASL, each under its own license.
- The development database image `pgvector/pgvector:1.0.0-pg17-trixie`
  (pinned by digest) contains PostgreSQL 17.12 (PostgreSQL License), pgvector
  1.0.0 (PostgreSQL License text in the image's `/usr/share/doc/pgvector/LICENSE`)
  and Debian trixie
  packages under their own licenses. It is used for local development only
  and is not distributed by this project.

**Legal questions (not resolved here):**
- The LGPL-3.0 obligations (for example, allowing relinking or replacement of
  the library) if psycopg is ever shipped in an image or distribution, and the
  notices required for the libraries bundled in the binary wheel.
- Which database image and license notices a deployment would use.

**Not changed:** the repository license, PyMuPDF, and the embedding packages
and models.

## 9. Docling: an alternative to investigate

**Proposed investigation only (no decision):** Docling is a candidate PDF extractor that would avoid AGPL code. To evaluate it:
- confirm its license and its model or weight licenses at the version tested
- compare extraction quality on ATP 7-22.02 against the AFT-003–AFT-008 baselines: headings and hierarchy, tables, printed page labels, reading order, and damaged characters
- measure the effect on schema 2.0 provenance (page boxes, table-of-contents items)
- estimate migration cost

PyMuPDF is **not** being replaced now. The other options are an Artifex commercial license and the separation in section 3.

## 10. Public deployment blockers

| # | Blocker | Kind | Story |
| --- | --- | --- | --- |
| 1 | AGPL position for PyMuPDF and PyMuPDF4LLM in the deployed system; commercial license or accepted separation | Legal question | AFT-047 |
| 2 | Separate ingestion and runtime packaging, with a CI import guard | Engineering, partly done | AFT-011 did the `pdf` dependency group, lazy PyMuPDF imports, an import-guard test and a verified PDF-free environment. Separate distributions or images and the CI guard are still to be scheduled (tracked under AFT-047 until then) |
| 3 | Licensing of the ONNX models and the vendored `presidio` code | Legal / vendor question | AFT-047 |
| 4 | Pose Method chapter 7 rights for retrieval and quotation | Legal question | AFT-047 |
| 5 | Source Notes review and any further third-party rights | Open review | AFT-047 |
| 6 | Image and figure distribution rights | Legal question | AFT-047 |
| 7 | Third-party notices, unknown license metadata, `LICENSE` holder and `pyproject.toml` license field | Verification and metadata | AFT-047 |
| 8 | Records of which publication edition, source hash and dependency versions are deployed (supports AGPL source offers and attribution) | Engineering | AFT-048 |
| 9 | Input and output guardrails, and prompt-injection defenses, for a public retrieval service | Engineering (not licensing) | AFT-045, AFT-046 |

**Not blockers for local, offline development.** Ingestion, chunking and the AFT-010 and AFT-015 experiments can continue on local data.

## Not changed by this review

The repository license, dependencies, application code, schemas and data are unchanged. No PDF or processed data was added to the repository.
