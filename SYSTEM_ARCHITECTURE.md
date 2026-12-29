# UCCI HR Policy RAG Assistant — System Architecture & Technical Submission

Comprehensive technical documentation of the **UCCI Mini HR Policy RAG Assistant** (`mini-rag-chatbot`), addressing the three evaluation requirements:

1. **Project Architecture** — Overall system design, core components, hybrid RAG pipeline, database schema, REST API surface, integrations (Web SPA, MS Teams Bot, Email), deployment topology, and operational constraints.
2. **LLM & AI Model Details** — Exact model names, roles, rotation/failover strategy, prompt engineering, grounding constraints, and how local embeddings and optional reranking integrate with Google Gemini.
3. **Tool Demonstration & Testing** — Ready-to-run evaluation plan covering both the **React Web Portal** and **Microsoft Teams Bot**, representative test scenarios, automated test suites, and empirical Information Retrieval (IR) benchmark metrics.

---

## 1. Architectural Overview

The platform is a **role-based, policy-grounded Retrieval-Augmented Generation (RAG) HR assistant** that enables employees to ask natural-language questions over official company HR policy PDFs and receive concise, strictly grounded answers with exact document names, versions, and page citations. Unanswerable questions trigger explicit abstention and a one-click **Ask HR** ticket escalation workflow; resolved tickets can be promoted into a reusable, access-controlled **HR-Approved Knowledge Base**.

> [!NOTE]
> **Key Design Principle:** No LLMs or embedding models are trained or fine-tuned. All document embeddings run **100% locally offline** via `all-MiniLM-L6-v2` (company policy PDFs are never sent to external embedding APIs). Generative synthesis and conversational query rewriting run behind a rotating **Google Gemini** (`google-genai` SDK) model pool with zero-delay failover and an extractive policy fallback for continuous availability. Continuous improvement happens through **PDF versioning** and **HR-approved reusable knowledge** stored in ChromaDB.

### Technology Stack

| Layer | Technology | Role |
|---|---|---|
| **Web Frontend SPA** | React 19.2, Vite 8.1, Axios, Custom CSS | Role-aware portal (Employee & HR Admin views) with Error Boundary |
| **Inline PDF Viewer** | PDF.js 3.11.174 (CDN) + `PdfHighlightViewer.jsx` | Client-side PDF rendering with zoom, page jump, and evidence-sentence highlighting |
| **MS Teams Adapter** | Python, `botbuilder-core` 4.16.2, `botbuilder-integration-aiohttp` | Conversational bot bridge (`/api/messages` on port `3978`) with Hero Cards & PDF uploads |
| **Backend API** | Python 3.11, FastAPI, Uvicorn, Pydantic | REST API (23 routes across 22 unique handlers), CORS, Bearer JWT dependency injection |
| **Relational DB** | SQLite3 (local default) / PostgreSQL (`psycopg2` pool) | Dual-mode persistence (`db_utils.py`) for users, document registry, tickets, and HR knowledge |
| **Vector Database** | ChromaDB (`PersistentClient` local / `HttpClient` remote) | Dual collections: `pdf_data` and `approved_hr_knowledge` |
| **PDF & Chunking** | LangChain `PyPDFLoader` (`pypdf`), `RecursiveCharacterTextSplitter` | Page-preserving extraction and `chunk_size=700`, `chunk_overlap=120` splitting |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | 384-dimensional local dense vector embeddings (offline, single-threaded CPU) |
| **Sparse Search & NLP** | Custom Okapi BM25 + NLTK `PorterStemmer` + HR Synonyms | Exact acronym/code matching (`EL`, `CL`, `SL`, `WFH`, `FWA`, `GSTN`, `PIP`, `HOD`) |
| **Fusion & Reranking** | Reciprocal Rank Fusion (`k=60`) + Domain Ensemble / optional Cross-Encoder | Hybrid rank merging, precision reordering, and forward/reverse subject-alignment gating |
| **LLM Integration** | `google-genai` SDK (Google Gemini Flash / Flash-Lite pool) | Follow-up query rewriting and strictly grounded answer generation |
| **File Storage** | Local disk / Persistent Volume / S3-compatible (`boto3`) | Unified abstraction (`storage_service.py`) supporting AWS S3, Cloudflare R2, or Supabase Storage |
| **Auth & Security** | PyJWT (`HS256`), `bcrypt` | Salted bcrypt password hashing, 24-hour Bearer JWTs, Employee/HR RBAC |
| **Notifications** | Brevo HTTPS API, Resend HTTPS API, SMTP (`smtplib`) | Non-blocking email alerts with cloud HTTPS priority and dev log-only mode |
| **Containerization** | Docker (`python:3.11-slim`), `Procfile` (Railway) | Pre-downloaded embedding weights at image build, single-threaded BLAS/PyTorch tuning |

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    Emp["Employee / End User"]
    HR["HR Administrator"]

    subgraph Clients["Client Layer"]
        Web["React 19 + Vite SPA\n(frontend/src/App.jsx)"]
        PdfView["PdfHighlightViewer.jsx\n(PDF.js 3.11.174)"]
        Teams["MS Teams Bot Adapter\n(teams_bot/app.py + bot.py :3978)"]
        Web --> PdfView
    end

    subgraph Backend["FastAPI Backend (backend/main.py)"]
        API["REST Endpoints (23 routes)\nCORS + Pydantic Schemas"]
        Auth["auth.py\n(PyJWT HS256 + bcrypt RBAC)"]
        Cache["In-Memory Caches\n(TTL Query Cache + Embedding Cache\n+ User Chat History)"]

        subgraph Ingestion["Ingestion & Lifecycle"]
            Loader["PyPDFLoader\n(page-indexed text)"]
            Splitter["RecursiveCharacterTextSplitter\n(size=700, overlap=120)"]
            DocReg["document_registry.py\n(Versioning & Soft Deactivation)"]
        end

        subgraph RAG["Hybrid Retrieval Engine (hybrid_retrieval.py)"]
            RW["Query Rewriter\n(is_followup_question + Gemini)"]
            Dense["In-Memory Matrix / ChromaDB\nDense Vector Search"]
            BM25["Okapi BM25 Index\n(PorterStemmer + HR Synonyms)"]
            RRF["Deduplication + RRF (k=60)"]
            Rerank["Domain Ensemble Reranker\n(optional Cross-Encoder)"]
            Gate["Subject Alignment Gate\n& Visibility Filter"]
        end

        subgraph Gen["Answer Synthesis & Safety"]
            Prompt["13-Rule Grounded Generator\n(Gemini Pool + Key Rotation)"]
            Fallback["Extractive Policy Fallback\n(Zero-Downtime Guarantee)"]
            Cite["Citation Filter & Multi-Factor\nConfidence Scorer"]
        end

        subgraph Workflow["Ticketing, Knowledge & Email"]
            ReqSvc["hr_requests.py\n(Ask HR Escalation)"]
            KBSvc["hr_knowledge.py\n(Approved Reusable Knowledge)"]
            MailSvc["email_service.py\n(Brevo / Resend / SMTP)"]
        end

        subgraph Infra["Storage & DB Abstraction"]
            DBUtils["db_utils.py\n(SQLite / PostgreSQL Pool)"]
            StoreSvc["storage_service.py\n(Local / Volume / S3-R2)"]
        end
    end

    subgraph Data["Persistence Layer"]
        RelDB[("SQLite (4 DB files)\nor Cloud PostgreSQL\nusers | documents | hr_requests | hr_knowledge")]
        VecDB[("ChromaDB\n(Local Persistent / Remote HTTP)\npdf_data | approved_hr_knowledge")]
        ObjStore[("PDF Storage\nLocal / Railway Volume / S3")]
    end

    subgraph External["External Services"]
        Gemini["Google Gemini API\n(Flash-Lite & Flash Pool)"]
        EmailAPI["Brevo / Resend HTTPS API\nor Gmail SMTP"]
        LocalEmb["Local SentenceTransformer\nall-MiniLM-L6-v2 (384-d)"]
    end

    Emp --> Web
    Emp --> Teams
    HR --> Web
    HR --> Teams

    Web -->|"HTTPS REST + Bearer JWT"| API
    Teams -->|"HTTPS REST + Bearer JWT"| API
    API --> Auth
    API <--> Cache

    API --> Loader --> Splitter --> LocalEmb --> VecDB
    API --> DocReg --> DBUtils
    API --> StoreSvc --> ObjStore

    API --> RW
    RW -.->|"Follow-ups only"| Gemini
    RW --> LocalEmb
    RW --> Dense & BM25
    Dense <--> VecDB
    BM25 <--> VecDB
    Dense & BM25 --> RRF --> Rerank --> Gate

    Gate --> Prompt
    Prompt -->|"HTTPS"| Gemini
    Prompt -.->|"On API failure/timeout"| Fallback
    Prompt --> Cite
    Fallback --> Cite

    API --> ReqSvc --> DBUtils
    API --> KBSvc --> DBUtils
    KBSvc --> LocalEmb
    ReqSvc --> MailSvc -->|"HTTPS / TLS"| EmailAPI
    DBUtils --> RelDB
```

Key entrypoints:
- Backend API: [main.py](backend/main.py) (1,898 lines)
- Hybrid RAG Engine: [hybrid_retrieval.py](backend/hybrid_retrieval.py) (1,033 lines)
- Web Frontend: [App.jsx](frontend/src/App.jsx) (1,899 lines), [PdfHighlightViewer.jsx](frontend/src/PdfHighlightViewer.jsx) (456 lines)
- MS Teams Bot: [app.py](teams_bot/app.py) (87 lines), [bot.py](teams_bot/bot.py) (1,262 lines)

---

## 3. End-to-End Workflows

### 3.1 Policy Query & Grounded RAG Workflow (`POST /chat`)

Every employee question executes within a **sub-3-second latency target** (with background cache pre-warming on startup, fast-path rewriting skip for standalone queries, parallel dense queries, and a bounded LLM deadline):

```mermaid
sequenceDiagram
    autonumber
    actor User as Employee / HR (Web or Teams)
    participant API as FastAPI (/chat)
    participant Mem as Cache & Chat History
    participant RW as Query Rewriter
    participant Ret as hybrid_retrieval.py
    participant DB as ChromaDB / In-Memory Cache
    participant LLM as Gemini Pool (or Fallback)

    User->>API: POST /chat { question } + Bearer JWT
    API->>Mem: Check is_followup_question(question)
    alt Standalone & TTL Cache Hit
        Mem-->>API: Cached response (< 5ms)
        API-->>User: Grounded answer + citations
    else Cache Miss
        opt Follow-up question with history
            API->>RW: rewrite_query() (max 1.1s budget, temp=0.0)
            RW->>LLM: Resolve pronouns / ellipses into standalone query
            LLM-->>RW: Rewritten search_query
        end
        API->>Mem: compute_or_get_query_embedding(search_query) (384-d)
        API->>Ret: retrieve_hybrid_candidates(top_k=5)
        par Parallel Dense Vector Search (ThreadPoolExecutor)
            Ret->>DB: Dense search pdf_data (active)
            Ret->>DB: Dense search approved_hr_knowledge (approved + visible)
        end
        Ret->>Ret: Okapi BM25 search (PorterStemmer + HR synonyms)
        Ret->>Ret: Deduplicate + RRF (k=60) + Rerank + Subject Alignment Gate
        Ret-->>API: policy_candidates (priority 1) + knowledge_candidates (priority 2)

        alt 0 surviving candidates
            API-->>User: status="insufficient_context", confidence=0.0
        else Valid evidence context built
            API->>LLM: generate_answer() (13 grounding rules, temp=0.1)
            alt LLM unavailable / budget exceeded
                API->>API: build_extractive_fallback_answer() (verbatim top chunk)
            else LLM returned refusal phrase
                API-->>User: status="insufficient_context", confidence=0.0
            else Conflicting official policies detected
                API-->>User: status="conflicting_policy", confidence=0.85
            else Grounded answer
                API->>API: filter_supporting_citations() + calculate_confidence_score()
                API->>Mem: Append to user history (max 10 turns) + TTL cache
                API-->>User: status="answered", confidence (0.80–0.96), citations[]
            end
        end
    end
```

### 3.2 Document Upload, Versioning & Cascading Review (`POST /upload`)

```mermaid
flowchart LR
    A["HR Uploads PDF\n(Web Portal or Teams Bot)"] --> B["Mint doc_id\n& Resolve Version"]
    B --> C{"Existing active\ndocument with same name\nor replaces_document_id?"}
    C -->|Yes| D["Increment version (v+1)\nSoft-deactivate old doc\n& sync ChromaDB status='inactive'"]
    D --> E["Cascade: linked HR knowledge\nmarked 'pending_review'"]
    C -->|No| F["Set version = 1"]
    E --> G["Save PDF via storage_service\n(Local / Volume / S3)"]
    F --> G
    G --> H["PyPDFLoader + Splitter\n(700 chars / 120 overlap)"]
    H --> I["Embed new chunks ONLY\n(all-MiniLM-L6-v2)"]
    I --> J["Index into ChromaDB pdf_data\n& Register in document_registry"]
    J --> K["Invalidate Policy & Query Caches"]
```

### 3.3 "Ask HR" Ticket Escalation & Reusable Knowledge Promotion

```mermaid
sequenceDiagram
    autonumber
    actor Emp as Employee
    participant UI as Web Portal / Teams Bot
    participant API as FastAPI Backend
    participant DB as hr_requests & hr_knowledge
    participant Vec as ChromaDB (approved_hr_knowledge)
    participant Mail as email_service.py
    actor HR as HR Admin

    Emp->>UI: Asks unmentioned benefit/policy question
    UI->>API: POST /chat
    API-->>UI: insufficient_context (0.0% confidence)
    Emp->>UI: Clicks "Ask HR" / "Raise HR Ticket"
    UI->>API: POST /hr-requests (question, search_query, context, sources)
    API->>DB: INSERT ticket (sequential ID: 1, 2, 3..., status='Pending')
    API->>Mail: notify_hr_new_request() (non-blocking)
    Mail-->>HR: Email alert (Brevo / Resend / SMTP)

    HR->>UI: Opens Request Queue & reviews ticket
    HR->>UI: Submits answer + visibility option
    UI->>API: POST /hr-requests/{id}/respond
    API->>DB: UPDATE status='Resolved'
    opt save_as_knowledge = true
        Note over API,Vec: Types: general_policy | general_hr_information | employee_specific
        API->>DB: INSERT hr_knowledge item
        API->>Vec: Embed "Question + Answer" & index with metadata visibility
        API->>API: Invalidate knowledge & TTL query caches
    end
    API->>Mail: notify_employee_request_resolved() (non-blocking)
    Mail-->>Emp: Email alert with official HR response
```

---

## 4. Core Subsystems Deep Dive

### 4.1 LLM & AI Model Details

> [!IMPORTANT]
> This section directly answers the evaluation request for **LLM Details** — model names, roles, integration mechanism, privacy boundaries, and failover behavior.

| Model Name | Category | Execution | Exact Role in System | Configuration / Parameters |
|---|---|---|---|---|
| `gemini-3.5-flash-lite` | Cloud LLM (Google Gemini) | Google AI API (`google-genai`) | **Primary Tier (Rotated):** Fast conversational query rewriting & grounded answer synthesis | Default `GEMINI_MODEL`; round-robin pool with `3.1-flash-lite`; `http timeout=10s`, `attempts=1` |
| `gemini-3.1-flash-lite` | Cloud LLM (Google Gemini) | Google AI API (`google-genai`) | **Primary Tier (Rotated):** Load-balances latency & API quota alongside `3.5-flash-lite` | `FAST_LITE_MODELS` rotation pool |
| `gemini-3.6-flash` | Cloud LLM (Google Gemini) | Google AI API (`google-genai`) | **Fallback Tier 1:** Instant failover on HTTP `429` (rate limit), `503`, or `504` timeout | `thinking_budget=0` applied to eliminate reasoning latency |
| `gemini-3.5-flash` | Cloud LLM (Google Gemini) | Google AI API (`google-genai`) | **Fallback Tier 2:** Secondary backup model if primary & Tier 1 fail | `thinking_budget=0` applied |
| `all-MiniLM-L6-v2` | Dense Embedding Model (`SentenceTransformers`) | **100% Local Offline CPU** | Converts PDF chunks, HR knowledge Q&As, and queries into **384-d vectors** for similarity search | ~90 MB; `local_files_only=True` (fallback download); pre-cached in Docker image; `TORCH_NUM_THREADS=1` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` *(optional)* | Cross-Encoder Reranker | **Local Offline CPU** (disabled by default) | Optional neural pairwise reranking of RRF-fused candidates | Controlled via `USE_CROSS_ENCODER=true`; defaults to `false` to preserve RAM & ~1 ms latency via Domain Ensemble |

#### Deprecated Model Guardrail
In [main.py](backend/main.py#L211-L219), if `GEMINI_MODEL` is set to deprecated Google model IDs (`gemini-2.5-flash`, `gemini-2.0-flash`, `gemini-1.5-flash`), the backend automatically overrides it to `gemini-3.5-flash-lite` to prevent HTTP `404` failures.

#### Multi-Key & Multi-Model Rotation
- `GEMINI_API_KEY` supports **comma-separated API keys**; `get_next_gemini_client()` round-robins across initialized `genai.Client` instances under a `threading.Lock` to multiply rate-limit headroom.
- `get_rotated_model_list()` rotates across `FAST_LITE_MODELS` first (keeping consistent sub-1 s generation) and appends `FALLBACK_MODELS` strictly as fallbacks.
- On `429`, `503`, or `504`, the loop performs **zero-delay failover** to the next model's quota bucket rather than sleeping.

#### Exact LLM Roles & Generation Config
1. **Conversational Query Rewriting (`rewrite_query`)**
   - Bypassed completely on standalone questions using `is_followup_question()` (checks word count, explicit policy keywords, pronouns like `it/that/this/they`, and follow-up openers).
   - When invoked: `temperature=0.0`, `max_output_tokens=60`, `thinking_budget=0` (for non-lite models), strict **1.1 s deadline**, last 10 turns of user-isolated history.
   - Resolves ellipses/pronouns, normalizes HR acronyms (`EL`, `WFH`, `FWA`, `PIP`, `SL`, `CL`), and explicitly strips prior topic keywords when a new topic begins.
2. **Grounded Answer Synthesis (`generate_answer`)**
   - Invoked with `temperature=0.1`, `max_output_tokens=180`, `thinking_budget=0` (for non-lite models), dynamic budget (`max(1.0, 2.6 - elapsed_so_far)` seconds).
   - Prompt enforces **13 strict constraints**: official policy priority over HR knowledge, direct <90-word responses, zero extrapolation/invention, mandatory abstention wording for unmentioned benefits or procedures, explicit probation/carry-forward/separation rules, complementary-system vs. true-conflict handling, and page citation requirement.
3. **Zero-Downtime Extractive Fallback (`build_extractive_fallback_answer`)**
   - If all Gemini API calls fail or time out, the system returns the verbatim top-ranked verified policy chunk (or HR-approved entry) with its exact document name and page number — maintaining **100% uptime with zero hallucination**.

#### Embedding Model vs. LLM Distinction
- **`all-MiniLM-L6-v2` (Local):** Mathematical encoding into 384-d vectors for retrieval. Runs completely offline on CPU — sensitive HR PDFs never leave the server for indexing.
- **Google Gemini (Cloud):** Natural-language reasoning over *only the top retrieved text snippets* (never the entire policy library) to rewrite follow-up questions and write grounded answers.

---

### 4.2 Advanced Hybrid Retrieval & Reranking (`backend/hybrid_retrieval.py`)

HR policy questions combine semantic intent (*"working from hometown"*) with exact codes/numbers (*"GSTN 27AAACU3728L1Z2"*, *"15 Mbps"*, *"EL"*). Pure vector search misses acronyms, while pure keyword search misses paraphrases. Our retrieval pipeline solves both:

1. **Startup Pre-Warming & In-Memory Vector Matrices**: A background daemon thread (`CachePrewarmer`) warms up `SentenceTransformer`, fetches active `pdf_data` and approved `approved_hr_knowledge` embeddings from ChromaDB, L2-normalizes them into NumPy matrices, and builds the BM25 index. Subsequent dense searches execute via `np.dot` in parallel (`ThreadPoolExecutor(max_workers=2)`), cutting remote ChromaDB round-trips to zero during steady-state queries (with automatic fallback to `col.query()` if matrices aren't populated).
2. **Okapi BM25 Index (`k1=1.5`, `b=0.75`)**: Stopword-filtered (`HR_STOPWORDS`), stemmed via NLTK `PorterStemmer` (with a pure-Python suffix fallback), and expanded using `HR_TERM_SYNONYMS` (original tokens weight `1.0`, expanded synonyms weight `0.6`). Minimum relevance score `RAG_MIN_RELEVANCE_SCORE` (default `0.40` in `.env.example`, fallback `1.50` inside `hybrid_retrieval.py` when unset).
3. **Deduplication & Reciprocal Rank Fusion (`k=60`)**: MD5-keyed deduplication prevents duplicate uploaded chunks from crowding the context window. Dense and BM25 rankings merge via:

$$\text{RRF Score}(d) = \sum_{m \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \text{Rank}_m(d)}$$

4. **Domain Ensemble Reranker**: When `USE_CROSS_ENCODER=false` (default), reorders fused candidates using:

$$\text{Rerank Score} = 3.0 \cdot N_{\text{exact}} + 2.0 \cdot N_{\text{stem}} + 1.5 \cdot N_{\text{syn}} + 3.0 \cdot N_{\text{bigram}} + 50.0 \cdot \text{RRF} + 10.0 \cdot \text{Sim}$$

5. **Bidirectional Subject Alignment Gate (`check_subject_alignment`)**:
   - **Forward check:** If a query targets a distinctive subject (`gym`, `meal`, `stock`, `esop`, `electricity`, `car`, `increment`, `bonus`, `maternity`, `paternity`, `marriage`, `bereavement`, `bandwidth`, `pet`, `gstn`, etc.), any chunk lacking that subject's terms is dropped immediately.
   - **Reverse check:** Prevents cross-contamination from specialty topics (`gym`, `pet`, `submarine`, `bereavement`) into unrelated queries unless the chunk shares ≥ 2 substantive query tokens.
6. **Knowledge Visibility Isolation (`is_knowledge_item_visible_to_user`)**:
   - `general_policy`, `general_hr_information`, `benefit_policy` → visible to **all** employees.
   - `employee_specific` → visible **only** to the employee who submitted the originating ticket (checked via `target_employee_id` / `target_employee_username`, with cached fallback lookup to `hr_requests`).
7. **Policy Priority Enforcement**: Active official policy PDF chunks are always placed ahead of HR-approved knowledge entries in the prompt context.

---

### 4.3 Citation Filtering, Abstention & Confidence Scoring

- **Refusal Detection (`_gemini_says_no_answer`)**: Scans the generated answer against 25 explicit abstention phrases (e.g., `"not found in the provided context"`, `"couldn't find a policy"`, `"does not specify"`). Refusals return `status="insufficient_context"` with `confidence_score=0.0` and empty `sources[]`.
- **Conflict Detection**: Flags mutually exclusive active policies as `status="conflicting_policy"` with `confidence_score=0.85`.
- **Post-Generation Citation Alignment (`filter_supporting_citations`)**: Compares the generated answer against each candidate chunk and retains only chunks sharing ≥ 3 substantive tokens, matching numbers with ≥ 1 token overlap, or high similarity (≥ 0.60 with ≥ 2 token overlap) — preventing irrelevant chunks from appearing as source chips.
- **Calibrated Confidence Score (`calculate_confidence_score`)**:
  - `insufficient_context` → strictly `0.0`
  - `answered` → `clamp(0.80, 0.96, raw + 0.15)` where:

$$\text{raw} = 0.50 \cdot \text{Sim}_{\max} + 0.35 \cdot \text{QuerySupport} + 0.05 \cdot \min(N_{\text{citations}}, 3)$$

---

### 4.4 Frontend Web Portal (`frontend/src/`)

A single-page React 19 application styled with custom CSS (`App.css`) featuring a React `ErrorBoundary`, session persistence, role-based sidebar navigation, recent inquiry history, and inline PDF evidence viewing.

| Tab ID | Label | Role | Primary Responsibility |
|---|---|---|---|
| `chat` | Policy Assistant | All | Multi-turn chat UI, status badges, confidence meter, clickable source chips, one-click **Ask HR** escalation, conversation reset |
| `documents` | Documents | HR Admin | Upload/replace policy PDFs, view version/chunk counts, soft-deactivate or re-activate, download PDFs |
| `queue` | Request Queue | HR Admin | View pending/resolved tickets, submit official responses, choose knowledge visibility (`general_policy`, `general_hr_information`, `employee_specific`, or resolve-only) |
| `knowledge` | Knowledge Base | HR Admin | Inspect HR-approved Q&A items, monitor `pending_review` items after PDF updates, activate/deactivate entries |
| `requests` | My HR Requests | Employee | Track submitted tickets, statuses, and official HR responses |
| `policies` | Active Policies | Employee | Browse and open/download active official HR policy PDFs |

**Inline Evidence Viewer (`PdfHighlightViewer.jsx`)**:
- Dynamically loads PDF.js 3.11.174, fetches the authenticated PDF via `GET /documents/{id}/download?token=...&inline=true`, jumps straight to the cited page, renders at `devicePixelRatio` resolution with zoom controls (`75%`–`200%`), computes bigram and substantive-word bounding boxes from `page.getTextContent()`, draws yellow evidence highlight overlays, and auto-scrolls to the highlighted clause.

---

### 4.5 Microsoft Teams Bot Integration (`teams_bot/`)

An asynchronous `aiohttp` + Microsoft Bot Framework adapter (`app.py`, `bot.py`) exposing `POST /api/messages` and `GET /` on port `3978` (with 50 MB upload limit for PDF attachments):
- **Role-Aware Interactive Cards:** Hero Card menus for **Employee Portal** and **HR Admin Dashboard**, with seamless role switching and automatic JWT refresh on HTTP `401`.
- **Full Feature Parity:** Grounded Q&A with ASCII confidence bar and citations, conversation history tracking (`history`), topic reset (`new topic`), ticket creation (`raise ticket`), `my tickets`, `pending tickets`, granular ticket response (`respond REQ_ID | Answer`) with 4-way visibility buttons, Knowledge Base management, document activation/deactivation, and direct PDF upload via Teams attachment or local file path.
- **App Package:** Packaged manifest assets (`color.png`, `outline.png`, `hr_policy_bot.zip`) under `teams_bot/manifest/`.

---

### 4.6 Authentication, RBAC & Notification Services

- **Auth & RBAC (`auth.py`)**:
  - Supports **Employee self-registration** (`POST /signup` / `/register`) with Employee ID, Name, and Password (always assigns role `Employee`).
  - Unified login (`POST /login`) accepts either Employee ID or email/username; passwords are salted `bcrypt` hashes; JWTs signed with `HS256` expire after `ACCESS_TOKEN_EXPIRE_MINUTES` (default `1440` min / 24 h).
  - Route guards: `get_current_user` (any authenticated user), `require_hr` (HR only), `require_employee` (Employee only).
- **Email Service (`email_service.py`)**:
  - Three-tier delivery priority designed for both cloud and local environments: **(1) Brevo HTTPS REST API** (port 443, bypasses cloud SMTP blocks), **(2) Resend HTTPS REST API**, **(3) Direct SMTP** (STARTTLS / SSL dual-port fallback).
  - Supports `EMAIL_LOG_ONLY=true` for offline/demo development without SMTP credentials.
  - Strictly **non-blocking**: exceptions are caught and logged so ticket creation/resolution never fails due to mail issues.

---

## 5. Database & Storage Architecture

The system cleanly separates **relational metadata** (`db_utils.py`: local SQLite3 or cloud PostgreSQL connection pool `ThreadedConnectionPool`, max 20 connections), **dense vectors** (ChromaDB local or remote `HttpClient`), and **raw PDF files** (`storage_service.py`: local disk, persistent volume, or S3-compatible object storage).

```mermaid
erDiagram
    USERS ||--o{ HR_REQUESTS : "submits (employee_id)"
    USERS ||--o{ HR_KNOWLEDGE : "authors (created_by_hr_id)"
    DOCUMENTS ||--o{ HR_KNOWLEDGE : "linked_source (optional)"
    HR_REQUESTS ||--o| HR_KNOWLEDGE : "promoted_to (optional)"

    USERS {
        string id PK
        string username UK
        string employee_id UK
        string full_name
        string hashed_password "bcrypt"
        string role "Employee|HR"
        string created_at
    }
    DOCUMENTS {
        string document_id PK
        string document_name
        int version
        string uploaded_at
        string status "active|inactive"
        int number_of_chunks
        string file_path "local or s3:// URI"
    }
    HR_REQUESTS {
        string request_id PK "sequential 1, 2, 3..."
        string employee_id FK
        string employee_username
        string question
        string search_query
        string retrieved_context
        string sources "JSON array"
        string status "Pending|Resolved"
        string hr_response
        string created_at
        string updated_at
        string resolved_at
    }
    HR_KNOWLEDGE {
        string knowledge_id PK
        string question
        string answer
        string source_request_id FK
        string source_document_id FK
        int source_document_version
        string created_by_hr_id FK
        string created_by_username
        string status "approved|pending_review|inactive"
        string knowledge_type "general_policy|general_hr_information|employee_specific"
        string created_at
        string updated_at
    }
```

**ChromaDB Vector Collections** (384-d unit-normalized embeddings, L2 distance metric converted via $\text{Sim} = \max(0, \min(1, 1 - d/2))$):
- **`pdf_data`**: Chunk ID `{doc_id}_chunk_{i}`, text content, metadata `{document_id, document_name, page, version, uploaded_at, status, source}`.
- **`approved_hr_knowledge`**: Entry ID `{knowledge_id}`, text `"Question: ...\nAnswer: ..."`, metadata `{knowledge_id, status, knowledge_type, target_employee_id, target_employee_username, source_request_id, source_document_id, source_document_version, created_by_hr_id, created_at}`.

**Active Indexed UCCI Policy Corpus (`backend/bundled_documents/`):**
1. `(27 Pages) UCCI Company Policy (Rev.)- April 23.pdf`
2. `3. Internet and Telephone Expense Reimbursement -UCI Inter Office Memo .pdf`
3. `Flexible Work Arrangement - FAQ's (UCCI).pdf`
4. `Flexible Work Arrangement Guidelines UCCI.pdf`

**Cloud Migration Utilities (`backend/`):**
- [migrate_sqlite_to_postgres.py](backend/migrate_sqlite_to_postgres.py) — Idempotent copy of the 4 SQLite databases into PostgreSQL.
- [migrate_chroma_to_cloud.py](backend/migrate_chroma_to_cloud.py) — Idempotent sync of local `chroma_db/` collections to remote ChromaDB server.
- [migrate_documents_to_cloud.py](backend/migrate_documents_to_cloud.py) — Uploads local policy PDFs to S3/R2/Supabase object storage.

---

## 6. REST API Surface (`backend/main.py`)

| Method | Endpoint | Auth / Role | Description |
|---|---|---|---|
| `GET` | `/` | Public | Health check message |
| `POST` | `/signup`, `/register` | Public | Self-register new Employee account (returns JWT) |
| `POST` | `/login` | Public | Authenticate Employee ID or HR email (returns Bearer JWT) |
| `GET` | `/me` | Authenticated | Return current user profile & role |
| `POST` | `/chat` | Authenticated | Full hybrid RAG pipeline (rewrite → hybrid search → Gemini / fallback) |
| `POST` | `/reset` | Authenticated | Clear caller's in-memory conversation history |
| `GET` | `/documents` | Authenticated | List policy PDFs (all for HR; active-only for Employees) |
| `GET` | `/documents/{document_id}/download` | Authenticated | Stream/download PDF (`?inline=true` for PDF.js viewer; JWT header or query param) |
| `POST` | `/upload` | **HR Only** | Upload, version, chunk, embed, and incrementally index a PDF |
| `DELETE` | `/documents/{document_id}` | **HR Only** | Soft-deactivate PDF & cascade `pending_review` to linked knowledge |
| `POST` | `/documents/{document_id}/activate` | **HR Only** | Re-activate a deactivated policy PDF |
| `POST` | `/hr-requests` | **Employee Only** | Create an Ask HR ticket + trigger non-blocking HR email alert |
| `GET` | `/hr-requests` | Authenticated | List tickets (Employee sees own; HR sees full queue with optional `?status_filter=`) |
| `GET` | `/hr-requests/{request_id}` | Authenticated | Ticket details (ownership enforced for Employees) |
| `POST` | `/hr-requests/{request_id}/respond` | **HR Only** | Resolve ticket; optionally promote to ChromaDB knowledge + email Employee |
| `POST` | `/hr-knowledge` | **HR Only** | Manually create approved HR knowledge (with semantic duplicate check, `dist < 0.10`) |
| `GET` | `/hr-knowledge` | **HR Only** | List HR knowledge items (optional `?status_filter=`) |
| `GET` | `/hr-knowledge/{knowledge_id}` | **HR Only** | Fetch single knowledge item |
| `DELETE` | `/hr-knowledge/{knowledge_id}` | **HR Only** | Soft-deactivate knowledge item & sync ChromaDB |
| `POST` | `/hr-knowledge/{knowledge_id}/activate` | **HR Only** | Re-activate knowledge item & sync ChromaDB |
| `GET` | `/email/status` | Public | Diagnostic view of active email provider & configuration (masked credentials) |
| `GET` | `/email/send-test` | Public | Send test email (`?to=`) to verify cloud email delivery |

---

## 7. Deployment & Runtime Architecture

```mermaid
flowchart LR
    subgraph Cloud["Cloud Deployment Topology"]
        Vercel["Frontend SPA (Vercel / Vite Build)\nVITE_API_BASE_URL → Backend"]
        Railway["Backend Container (Railway)\nDockerfile (python:3.11-slim)\nPre-cached all-MiniLM-L6-v2\nSingle-threaded BLAS/Torch"]
        PG[("PostgreSQL\nDATABASE_URL")]
        Chroma["Remote ChromaDB Server\nCHROMA_HOST + AUTH_TOKEN"]
        S3[("S3 / R2 / Volume\nPolicy PDFs")]
        Brevo["Brevo / Resend HTTPS\n(Email Alerts, Port 443)"]
        Gemini["Google Gemini API\n(Multi-Key Rotation)"]
    end

    Vercel -->|"HTTPS REST"| Railway
    Railway --> PG
    Railway --> Chroma
    Railway --> S3
    Railway --> Brevo
    Railway --> Gemini
```

- **Dockerfile Optimizations ([Dockerfile](backend/Dockerfile))**: Pre-downloads `all-MiniLM-L6-v2` at image build time to eliminate runtime download failures and cold-start delays; pins `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, and `TORCH_NUM_THREADS` to `1` (mirrored in [Procfile](backend/Procfile)) to prevent CPU thread contention on shared cloud vCPUs.
- **Environment Configuration ([.env.example](backend/.env.example))**: Gracefully degrades to 100% local mode (SQLite + local `chroma_db/` + local disk + `EMAIL_LOG_ONLY=true`) when cloud environment variables are left blank.

---

## 8. Tool Demonstration & Testing Guide

> [!TIP]
> This section directly addresses the evaluation team's request to **test the developed tools** for functionality and practical applicability.

### 8.1 Running the Tools Locally

**1. Start the Backend API (`http://127.0.0.1:8000`)**
```bash
cd backend
python -m venv venv
.\venv\Scripts\activate      # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
# Copy .env.example to .env and set GEMINI_API_KEY
python -m uvicorn main:app --reload --port 8000
```
*Interactive OpenAPI docs available at `http://127.0.0.1:8000/docs`.*

**2. Start the React Web Portal (`http://localhost:5173`)**
```bash
cd frontend
npm install
# Optional: set VITE_API_BASE_URL=http://127.0.0.1:8000 in frontend/.env
npm run dev
```

**3. Start the Microsoft Teams Bot (`http://localhost:3978/api/messages`)** *(optional channel demo)*
```bash
cd teams_bot
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Connect using **Bot Framework Emulator** to `http://localhost:3978/api/messages` (blank App ID & Password for local testing).

> *Note on Demo Accounts:* Generic seed accounts (`employee@example.com` and `hr@example.com`) are auto-seeded in `auth.py`, or evaluators can self-register a fresh Employee ID via the Sign Up flow. Live deployment URLs and temporary evaluator credentials should be shared separately via email rather than committed in documentation.

### 8.2 Suggested Live Evaluation Scenarios

| # | Test Scenario | Sample Input / Action | Expected Tool Behavior |
|---|---|---|---|
| 1 | **Direct Policy Retrieval + PDF Highlight** | *"What is the minimum internet bandwidth required for expense reimbursement?"* | Grounded answer citing the Inter-Office Memo with page number & confidence `80%–96%`. Clicking the source chip opens `PdfHighlightViewer` jumped to the cited page with yellow evidence highlights. |
| 2 | **Exact Code / Acronym (Hybrid BM25)** | *"What is the UCCI GSTN number for internet and telephone bills?"* | BM25 + dense fusion surfaces the exact GSTN clause cleanly at Rank 1. |
| 3 | **Multi-Turn Follow-Up & Query Rewriting** | Turn 1: *"How many days of Earned Leave do employees get?"* → Turn 2: *"Can it be carried forward?"* | Rewriter resolves `"it"` → `"Earned Leave"` using isolated history and returns the 45-day carry-forward rule. |
| 4 | **Topic Switch Without Contamination** | After Turn 2 above, ask *"Does the company reimburse gym membership fees?"* | Rewriter drops Earned Leave context; Subject Alignment Gate blocks unrelated chunks; system abstains with `insufficient_context` (`0.0%`) and displays **Ask HR**. |
| 5 | **Ask HR Ticket Escalation** | Employee clicks **Ask HR** on the gym question | Creates sequential ticket (`#N`), triggers email notification (or log-only console preview), appears under **My HR Requests**. |
| 6 | **HR Resolution → Reusable Knowledge** | HR opens **Request Queue**, responds, selects **Save as General HR Info** | Ticket resolves, Q&A embeds into `approved_hr_knowledge`, caches clear immediately. Asking the gym question again now returns the HR-approved answer! |
| 7 | **Private Employee-Specific Visibility** | HR saves a ticket answer as **Employee Specific** | Visible only to the originating employee; excluded from every other employee's vector/BM25 retrieval. |
| 8 | **Document Versioning & Cascade** | HR uploads a newer version of an active PDF | Old version auto-deactivates in SQL + ChromaDB; linked knowledge entries flip to `pending_review`; answers immediately reflect the new PDF. |
| 9 | **API Resilience / Extractive Fallback** | Run query while Gemini API key is throttled/unavailable | System falls back seamlessly to verbatim policy extraction with citation rather than crashing. |
| 10 | **MS Teams Bot End-to-End** | Ask a policy question, raise a ticket, switch to **HR Dashboard**, upload a PDF attachment in Bot Framework Emulator | Full Hero Card parity with the Web Portal over `/api/messages`. |

### 8.3 Automated Test Suites & Empirical Benchmark

The `backend/` directory contains phased automated verification suites plus a 50-question ground-truth IR benchmark ([evaluate_rag.py](backend/evaluate_rag.py)) and a 15-user concurrent load benchmark ([benchmark_15.py](benchmark_15.py)):

| Suite | Scope |
|---|---|
| `test_phase1.py` – `test_phase2.py` | Document ingestion, multi-PDF chunking, incremental ChromaDB indexing |
| `test_phase3.py` | Bcrypt hashing, JWT validation, Employee vs. HR RBAC enforcement |
| `test_phase4.py` | User-isolated conversation memory & follow-up query rewriting |
| `test_phase5.py` | Ask HR ticketing lifecycle & reusable knowledge promotion |
| `test_phase6.py` | Non-blocking email service & notification triggers |
| `test_phase7a.py` – `test_phase7b.py` | Evaluation dataset integrity, Dense + BM25 + RRF hybrid search validation |
| `test_20_scenarios.py`, `test_20_retrieval.py`, `test_hybrid_20.py` | 20 real-world multi-turn & scenario-based retrieval tests |
| `benchmark_15.py` | 15 concurrent user load test with scenario-based policy questions |

**Latest Recorded IR Benchmark ([evaluation_results_phase8b.json](backend/evaluation_results_phase8b.json)) vs. Phase 7A Dense-Only Baseline:**
Run command: `cd backend && python evaluate_rag.py --mode hybrid` (50 questions: 43 answerable, 7 unanswerable; completed in **3.72 s** with **0 service failures**):

| Metric | Phase 7A Baseline (Dense-Only) | Phase 8B Hybrid (Dense + BM25 + RRF + Gate) | Improvement |
|---|---:|---:|---:|
| **Recall@1** | 25.58% | **44.19%** | +18.61% |
| **Recall@3** | 32.56% | **51.16%** | +18.60% |
| **Recall@5** | 32.56% | **58.14%** | +25.58% |
| **MRR@5** | 28.68% | **48.53%** | +19.85% |
| **Context Precision@5** | 14.42% | **27.91%** | +13.49% |
| **Insufficient Context Detection** | 71.43% | **100.0%** | +28.57% |
| **False Positive Answer Rate** | 28.57% | **0.0%** | -28.57% |
| **False Negative Rate** | 20.93% | **0.0%** | -20.93% |
| **Policy Priority Adherence** | 100.0% | **100.0%** | Maintained |

---

## 9. Security, Privacy & Operational Constraints

| Aspect | Current Implementation | Practical Implication |
|---|---|---|
| **Document Privacy** | Embeddings (`all-MiniLM-L6-v2`) run 100% locally; only top retrieved snippets reach Gemini during answer synthesis | Full policy PDFs are never sent to external embedding providers |
| **Auth & Knowledge Isolation** | Salted `bcrypt` hashes, `HS256` JWTs, role guards (`require_hr` / `require_employee`), `employee_specific` metadata filter | Employees cannot access HR routes, other employees' tickets, or private HR answers |
| **CORS & Diagnostic Routes** | `allow_origin_regex=r"https?://.*"` and unauthenticated `/email/status` & `/email/send-test` diagnostic routes | Convenient for rapid testing; tighten CORS origins and guard diagnostic routes before broad production rollout |
| **Secret Management** | API keys, DB URLs, and JWT secrets loaded via environment variables (`.env`) | Keep default fallback JWT secret overridden in production; rotate/exclude seeded credentials |
| **In-Memory State** | Chat history (`user_conversations`), query TTL cache, and NumPy retrieval caches live in-process | Best suited for single-worker deployment; horizontal scaling should move chat sessions and cache invalidation to Redis/PostgreSQL |
| **Scanned PDFs** | `PyPDFLoader` extracts digital text layers only | Image-only scanned PDFs require OCR preprocessing before upload |
| **Free-Tier LLM Quotas** | Mitigated via multi-key rotation, Flash-Lite pool rotation, TTL caching, and extractive fallback | High sustained burst traffic should use billed Gemini API quotas |
| **Future Roadmap** | Persistent chat session DB, SSE token streaming, automated sensitive-topic escalation (e.g., POSH/legal routing), production Azure Bot credentials for MS Teams | Cleanly extensible due to modular FastAPI & adapter architecture |
