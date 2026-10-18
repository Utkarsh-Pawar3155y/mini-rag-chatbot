# Mini HR Policy RAG Assistant 🤖📋

> **An enterprise-grade, policy-grounded Retrieval-Augmented Generation (RAG) HR chatbot with multi-document versioning, hybrid retrieval (Dense + BM25 + RRF + Reranking), role-based access control (RBAC), "Ask HR" ticket escalation, and reusable approved knowledge.**

---

## 📌 Project Status

- **Status**: **Functional MVP / Production-Inspired Prototype**
- **Architecture Validation**: Verified across automated regression tests (17/17 tests passing) and a 20-scenario multi-turn benchmark.
- **Implemented Features**:
  - ✅ Multi-PDF incremental ingestion, chunking, and document registry
  - ✅ Document versioning, soft deactivation, and status syncing
  - ✅ Local dense vector embeddings (`all-MiniLM-L6-v2`) via ChromaDB
  - ✅ In-memory domain-specific BM25 keyword search with synonym expansion
  - ✅ Reciprocal Rank Fusion (RRF) combining dense and sparse search results
  - ✅ Cross-Encoder reranker with high-precision domain ensemble fallback
  - ✅ Subject alignment evidence gate to prevent benefit hallucination
  - ✅ Topic-aware conversation memory and query rewriting using Gemini
  - ✅ Strict grounding rules with automated unanswerable detection & abstention
  - ✅ Source citation alignment and multi-factor confidence scoring
  - ✅ "Ask HR" ticket escalation workflow for unanswerable questions
  - ✅ Reusable HR-Approved Knowledge Base with vector deduplication
  - ✅ Cascading knowledge review when policy documents are updated/deactivated
  - ✅ Role-Based Access Control (RBAC) with JWT authentication (Employee vs. HR)
  - ✅ Non-blocking SMTP email notification service with dev log-only mode
  - ✅ Automated IR evaluation framework (`evaluate_rag.py`) with 50 ground-truth questions
- **Planned / Deferred (Not Currently Implemented)**:
  - ⏳ *Automated Sensitive Topic Escalation* (e.g. harassment/misconduct automated legal routing — currently handled via standard policy RAG)
  - ⏳ *Enterprise ERP / HRMS Integrations* (e.g., Workday, SAP SuccessFactors, BambooHR)
  - ⏳ *Messaging Platform Integrations* (e.g., Slack Bot, Microsoft Teams Webhooks)
  - ⏳ *Persistent Multi-Session Chat DB* (conversation memory is currently per-user in-memory)
  - ⏳ *Streaming Responses (SSE / WebSockets)*

---

## 📖 Table of Contents

1. [Executive Summary & Motivation](#1-executive-summary--motivation)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Technology Stack & Design Rationale](#3-technology-stack--design-rationale)
4. [Document Ingestion & Chunking Pipeline](#4-document-ingestion--chunking-pipeline)
5. [Embedding Model & Vector Database](#5-embedding-model--vector-database)
6. [Advanced Hybrid Retrieval & Reranking](#6-advanced-hybrid-retrieval--reranking)
7. [Query Rewriting & Conversation Memory](#7-query-rewriting--conversation-memory)
8. [Answer Generation, Grounding & Abstention](#8-answer-generation-grounding--abstention)
9. [Document Lifecycle & Versioning](#9-document-lifecycle--versioning)
10. [HR-Approved Knowledge Base](#10-hr-approved-knowledge-base)
11. [Ask HR Ticketing & Escalation Workflow](#11-ask-hr-ticketing--escalation-workflow)
12. [Authentication & Role-Based Access Control (RBAC)](#12-authentication--role-based-access-control-rbac)
13. [Email Notification Service](#13-email-notification-service)
14. [Database Architecture](#14-database-architecture)
15. [Backend API Reference](#15-backend-api-reference)
16. [Frontend UI/UX Implementation](#16-frontend-uiux-implementation)
17. [Testing & Evaluation Framework](#17-testing--evaluation-framework)
18. [Current Limitations & Edge Cases](#18-current-limitations--edge-cases)
19. [Future Roadmap](#19-future-roadmap)
20. [Local Setup & Execution Guide](#20-local-setup--execution-guide)
21. [Interview & Viva Preparation Guide](#21-interview--viva-preparation-guide)

---

## 1. Executive Summary & Motivation

### What is this project?
The **Mini HR Policy RAG Assistant** is a specialized conversational AI platform designed for internal corporate HR policy navigation. It allows employees to ask natural-language questions about leaves, reimbursements, flexible work arrangements, probation, and code of conduct, receiving strictly grounded answers with exact document and page citations.

### Why does it exist?
Traditional enterprise HR communication faces three systemic problems:
1. **High HR Ticket Burden**: HR teams spend hundreds of hours answering repetitive questions ("How many days of Earned Leave do I get?", "What is the internet reimbursement limit?").
2. **LLM Hallucination Risk**: Generic LLMs (like standard ChatGPT) hallucinate plausible-sounding but legally inaccurate company policies, creating compliance and employee relations liabilities.
3. **Information Fragmentation**: Policies change over time (e.g., Rev April 23 vs. new memos). Employees read outdated PDF versions, while custom HR clarifications given in private emails are lost rather than reused across the organization.

### How this project solves it:
- **Retrieval-Augmented Generation (RAG)**: The LLM is restricted to answering exclusively from retrieved chunks of verified company policy documents and approved HR answers.
- **Explicit Abstention ("Zero-Hallucination Gate")**: If a policy does not mention a benefit (such as free gym memberships or company cars), the system explicitly refuses to guess, outputs an "Insufficient Context" status with 0.0% confidence, and offers a 1-click **Ask HR** escalation button.
- **Knowledge Reusability**: When HR resolves an escalated ticket, they can click *"Approve as Reusable Knowledge"*. That resolution is instantly embedded into a vector knowledge collection, ensuring future employees asking the same question receive the approved answer immediately.

---

## 2. High-Level Architecture

### System Architecture Diagram

```mermaid
graph TD
    subgraph Client Layer
        A[React 19 + Vite SPA]
    end

    subgraph API & Gateway Layer
        B[FastAPI Backend Server]
        C[JWT Authentication & RBAC]
        D[In-Memory User Conversation Memory]
    end

    subgraph Ingestion Pipeline
        E[PyPDFLoader]
        F[RecursiveCharacterTextSplitter<br/>chunk_size=300, overlap=50]
        G[SentenceTransformer: all-MiniLM-L6-v2]
    end

    subgraph Hybrid Retrieval Engine
        H[Query Rewriter - Gemini 3.6 Flash]
        I[Dense Vector Search]
        J[BM25 In-Memory Inverted Index]
        K[Reciprocal Rank Fusion - RRF]
        L[Cross-Encoder / Domain Ensemble Reranker]
        M[Subject Alignment & Evidence Gate]
    end

    subgraph Storage Layer
        N[(ChromaDB: pdf_data)]
        O[(ChromaDB: approved_hr_knowledge)]
        P[(SQLite: document_registry.db)]
        Q[(SQLite: users.db)]
        R[(SQLite: hr_requests.db)]
        S[(SQLite: hr_knowledge.db)]
    end

    subgraph Generation & Escalation
        T[Grounded LLM Generator - Gemini 3.6 Flash]
        U[Citation Filter & Confidence Scorer]
        V[SMTP Email Notification Service]
    end

    A <-->|HTTP / REST + Bearer JWT| B
    B --> C
    B <--> D
    
    %% Ingestion
    B -->|Upload PDF| E
    E --> F
    F --> G
    G -->|Embeddings| N
    F -->|Document Metadata| P

    %% Retrieval & Generation
    B --> H
    H --> I & J
    I <--> N
    I <--> O
    J <--> N
    J <--> O
    I & J --> K
    K --> L
    L --> M
    M -->|Filtered Evidence Chunks| T
    T --> U
    U -->|Grounded Answer + Citations| B
    
    %% HR Ticket & Knowledge
    B <--> R
    B <--> S
    S --> G
    R -->|Email Alert| V
```

---

## 3. Technology Stack & Design Rationale

| Layer | Technology | Purpose in Project | Why Chosen? |
| :--- | :--- | :--- | :--- |
| **Frontend** | **React 19 + Vite** | Single Page Application (SPA) UI | Instant hot-reloading, component-based modularity, lightweight client bundle (209 kB), modern hooks for state management. |
| **Backend API** | **FastAPI (Python 3.11+)** | High-performance REST API | Native async support, automatic OpenAPI documentation, dependency injection for JWT auth & RBAC, strict Pydantic data schemas. |
| **Vector DB** | **ChromaDB (Persistent)** | Vector storage & nearest-neighbor search | Embedded local database (no external Docker/cloud cluster required), zero-latency local IPC, persistent SQLite/DuckDB backing. |
| **Embeddings** | **SentenceTransformers (`all-MiniLM-L6-v2`)** | 384-dimensional dense semantic representations | Fast CPU inference (~15ms per batch), compact 384d vector size, strong semantic retrieval benchmark performance, runs 100% offline (data privacy). |
| **LLM (Generation & Rewriting)** | **Google Gemini (`gemini-3.6-flash`)** | Query rewriting & grounded answer generation | Low latency, high instruction-following adherence to negative constraints ("never invent"), affordable/free-tier API availability via `google-genai` SDK. |
| **PDF Extraction** | **LangChain `PyPDFLoader`** | Extract raw text and page coordinates from PDFs | Robust PDF page boundary preservation; tracks exact 1-indexed page metadata required for legal citations. |
| **Text Splitter** | **`RecursiveCharacterTextSplitter`** | Context-aware document chunking | Splits along natural paragraph, sentence, and word boundaries to keep semantic clauses intact. |
| **Keyword Search** | **Custom In-Memory Okapi BM25** | Sparse lexical search with synonym expansion | Complements dense embeddings for exact acronyms (`EL`, `WFH`, `GSTN`, `PIP`, `FORM 07`) and numerical clauses. |
| **Rank Fusion** | **Reciprocal Rank Fusion (RRF)** | Merging dense + sparse ranked candidate lists | Parameter-free rank-based fusion ($k=60$) that prevents scale mismatch between vector distances and BM25 scores. |
| **Reranker** | **Domain Ensemble Fallback / Cross-Encoder** | Precision reordering of fused candidates | Uses query-chunk token overlap, synonym matches, and phrase bonuses to guarantee the most relevant chunk takes Rank 1. |
| **Relational DB** | **SQLite3** | Storing users, document registry, tickets, and knowledge metadata | Serverless, single-file ACID storage with zero setup overhead; separated cleanly by domain (`users.db`, `hr_requests.db`, etc.). |
| **Auth & Security** | **PyJWT + bcrypt** | Token-based authentication and secure password storage | Industry-standard salted SHA-256 bcrypt hashing; stateless cryptographically signed Bearer JWTs with 24-hour expiration. |
| **Email Service** | **Python `smtplib` + `email.mime`** | Email alerts to HR and Employees on ticket events | Standard library integration supporting STARTTLS/SSL, HTML email rendering, and resilient non-blocking error containment. |

---

## 4. Document Ingestion & Chunking Pipeline

### Ingestion Flowchart

```mermaid
flowchart LR
    A[HR Admin Uploads PDF] --> B[Generate doc_id & Save File]
    B --> C[Check Active Versions & Soft Deactivate Old]
    C --> D[PyPDFLoader Extracts Pages]
    D --> E[RecursiveCharacterTextSplitter<br/>chunk_size=300, chunk_overlap=50]
    E --> F[Generate Unique Chunk IDs & Metadatas]
    F --> G[SentenceTransformer all-MiniLM-L6-v2]
    G --> H[ChromaDB pdf_data.add]
    F --> I[SQLite document_registry.db]
```

### 1. Step-by-Step Breakdown

1. **Upload & File Registration**:
   - HR uploads a PDF via `POST /upload`.
   - File is saved to `backend/data/documents/{doc_id}_{filename}`.
   - A unique document ID is minted: `doc_{uuid4()[:12]}`.
2. **Version Resolution**:
   - Checks `document_registry.db` for existing active documents with the same name.
   - If an older version exists, its version number increments ($v_{new} = v_{old} + 1$), and the previous version is set to `status = 'inactive'`.
3. **Text Extraction (`PyPDFLoader`)**:
   - Reads the PDF page-by-page.
   - Extracts `page_content` and attaches `page` number metadata (0-indexed converted to 1-indexed).
4. **Text Chunking (`RecursiveCharacterTextSplitter`)**:
   - **`chunk_size = 300` characters**: Keeps chunks focused on single policy clauses (e.g., maximum EL carry forward limit, internet bandwidth requirement).
   - **`chunk_overlap = 50` characters**: Ensures that sentences crossing chunk boundaries are not split in half, preserving grammatical context.
   - Separator hierarchy: `["\n\n", "\n", " ", ""]`.
5. **Embedding Generation (`SentenceTransformer`)**:
   - Embeds *only the newly uploaded chunks* into 384-dimensional vectors.
   - **Critical Property (Zero Redundant Computation)**: Existing document vectors in ChromaDB are **never** re-computed when a new document is added.
6. **Vector & Metadata Indexing (`ChromaDB`)**:
   - Stored in `pdf_data` collection with rich metadata:
     `{"document_id": doc_id, "document_name": filename, "page": page_num, "version": version, "status": "active"}`.

### 2. Chunking Trade-off Analysis

| Chunk Size | Advantages | Disadvantages | Why `300 / 50` in this project? |
| :--- | :--- | :--- | :--- |
| **Small Chunks** (100–300 chars) | High retrieval precision; embeddings represent specific sentences; avoids embedding dilution. | Less surrounding context per chunk; complex multi-paragraph policies may be fragmented. | **Chosen strategy**. HR policies are rule-based tables and clauses. Small chunks ensure exact numbers (e.g. "45 days", "15 MBPS") are cleanly matched. |
| **Large Chunks** (1000–2000 chars) | Complete contextual background; entire policy sections fit into one chunk. | Vector embeddings average out multiple concepts; semantic search becomes diluted; higher token consumption in LLM prompt. | Rejected because a question about "Carry forward" would retrieve an entire 5-page leave policy, diluting the specific rule. |

---

## 5. Embedding Model & Vector Database

### 1. Embedding Model: `all-MiniLM-L6-v2`
- **Architecture**: 6-layer MiniLM transformer fine-tuned for semantic sentence similarity.
- **Output Dimensions**: $384$ floating-point numbers per chunk.
- **Local & Offline Execution**: The model weights are loaded locally from the Python environment (`local_files_only=True`). **Company HR documents are NEVER sent to third-party embedding APIs (such as OpenAI or Google) for embedding generation.**
- **Hardware Requirement**: Extremely lightweight (~90MB model size). Runs on standard CPU with ~15ms inference latency per query.

### 2. Difference Between Embedding Model and LLM
```
┌────────────────────────────────────────────────────────────┐
│                    EMBEDDING MODEL                         │
│             (SentenceTransformer all-MiniLM-L6-v2)         │
│  • Role: Converts text into 384-dimensional vector numbers  │
│  • Used for: Mathematical distance calculation & retrieval │
│  • Execution: 100% Local / Offline CPU                     │
└────────────────────────────────────────────────────────────┘
                              vs
┌────────────────────────────────────────────────────────────┐
│                  LARGE LANGUAGE MODEL                      │
│                (Google Gemini 3.6 Flash)                   │
│  • Role: Reads retrieved text context and writes English   │
│  • Used for: Query rewriting & grounded answer synthesis   │
│  • Execution: Google Cloud API                             │
└────────────────────────────────────────────────────────────┘
```

### 3. ChromaDB Vector Database Implementation
- **Storage Directory**: Persistent local directory at `backend/chroma_db/`.
- **Collections**:
  1. `pdf_data`: Contains all chunks extracted from uploaded HR policy PDFs.
  2. `approved_hr_knowledge`: Contains Q&A pairs created by HR administrators from escalated tickets.
- **Search Metric**: Squared L2 Distance on normalized unit embeddings ($d \in [0.0, 2.0]$).
  - $d = 0.0 \implies$ Identical semantic content.
  - $d > 1.20 \implies$ Distant / Irrelevant semantic content.
  - Normalized Similarity Formula: $	ext{Similarity} = \max\left(0.0, \min\left(1.0, 1.0 - rac{	ext{distance}}{2.0}ight)ight)$.
- **Status Filtering**: Queries explicitly apply `where={"status": "active"}` for policy chunks and `where={"status": "approved"}` for knowledge chunks to ensure deactivated/replaced policies are strictly excluded from retrieval.

---

## 6. Advanced Hybrid Retrieval & Reranking

Real-world HR questions contain both **semantic concepts** ("working from hometown") and **exact keyword codes** ("GSTN 27AAACU3728L1Z2", "FORM 07", "18 days EL"). Dense vector search alone struggles with exact codes, while keyword search fails with synonyms. This project implements an **Advanced Hybrid Retrieval Pipeline**.

```mermaid
flowchart TD
    Q[User Search Query] --> D[Dense Vector Search<br/>all-MiniLM-L6-v2 + ChromaDB]
    Q --> B[BM25 Lexical Search<br/>Stopword Filtered + Synonym Expanded]
    
    D -->|Top 10 Chunks| DD[Deduplication]
    B -->|Top 10 Chunks| BD[Deduplication]
    
    DD & BD --> RRF[Reciprocal Rank Fusion<br/>RRF Score = 1 / 60 + Rank]
    RRF --> CE[Cross-Encoder / Domain Ensemble Reranker]
    CE --> SG{Subject Alignment Gate<br/>Does chunk match benefit topic?}
    
    SG -->|No / Irrelevant| DROP[Drop Candidate]
    SG -->|Yes| THRESH{Distance / BM25 Threshold<br/>dist <= 0.88 OR bm25 >= 1.5}
    
    THRESH -->|Pass| FINAL[Final Evidence Context]
    THRESH -->|Fail| DROP
```

### 1. In-Memory Okapi BM25 with HR Domain Synonyms
- **Stopword Filtering**: Removes 45+ conversational and HR filler words (`"what", "is", "the", "company", "policy", "employee"`).
- **Synonym Expansion (`expand_query_terms`)**:
  - `wfh` $	o$ `telecommuting`, `remote`, `flexible`, `work`, `arrangement`
  - `el` $	o$ `earned`, `leave`, `accumulation`, `carry`, `forward`
  - `pip` $	o$ `performance`, `improvement`, `plan`
  - `internet` $	o$ `bandwidth`, `15 mbps`, `telephone`, `reimbursement`
- **Minimum Score Filter**: Chunks must achieve $	ext{BM25 Score} \ge 1.50$ to qualify.

### 2. Reciprocal Rank Fusion (RRF)
RRF combines the ranked lists from Dense Vector search and BM25 search without needing score calibration:

$$	ext{RRF Score}(d) = \sum_{m \in \{	ext{Dense}, 	ext{BM25}\}} rac{1}{k + 	ext{Rank}_m(d)}$$

Where $k = 60$ (standard TREC constant). If a chunk appears in both Dense Rank 1 and BM25 Rank 1:
$$	ext{RRF} = rac{1}{60 + 1} + rac{1}{60 + 1} = rac{2}{61} pprox 0.03278$$

### 3. Cross-Encoder / Domain Ensemble Reranking
1. Checks for local `cross-encoder/ms-marco-MiniLM-L-6-v2` weights.
2. If offline weights are unavailable, falls back to a **Deterministic High-Precision Domain Ensemble**:
   $$	ext{Rerank Score} = 3.0 \cdot N_{	ext{exact}} + 1.5 \cdot N_{	ext{syn}} + 3.0 \cdot \mathbb{I}_{	ext{phrase}} + 50.0 \cdot 	ext{RRF} + 10.0 \cdot 	ext{Sim}$$

### 4. Subject Alignment & Evidence Gating (`check_subject_alignment`)
To prevent hallucinating unsupported corporate perks (e.g., gym memberships, free food, stock options, company cars), the system enforces a strict subject alignment check:
- If a query mentions a specific benefit target (e.g. `"gym"`, `"meals"`, `"stock"`, `"car"`), **any retrieved chunk that does not contain that specific concept is immediately dropped**, regardless of vector proximity.

---

## 7. Query Rewriting & Conversation Memory

### Why is Query Rewriting Necessary?
In multi-turn human conversation, follow-up questions rely heavily on pronouns and ellipsis:
- *Turn 1*: "How many days of Earned Leave do employees get?" $	o$ "18 working days."
- *Turn 2*: "Can it be carried forward?" $	o$ **Vector search on "Can it be carried forward?" fails completely** because it lacks the noun "Earned Leave".

### How Query Rewriting Works
1. When a user asks a question, `rewrite_query(question, user_id)` is called.
2. The user's isolated history (last 10 turns) is loaded from `user_conversations[user_id]`.
3. Gemini analyzes the conversation history with a dedicated prompt:
   - **If Follow-Up**: Resolves pronouns and elliptical phrases into a standalone query (e.g. `"Can it be carried forward?"` $	o$ `"Can Earned Leave be carried forward?"`).
   - **If New Topic**: Detects topic transitions (e.g. moving from leave to gym discounts) and **strictly strips prior context keywords** to prevent keyword contamination.

---

## 8. Answer Generation, Grounding & Abstention

### 1. Grounded Generation Rules (10 Strict Constraints)
Gemini 3.6 Flash generates answers under 10 strict system instructions:
1. **Primary Authority**: Official policy PDFs represent the primary authority.
2. **Supplemental Authority**: HR-approved knowledge items provide official supplemental details.
3. **Conciseness**: Answers must be direct and professional without filler preamble.
4. **Zero Extrapolation**: Answer ONLY what is explicitly stated in the context.
5. **No Invention**: NEVER invent rules, numbers, percentages, or benefits.
6. **Benefit Abstention Rule**: If asked whether an unmentioned benefit exists, state: *"I couldn't find a policy or HR-approved information in the available documents confirming this. Please contact HR for confirmation."*
7. **Probation Rule**: Explicitly state that Earned Leave requires completion of probation and issuance of confirmation letter.
8. **Sick Leave Rule**: Explicitly state that Sick Leave cannot be carried forward (0 days).
9. **Conflict Detection**: If policies contradict, output *"I found conflicting policy information. Please verify with HR."*
10. **Citation Requirement**: State the document name and page number.

### 2. Multi-Factor Confidence Score Calculation
The backend calculates a calibrated confidence score ($0.0 \le 	ext{Score} \le 1.0$):
- **Insufficient Context / Service Unavailable**: Strictly `0.0`.
- **Grounded Answer Formula**:
  $$	ext{Raw Score} = 0.50 \cdot 	ext{Sim}_{\max} + 0.35 \cdot 	ext{QuerySupport} + 0.05 \cdot \min(N_{	ext{citations}}, 3)$$
  $$	ext{Calibrated Confidence} = \max(0.80, \min(0.96, 	ext{Raw Score} + 0.15))$$

### 3. Citation Alignment Filter (`filter_supporting_citations`)
Standard RAG systems naively show all top-$k$ retrieved chunks as sources, even if the LLM only used 1 chunk. Our system runs a post-generation citation filter:
- Compares the generated answer text against each candidate chunk.
- Only retains chunks that share substantive keywords, matching numbers, or high similarity with the actual answer.

---

## 9. Document Lifecycle & Versioning

```
               [HR Uploads "Company_Policy.pdf"]
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
       [First Upload (v1)]             [Re-Upload / Replacement (v2)]
               │                               │
       • Status: 'active'              • Find all existing 'active' v1 chunks
       • Index 291 chunks              • Set v1 chunks: status = 'inactive'
       • Register in SQLite            • Set v1 in SQLite: status = 'inactive'
                                       • Cascade: Set linked HR knowledge
                                         to 'pending_review'
                                       • Index v2 chunks with status = 'active'
```

- **Incremental Indexing**: Adding a new policy document indexes only its chunks in ChromaDB. Existing collections are never wiped or re-embedded.
- **Soft Deactivation**: HR can click "Deactivate" (`DELETE /documents/{id}`). The document is marked `inactive` in SQLite and ChromaDB metadata, immediately removing it from all employee search queries without destroying data.
- **Re-activation**: HR can re-enable an inactive document (`POST /documents/{id}/activate`) at any time.

---

## 10. HR-Approved Knowledge Base

### Why a Separate Knowledge Base?
Not all company rules exist inside formal PDF documents. HR frequently answers ad-hoc questions (e.g., "Where is the Diwali party?", "How do I claim a taxi after 9 PM?"). 

Instead of requiring HR to draft a new 20-page PDF:
1. HR responds to an employee ticket.
2. HR checks *"Approve as Reusable Knowledge"*.
3. The Q&A pair is saved to `hr_knowledge.db` and indexed into the ChromaDB `approved_hr_knowledge` collection.
4. Future queries search both PDF policies and HR-approved knowledge.

### Policy Priority Hierarchy
Official policy PDFs always take precedence over HR-approved knowledge. If both sources match a question, policy chunks are placed first in the prompt context.

---

## 11. Ask HR Ticketing & Escalation Workflow

```mermaid
sequenceDiagram
    autonumber
    actor Emp as Employee
    participant UI as React Frontend
    participant API as FastAPI Backend
    participant RAG as Hybrid Retrieval
    participant DB as SQLite (hr_requests.db)
    participant Mail as Email Service
    actor HR as HR Administrator

    Emp->>UI: Submits question ("Does company pay gym fees?")
    UI->>API: POST /chat
    API->>RAG: Hybrid Search
    RAG-->>API: 0 candidates (insufficient_context)
    API-->>UI: status: "insufficient_context", confidence: 0.0
    UI->>UI: Renders "Ask HR" Button
    Emp->>UI: Clicks "Ask HR (Create Support Ticket)"
    UI->>API: POST /hr-requests
    API->>DB: INSERT Ticket (Status: 'Pending')
    API->>Mail: notify_hr_new_request()
    Mail-->>HR: Email Alert ("New HR Request REQ-XXXX")
    API-->>UI: Ticket created successfully
    
    HR->>UI: Opens HR Dashboard & views ticket
    HR->>UI: Enters answer + checks "Save as Reusable Knowledge"
    UI->>API: POST /hr-requests/{id}/respond
    API->>DB: UPDATE Ticket (Status: 'Resolved')
    API->>DB: INSERT into hr_knowledge.db
    API->>API: Embed & index into ChromaDB approved_hr_knowledge
    API->>Mail: notify_employee_request_resolved()
    Mail-->>Emp: Email Alert ("Your HR ticket has been resolved")
    API-->>UI: Resolution confirmed
```

---

## 12. Authentication & Role-Based Access Control (RBAC)

### 1. Security Architecture
- **Token Format**: Standard Bearer JSON Web Tokens (JWT) signed with HMAC-SHA256 (`HS256`).
- **Token Expiry**: Configurable via `ACCESS_TOKEN_EXPIRE_MINUTES` (default: 1440 minutes / 24 hours).
- **Password Storage**: Passwords hashed with `bcrypt` using unique salts. Plaintext passwords are never stored or logged.

### 2. Default Seed Credentials

| Role | Username / Email | Password | Allowed Access |
| :--- | :--- | :--- | :--- |
| **Employee** | `employee@example.com` | `employee123` | Policy Search, Ask HR Tickets, View Own Tickets |
| **HR Admin** | `hr@example.com` | `hr123` | Policy Search, Document Upload/Deactivate, Ticket Queue, Knowledge Base Management |

### 3. Permission Matrix

| Feature / Action | API Endpoint | Employee | HR Admin |
| :--- | :--- | :---: | :---: |
| **Login & Get Profile** | `POST /login`, `GET /me` | ✅ | ✅ |
| **Ask Policy Questions** | `POST /chat` | ✅ | ✅ |
| **Reset Chat Memory** | `POST /reset` | ✅ | ✅ |
| **Create Support Ticket** | `POST /hr-requests` | ✅ | ❌ |
| **View Own Tickets** | `GET /hr-requests` (filtered) | ✅ | ❌ |
| **View All Tickets Queue** | `GET /hr-requests` (full) | ❌ | ✅ |
| **Respond to Ticket** | `POST /hr-requests/{id}/respond` | ❌ | ✅ |
| **Upload Policy PDF** | `POST /upload` | ❌ | ✅ |
| **List All Documents** | `GET /documents` | ❌ | ✅ |
| **Activate / Deactivate PDF** | `DELETE /documents/{id}`, `POST /activate` | ❌ | ✅ |
| **Create Approved Knowledge** | `POST /hr-knowledge` | ❌ | ✅ |
| **Manage Knowledge Base** | `GET /hr-knowledge`, `DELETE /hr-knowledge/{id}` | ❌ | ✅ |

---

## 13. Email Notification Service

The email service (`backend/email_service.py`) provides real-time alerts without blocking API execution:

1. **Non-Blocking Guarantee**: All SMTP calls are wrapped in `try...except` blocks. If the SMTP server is down or unconfigured, the ticket creation or response **still succeeds**, logging a warning rather than failing the HTTP request.
2. **Log-Only Dev Mode**: Setting `EMAIL_LOG_ONLY=true` in `.env` prints formatted email notification summaries directly to the console terminal, enabling full development and testing without an active SMTP server.
3. **HTML + Plaintext Support**: Sends multi-part MIME emails containing styled responsive HTML cards with plaintext fallback.

---

## 14. Database Architecture

The system uses a clean separation between **Relational Metadata (SQLite)** and **Vector Embeddings (ChromaDB)**.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        RELATIONAL STORAGE (SQLite)                     │
├──────────────────────┬──────────────────────┬──────────────────────────┤
│ users.db             │ document_registry.db │ hr_requests.db           │
│ • id (PK)            │ • document_id (PK)   │ • request_id (PK)        │
│ • username           │ • document_name      │ • employee_id            │
│ • hashed_password    │ • version            │ • question               │
│ • role               │ • uploaded_at        │ • status (Pending/etc)   │
│ • created_at         │ • status (active/..) │ • hr_response            │
│                      │ • file_path          │ • resolved_at            │
├──────────────────────┴──────────────────────┴──────────────────────────┤
│ hr_knowledge.db                                                        │
│ • knowledge_id (PK), question, answer, source_request_id, status       │
└────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────┐
│                        VECTOR STORAGE (ChromaDB)                       │
├─────────────────────────────────────┬──────────────────────────────────┤
│ pdf_data Collection                 │ approved_hr_knowledge Collection │
│ • ID: doc_xxx_chunk_0               │ • ID: know_xxx                   │
│ • Embedding: [384d float vector]    │ • Embedding: [384d float vector] │
│ • Document: "Text chunk content..." │ • Document: "Q: ... A: ..."      │
│ • Metadata: {doc_id, page, status}  │ • Metadata: {knowledge_id, status│
└─────────────────────────────────────┴──────────────────────────────────┘
```

---

## 15. Backend API Reference

| Method | Endpoint | Auth / Role | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Public | Backend health check |
| `POST` | `/login` | Public | Authenticates credentials and issues signed JWT |
| `GET` | `/me` | Authenticated | Returns current user profile and role |
| `POST` | `/chat` | Authenticated | Main RAG endpoint (Rewriting $	o$ Hybrid Retrieval $	o$ LLM) |
| `POST` | `/reset` | Authenticated | Clears conversation memory for current user |
| `POST` | `/upload` | **HR Only** | Uploads, chunks, embeds, and indexes a new policy PDF |
| `GET` | `/documents` | **HR Only** | Lists all registered policy documents with version & status |
| `DELETE`| `/documents/{id}` | **HR Only** | Soft-deactivates a document and cascades review status |
| `POST` | `/documents/{id}/activate` | **HR Only** | Re-activates a deactivated document |
| `POST` | `/hr-requests` | **Employee Only**| Creates an escalated HR support ticket |
| `GET` | `/hr-requests` | Authenticated | Lists tickets (Employee sees own; HR sees all) |
| `GET` | `/hr-requests/{id}` | Authenticated | Gets ticket details with employee privacy protection |
| `POST` | `/hr-requests/{id}/respond` | **HR Only** | Resolves ticket and optionally creates approved knowledge |
| `POST` | `/hr-knowledge` | **HR Only** | Manually creates an approved knowledge item |
| `GET` | `/hr-knowledge` | **HR Only** | Lists all HR-approved knowledge base items |
| `DELETE`| `/hr-knowledge/{id}` | **HR Only** | Soft-deactivates an HR knowledge item |
| `POST` | `/hr-knowledge/{id}/activate` | **HR Only** | Re-activates an HR knowledge item |

---

## 16. Frontend UI/UX Implementation

The frontend is built with **React 19 and Vite**, featuring a responsive single-page interface styled with modern CSS.

### Key UI Features:
1. **Quick-Switch Role Login**: Fast one-click test credentials for `Employee` and `HR Admin`.
2. **Status Badges**:
   - `✅ Grounded Policy Answer` (Green box)
   - `⚠️ Insufficient Policy Context` (Amber box)
   - `⚠️ Conflicting Policy Information` (Red box)
   - `⏳ Service Temporarily Unavailable` (Gray box)
3. **Confidence Meter**: Displays percentage confidence (e.g. `91.5%`) exclusively for grounded answers.
4. **Source Chips**: Interactive chips displaying document title, version, and page number.
5. **Contextual "Ask HR" Escalation**: Automatically appears inside the response box when the status is `insufficient_context`.
6. **HR Admin Tabs**: Dedicated tabs for **Policy Documents**, **HR Request Queue**, and **Approved Knowledge Base**.

---

## 17. Testing & Evaluation Framework

### 1. Test Suites Overview

| Test File | Scope | Description |
| :--- | :--- | :--- |
| `test_phase1.py` | Unit / Integration | Basic document ingestion, vector storage, and query flow |
| `test_phase2.py` | Ingestion | Multi-PDF chunking and incremental indexing |
| `test_phase3.py` | Auth & RBAC | Password hashing, JWT validation, and role enforcement |
| `test_phase4.py` | Memory | Conversation history isolation and query rewriting |
| `test_phase5.py` | Ticketing | Ask HR request lifecycle and knowledge promotion |
| `test_phase6.py` | Email | Email service resilience and notification triggers |
| `test_phase7a.py` | Evaluation | Ground-truth dataset integrity and IR metric calculations |
| `test_phase7b.py` | Hybrid Search | Dense + BM25 + RRF retrieval validation |
| `test_20_scenarios.py` | End-to-End | 20 real-world employee multi-turn conversation scenarios |

### 2. Information Retrieval (IR) Evaluation Metrics (`evaluate_rag.py`)

Run the standalone 50-question benchmark:
```bash
python evaluate_rag.py --mode hybrid
```

| Metric | Empirical Score | Definition |
| :--- | :---: | :--- |
| **Recall@1** | **44.19%** | Relevant document chunk appears at Rank 1. |
| **Recall@3** | **51.16%** | Relevant chunk appears in the top 3 results. |
| **Recall@5** | **58.14%** | Relevant chunk appears in the top 5 results. |
| **MRR@5** | **48.53%** | Mean Reciprocal Rank ($rac{1}{	ext{rank}}$ of first relevant result). |
| **Context Precision@5** | **27.91%** | Proportion of retrieved top-5 chunks that are relevant. |
| **Insufficient Context Accuracy** | **100.0%** | Correct abstention on out-of-domain / unmentioned benefits. |
| **False Positive Answer Rate** | **0.0%** | Zero hallucinations on unsupported questions. |
| **Policy Priority Adherence** | **100.0%** | Official policy documents always prioritized over knowledge. |

---

## 18. Current Limitations & Edge Cases

1. **In-Memory Conversation History**: Conversation turns are stored in a Python dictionary `user_conversations`. Restarting the backend server clears chat history (though SQLite tickets and ChromaDB embeddings persist).
2. **Gemini Free-Tier Rate Limits**: The free tier of Gemini (`gemini-3.6-flash`) enforces 5 Requests Per Minute (RPM) and 20 Requests Per Day (RPD). Under burst loads, requests may wait on automated retry delays.
3. **Scanned PDF Limitations**: `PyPDFLoader` relies on digital text layers. Image-only scanned PDFs without OCR cannot be indexed without prior OCR preprocessing.
4. **Single-Node SQLite Concurrency**: SQLite is ideal for development and small deployments, but high concurrent write volume on ticketing will require PostgreSQL in large enterprises.

---

## 19. Future Roadmap

- [ ] **Persistent Chat Sessions**: Migrate conversation memory to PostgreSQL / Redis with multi-session history support.
- [ ] **Real-time Answer Streaming**: Implement Server-Sent Events (SSE) for word-by-word LLM token streaming.
- [ ] **Sensitive Topic Escalation Filter**: Dedicated regex/classifier layer to automatically route POSH, harassment, or whistleblowing inquiries directly to legal HR officers.
- [ ] **Enterprise Connectors**: Slack App and Microsoft Teams bot integrations.

---

## 20. Local Setup & Execution Guide

### Prerequisites
- **Python 3.10+**
- **Node.js 18+ & npm**
- **Google Gemini API Key** ([Get free key here](https://aistudio.google.com/))

### Step 1: Clone & Configure Environment

```bash
git clone <repository_url>
cd mini-rag-chatbot
```

Create `backend/.env` (copy from `backend/.env.example`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.6-flash
JWT_SECRET_KEY=super-secret-jwt-key-change-in-production
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=1440
RAG_MAX_DISTANCE_THRESHOLD=1.20
RAG_MIN_RELEVANCE_SCORE=0.40
RAG_RETRIEVAL_MODE=hybrid
EMAIL_NOTIFICATIONS_ENABLED=false
EMAIL_LOG_ONLY=true
```

### Step 2: Set Up Backend

```bash
cd backend
python -m venv venv

# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000
```
*Backend runs at: `http://127.0.0.1:8000`*

### Step 3: Set Up Frontend

```bash
cd ../frontend
npm install
npm run dev
```
*Frontend runs at: `http://127.0.0.1:5173`*

### Step 4: Login & Test
1. Open `http://localhost:5173` in your browser.
2. Click **"Quick: Employee"** and log in.
3. Ask: *"How many days of Earned Leave do employees get?"*
4. Ask a follow-up: *"Can it be carried forward?"*

---

## 21. Interview & Viva Preparation Guide

### 🎙️ The 2-Minute Project Elevator Pitch
> *"I built a production-inspired, policy-grounded HR RAG Assistant using FastAPI, React, ChromaDB, and Google Gemini. The core problem it solves is HR support overload and LLM hallucination in corporate policies.*
>
> *Instead of blindly passing user questions to an LLM, our system uses an Advanced Hybrid Retrieval pipeline combining dense vector embeddings via local SentenceTransformers with an in-memory BM25 lexical search and Reciprocal Rank Fusion. We enforce a zero-hallucination gate with subject-alignment filters—if a benefit like a gym discount or stock option isn't in the official policy, the system explicitly abstains with 0% confidence and triggers an 'Ask HR' escalation workflow.*
>
> *When HR resolves a ticket, they can promote their response into reusable approved knowledge, which is embedded into ChromaDB so future employees get immediate answers. The platform includes full RBAC, multi-document versioning, conversation rewriting, citation filtering, and an evaluation benchmark that achieves 100% abstention accuracy on unanswerable questions."*

---

### 📚 25 Common Viva Questions & Model Answers

#### 1. Why use RAG instead of fine-tuning an LLM for HR policies?
> Fine-tuning teaches a model style and tone, not reliable factual retrieval. Fine-tuned models still hallucinate, cannot cite page numbers, and require expensive re-training every time an HR policy changes. RAG grounds answers directly in up-to-date documents with verifiable citations and allows instant updates by simply replacing a PDF.

#### 2. What is an embedding?
> An embedding is a dense mathematical vector (an array of floating-point numbers, e.g., 384 dimensions) that captures the semantic meaning of a text string. Sentences with similar meanings have vectors that sit close to each other in high-dimensional vector space.

#### 3. Why did you choose `all-MiniLM-L6-v2` as your embedding model?
> It is lightweight (~90MB), runs fast on standard CPUs (~15ms), produces compact 384-dimensional vectors, and runs 100% locally offline. This ensures sensitive internal HR documents are never sent over the internet to third-party embedding providers.

#### 4. Why is ChromaDB used instead of a standard SQL database for text search?
> SQL databases excel at exact matches (`WHERE name = 'Leave'`) but cannot perform nearest-neighbor semantic search on high-dimensional vectors. ChromaDB provides optimized approximate nearest neighbor (ANN) search on dense vector embeddings.

#### 5. Why do we need chunking? Why not embed the entire PDF at once?
> Embedding an entire 30-page PDF averages all topics into a single vector, diluting specific details. Chunking splits documents into concise semantic units (e.g. 300 characters), allowing the vector search to pinpoint exact paragraphs (such as leave encashment limits) with high precision.

#### 6. Why did you choose `chunk_size = 300` and `chunk_overlap = 50`?
> HR policies consist of concise clauses and tables. A 300-character chunk isolates individual rules, while a 50-character overlap prevents sentences and numerical conditions from being severed across chunk boundaries.

#### 7. What is BM25 and why is it needed alongside vector search?
> BM25 is a probabilistic keyword ranking algorithm based on Term Frequency (TF) and Inverse Document Frequency (IDF). It is essential because vector search can miss exact corporate acronyms and alphanumeric codes (like `FORM 07`, `GSTN 27AAACU3728L1Z2`, or `15 MBPS`), which BM25 matches perfectly.

#### 8. What is Reciprocal Rank Fusion (RRF)?
> RRF is an algorithm for merging multiple ranked result lists (e.g. Dense and BM25) without normalizing scores. It uses the formula $\text{RRF Score} = \sum \frac{1}{k + \text{Rank}}$, prioritizing items that score well across both retrieval strategies.

#### 9. What is Reranking?
> After retrieving the top candidate chunks using fast initial search (Dense + BM25), a reranker performs deep cross-attention or token-level scoring between the query and each chunk to reorder the most relevant chunk to Rank 1.

#### 10. How do you prevent hallucinations when an employee asks about an unsupported benefit (e.g., gym membership)?
> We use a two-tier defense: (1) A **Subject Alignment Gate** in retrieval that drops chunks lacking the target subject, leading to 0 candidates; and (2) Strict LLM prompt rules instructing Gemini to abstain with a standard ungrounded message if evidence is absent.

#### 11. What is the difference between Retrieved Context, Relevant Context, and Grounded Answer?
> - **Retrieved Context**: The raw top-$k$ chunks returned by vector/BM25 search.
> - **Relevant Context**: Chunks that passed distance thresholds and subject alignment filtering.
> - **Grounded Answer**: An answer synthesized strictly from verified evidence without extrapolation.

#### 12. What is Query Rewriting and why is it needed?
> In multi-turn chat, users ask follow-ups like *"Can it be carried forward?"*. Query rewriting uses Gemini and conversation history to reformulate the prompt into a complete standalone search query: *"Can Earned Leave be carried forward?"*.

#### 13. How do you prevent conversation context contamination when a user switches topics?
> The query rewriter's prompt explicitly instructs the LLM to classify if a turn is a follow-up or a new topic. If a new topic is detected, all prior keywords are discarded.

#### 14. How does Role-Based Access Control (RBAC) work in your project?
> Endpoints use FastAPI dependency injection (`Depends(auth.require_hr)`). The backend decodes the user's signed JWT token, checks their `role` claim, and blocks unauthorized access with HTTP 403 Forbidden.

#### 15. What happens when an HR admin uploads a new version of an existing policy PDF?
> The system increments the version number ($v_2$), marks the old version chunks as `inactive` in SQLite and ChromaDB, marks linked HR knowledge as `pending_review`, and indexes only the new PDF's chunks.

#### 16. Why separate Policy Documents from the HR-Approved Knowledge Base?
> Formal policies come from legal/executive PDFs. Ad-hoc Q&A knowledge comes from everyday HR ticket resolutions. Keeping them in separate ChromaDB collections preserves the hierarchy: official policy PDFs always take precedence over supplemental Q&A items.

#### 17. What happens if the Gemini API is temporarily unavailable or rate-limited (429 / 503)?
> The backend parses the suggested retry delay from the error message, logs a rate limit warning, sleeps for the required duration, and retries up to 3 times before cleanly returning `status: "service_unavailable"`.

#### 18. How does the citation filtering mechanism work?
> `filter_supporting_citations` compares the generated answer tokens and numbers against each candidate chunk, returning only the specific documents and pages whose evidence actually appears in the final response.

#### 19. How is the confidence score calculated?
> It uses a multi-factor formula combining maximum vector similarity, substantive query token coverage in the chunks, and the number of supporting citations, calibrated between $0.80$ and $0.96$ for grounded answers, and strictly $0.0$ for abstentions.

#### 20. How does the "Ask HR" ticket escalation workflow function?
> When a query yields `insufficient_context`, the UI displays an "Ask HR" button. Clicking it creates a ticket in `hr_requests.db` and sends an email notification to the HR team.

#### 21. What information is stored in an HR support ticket?
> Ticket ID, employee ID/username, original question, rewritten search query, retrieved context chunks (if any), citations, status (`Pending`, `In Progress`, `Resolved`), HR response text, timestamps, and resolution time.

#### 22. What happens to linked HR knowledge when a policy document is deactivated?
> The backend executes a cascading update, changing the status of all knowledge items linked to that document from `approved` to `pending_review`, temporarily removing them from active search until HR re-verifies them.

#### 23. What metrics are used in your RAG evaluation framework?
> - **Recall@K**: Percentage of answerable questions where at least one ground-truth document chunk appears in the top-$K$.
> - **MRR (Mean Reciprocal Rank)**: Average of $\frac{1}{\text{rank}}$ of the first relevant result.
> - **Context Precision**: Ratio of relevant chunks among all retrieved candidates.
> - **Insufficient Context Accuracy**: Percentage of unanswerable questions correctly identified.

#### 24. How is user privacy protected in the ticketing system?
> The `GET /hr-requests/{id}` and `GET /hr-requests` endpoints inspect the requesting user's JWT ID. Employees can only view tickets where `employee_id == current_user['id']`. HR users can view the full queue.

#### 25. Is this project production-ready?
> It is an advanced, production-inspired prototype/MVP. To make it enterprise-ready, we would migrate conversation memory to Redis, replace SQLite with PostgreSQL, add streaming WebSockets, and integrate SSO (SAML/OAuth2).

---

*Last verified against codebase: September 23, 2026*
