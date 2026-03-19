# AkadVerse — External Resources Puller
### Tier 5 Learning AI Tool | Microservice Port: `8007`

> An autonomous research agent that discovers, evaluates, and curates external
> academic study resources aligned to a student's specific course curriculum.
> Built with FastAPI, Google Gemini, Serper API, SQLite, and FAISS.

---

## Table of Contents

1. [What This Microservice Does](#what-this-microservice-does)
2. [Architecture Overview](#architecture-overview)
3. [Prerequisites](#prerequisites)
4. [Getting API Keys](#getting-api-keys)
5. [Installation](#installation)
6. [Running the Server](#running-the-server)
7. [API Endpoints](#api-endpoints)
   - [POST /discover-resources](#1-post-discover-resources)
   - [POST /ingest-resource](#2-post-ingest-resource)
   - [GET /search-resources](#3-get-search-resources)
8. [Testing with Swagger UI](#testing-with-swagger-ui)
9. [Example Test Inputs](#example-test-inputs)
10. [Understanding the Responses](#understanding-the-responses)
11. [Quality Gate Logic](#quality-gate-logic)
12. [Generated Files](#generated-files)
13. [Common Errors and Fixes](#common-errors-and-fixes)
14. [Project Structure](#project-structure)

---

## What This Microservice Does

This service is a **Tier 5 component** of the AkadVerse AI-first e-learning platform.
It operates inside the *My Learning* module and serves as an intelligent research
assistant for students and faculty.

Given a topic and course context, the service can:

- **Autonomously search the web** for relevant academic resources using Serper API
  (which wraps Google Search).
- **Scrape and extract** the full text content of each candidate page using a
  multi-strategy HTML parser.
- **Evaluate each resource** using Google Gemini, which acts as a university
  professor scoring the content against the student's actual course curriculum,
  level, and learning objectives.
- **Filter out low-quality content** through a relevance score quality gate.
- **Store approved resources** in a local SQLite database (metadata) and a
  FAISS vector index (for semantic search).
- **Serve stored resources** through a paginated query endpoint.

---

## Architecture Overview

```
User Request
    │
    ▼
Serper API (Google Search)
    │  returns candidate URLs
    ▼
Concurrent Web Scraper (requests + BeautifulSoup)
    │  extracts full text via 4-strategy extractor
    ▼
Gemini LLM Evaluator (curriculum-aware prompt)
    │  scores 0–100 against course context
    ▼
Quality Gate (score >= 70 for agent, >= 60 for manual)
    │  rejects low-quality content
    ▼
┌──────────────┬──────────────────┐
│  SQLite DB   │   FAISS Index    │
│  (metadata)  │ (semantic search)│
└──────────────┴──────────────────┘
    │
    ▼
JSON Response to caller
```

**Key design decisions:**
- SQLite is the **source of truth**. If FAISS indexing fails, the resource is still
  safely stored and the endpoint still returns success.
- Embedding models are **discovered dynamically** at runtime via `ListModels` — no
  hardcoded model names that break when Google deprecates them.
- A per-request **random jitter delay** (0.5–2.5s) is injected before each scrape
  to prevent server-side rate limiting when scraping the same domain concurrently.
- A **blocked domains list** (Medium, WSJ, FT, Bloomberg, etc.) skips known
  paywalled or anti-scrape sites before any network call is made.

---

## Prerequisites

- **Python 3.10 or higher**
- **pip** (Python package manager)
- A **Google Gemini API key** (free tier available)
- A **Serper API key** (free tier: 2,500 queries/month)
- Internet connection (for scraping and API calls)

> **Windows users:** All commands below work in the VS Code integrated terminal
> or Windows PowerShell. Use `python` instead of `python3` if needed.

---

## Getting API Keys

### Google Gemini API Key
1. Go to [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Sign in with a Google account.
3. Click **Create API Key**.
4. Copy the key and keep it safe — you will pass it as a form field in each request.

> The free tier gives you access to Gemini 2.5 Flash and sufficient quota
> for development and testing.

### Serper API Key
1. Go to [https://serper.dev](https://serper.dev)
2. Sign up for a free account.
3. Your API key is shown on the dashboard immediately after signup.
4. The free tier provides **2,500 Google Search queries per month** — more than
   enough for testing and moderate usage.

---

## Installation

### Step 1 — Clone or download the project

If you have the file directly, place `resource_puller.py` in a dedicated folder,
for example:

```
akadverse-external-resources-puller/
└── resource_puller.py
```

### Step 2 — (Recommended) Create a virtual environment

```bash
# Create the virtual environment
python -m venv venv

# Activate it — Windows
venv\Scripts\activate

# Activate it — macOS/Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install fastapi uvicorn requests beautifulsoup4 google-genai langchain-google-genai langchain-community faiss-cpu pydantic
```

> **Note on `faiss-cpu`:** If you are on a machine with a GPU and want faster
> vector search, you can install `faiss-gpu` instead. For development and testing,
> `faiss-cpu` works perfectly.

Full dependency list for reference:

| Package | Purpose |
|---|---|
| `fastapi` | Web framework for the API |
| `uvicorn` | ASGI server to run FastAPI |
| `requests` | HTTP client for scraping and Serper API calls |
| `beautifulsoup4` | HTML parser for content extraction |
| `google-genai` | Google Gemini SDK (generation + embeddings) |
| `langchain-google-genai` | LangChain wrapper for Gemini (used for structured output) |
| `langchain-community` | FAISS vector store integration |
| `faiss-cpu` | Local vector similarity search index |
| `pydantic` | Data validation and response schemas |

---

## Running the Server

From inside your project folder (with the virtual environment activated):

```bash
uvicorn resource_puller:app --host 127.0.0.1 --port 8007 --reload
```

**Expected startup output:**

```
[Startup] Initializing AkadVerse Resources Puller...
[DB] Database initialized successfully.
[DB Migration] Schema is up to date. No changes needed.
[Startup] Ready. Run with: uvicorn resource_puller:app --host 127.0.0.1 --port 8007 --reload
INFO:     Uvicorn running on http://127.0.0.1:8007 (Press CTRL+C to quit)
INFO:     Started reloader process
```

> If you see `[DB Migration] Added missing 'course_level' column` instead, that
> is also correct — it means you had a database from an older version and the
> migration ran successfully.

The server is now live. Do not close this terminal while testing.

---

## API Endpoints

### 1. `POST /discover-resources`

**What it does:** The autonomous research agent. You provide a topic and course
context; the agent searches Google via Serper, scrapes the top results, evaluates
each one with Gemini, and returns a batch of curated resources.

**Form fields:**

| Field | Required | Description | Example |
|---|---|---|---|
| `topic` | Yes | The specific topic to research | `Binary Search Trees` |
| `course_title` | Yes | Full name of the course | `Data Structures and Algorithms` |
| `course_level` | Yes | Academic level of the student | `300 level` |
| `learning_objectives` | Yes | What the student needs to learn | `Understand BST insertion, deletion, and traversal algorithms` |
| `google_api_key` | Yes | Your Gemini API key | `AIza...` |
| `serper_api_key` | Yes | Your Serper API key | `abc123...` |

**Success response (200 OK):**

```json
{
  "topic": "Binary Search Trees",
  "total_candidates_checked": 8,
  "total_approved": 3,
  "approved_resources": [
    {
      "url": "https://www.geeksforgeeks.org/...",
      "title": "Binary Search Tree - GeeksforGeeks",
      "topic": "Binary Search Trees",
      "course_context": { ... },
      "evaluation": {
        "is_relevant": true,
        "relevance_score": 88,
        "summary": "...",
        "justification": "..."
      }
    }
  ],
  "rejected_urls": [
    "https://some-site.com (rejected — score: 45/100)",
    "https://medium.com/... (skipped — domain 'medium.com' is paywalled or blocks scrapers)"
  ]
}
```

**Expected terminal output per approved resource:**
```
[Model] Using generative model: gemini-2.5-flash
[DB] Stored: 'Article Title' (score: 88)
[Embedding] Available embedding models: ['models/gemini-embedding-001', ...]
[FAISS] Indexed: 'Article Title' using models/gemini-embedding-001
[KAFKA MOCK] Published event 'resource.indexed' to the platform bus.
[Agent] Approved: 'Article Title' (score: 88)
```

---

### 2. `POST /ingest-resource`

**What it does:** Manual ingestion. You provide a specific URL you already found
and want evaluated and stored. Gemini scores it against your course context.
Uses a lower quality gate (60 instead of 70) since you are personally vouching
for the link.

**Form fields:**

| Field | Required | Description | Example |
|---|---|---|---|
| `url` | Yes | Direct link to the resource to evaluate | `https://www.geeksforgeeks.org/binary-search-tree-set-1-search-and-insertion/` |
| `topic` | Yes | The topic this resource relates to | `Binary Search Trees` |
| `course_title` | Yes | Full name of the course | `Data Structures and Algorithms` |
| `course_level` | Yes | Academic level of the student | `300 level` |
| `learning_objectives` | Yes | What the student needs to learn | `Understand BST insertion, deletion, and traversal` |
| `google_api_key` | Yes | Your Gemini API key | `AIza...` |

> **Note:** This endpoint does NOT require a Serper API key — it works with
> a URL you already have.

**Success response (200 OK):** A single `ScrapedResource` object (same structure
as one entry in `approved_resources` above).

**Rejection response (406 Not Acceptable):**
```json
{
  "detail": "Resource rejected. Score: 45/100. Reason: This page is a shallow overview..."
}
```

**Scrape failure response (400 Bad Request):**
```json
{
  "detail": "Failed to scrape URL: 403 Client Error: Forbidden..."
}
```

---

### 3. `GET /search-resources`

**What it does:** Queries the local database for previously stored and approved
resources matching a topic. Results are ranked by relevance score (highest first)
and support pagination.

**Query parameters:**

| Parameter | Required | Default | Description | Example |
|---|---|---|---|---|
| `topic` | Yes | — | Topic to search (partial match) | `Binary` |
| `limit` | No | `10` | Max results per page (1–50) | `5` |
| `offset` | No | `0` | Number of results to skip | `0` |

**Example request URL:**
```
GET http://127.0.0.1:8007/search-resources?topic=Binary+Search&limit=5&offset=0
```

**Success response (200 OK):**
```json
[
  {
    "id": 3,
    "topic": "Binary Search Trees",
    "url": "https://www.geeksforgeeks.org/...",
    "title": "Binary Search Tree - GeeksforGeeks",
    "score": 92,
    "course_level": "300 level"
  }
]
```

**No results response (404 Not Found):**
```json
{
  "detail": "No stored resources found for topic: 'quantum computing'."
}
```

---

## Testing with Swagger UI

FastAPI automatically generates an interactive testing interface. Once the server
is running, open your browser and go to:

```
http://127.0.0.1:8007/docs
```

You will see all three endpoints listed. To test any endpoint:

1. Click the endpoint name to expand it.
2. Click the **"Try it out"** button (top right of the endpoint card).
3. Fill in the form fields.
4. Click **"Execute"**.
5. The response appears below, along with the exact `curl` command that was sent.

> **Tip:** The Swagger UI is the fastest way to test without writing any code.
> Keep the terminal visible alongside the browser so you can see the server logs
> in real time as requests come in.

---

## Example Test Inputs

Use these exact inputs for a quick end-to-end verification that everything works.

### Test 1 — Autonomous Discovery

Run `/discover-resources` with:

| Field | Value |
|---|---|
| `topic` | `Dijkstra's Shortest Path Algorithm` |
| `course_title` | `Design and Analysis of Algorithms` |
| `course_level` | `300 level` |
| `learning_objectives` | `Understand how Dijkstra's algorithm works, its time complexity, and how to implement it using a priority queue` |
| `google_api_key` | Your key |
| `serper_api_key` | Your key |

**Expected result:** 3–5 approved resources with scores between 75 and 95.
The run takes 20–40 seconds because of the scrape jitter delays.

---

### Test 2 — Manual Ingestion

Run `/ingest-resource` with:

| Field | Value |
|---|---|
| `url` | `https://www.geeksforgeeks.org/dijkstras-shortest-path-algorithm-greedy-algo-7/` |
| `topic` | `Dijkstra's Shortest Path Algorithm` |
| `course_title` | `Design and Analysis of Algorithms` |
| `course_level` | `300 level` |
| `learning_objectives` | `Understand how Dijkstra's algorithm works, its time complexity, and how to implement it using a priority queue` |
| `google_api_key` | Your key |

**Expected result:** A full `ScrapedResource` JSON object with score 85+.

---

### Test 3 — Search Stored Resources

After running Tests 1 and 2, run `/search-resources` with:

| Parameter | Value |
|---|---|
| `topic` | `Dijkstra` |
| `limit` | `10` |
| `offset` | `0` |

**Expected result:** A list of stored resources ordered by score descending.

---

### Test 4 — Quality Gate Verification

Run `/ingest-resource` with a clearly off-topic URL:

| Field | Value |
|---|---|
| `url` | `https://www.bbc.com/sport` |
| `topic` | `Dijkstra's Shortest Path Algorithm` |
| `course_title` | `Design and Analysis of Algorithms` |
| `course_level` | `300 level` |
| `learning_objectives` | `Understand how Dijkstra's algorithm works` |
| `google_api_key` | Your key |

**Expected result:** `406 Not Acceptable` with a score well below 60 and a
justification explaining the content is unrelated.

---

## Understanding the Responses

### `rejected_urls` field explained

Every entry in `rejected_urls` has a reason suffix in parentheses:

| Suffix | Meaning |
|---|---|
| `(rejected — score: 45/100)` | Gemini evaluated it and scored it below the threshold |
| `(skipped — domain 'medium.com' is paywalled...)` | Blocked before any network call — known anti-scrape domain |
| `(scrape error: 403 Client Error)` | Site returned a 403 Forbidden response |
| `(scrape error: Read timed out)` | Page took longer than 20 seconds to respond |
| `(scrape error: insufficient text content)` | Page has no readable body text (login wall, redirect, JS-only) |
| `(eval error: ...)` | Gemini API call failed for this URL |
| `(storage error: database write failed)` | SQLite write failed — check disk space |

### Score thresholds

| Endpoint | Minimum passing score | Rationale |
|---|---|---|
| `/discover-resources` | 70 | Strict — the agent found the URL itself |
| `/ingest-resource` | 60 | Lenient — the user is personally vouching for the link |

### FAISS WARNING in terminal

If you see `[FAISS WARNING]` in the terminal but the endpoint still returns
`200 OK`, this is **expected non-fatal behaviour**. The resource was successfully
saved to SQLite (the source of truth) but could not be added to the semantic
search index. It will still appear in `/search-resources` results. The FAISS
warning does not indicate a failure from the caller's perspective.

---

## Quality Gate Logic

Gemini evaluates each resource against four criteria:

1. **Relevance** — Is the content directly about the topic?
2. **Academic rigour** — Is it a substantive article, not a shallow blog post or marketing page?
3. **Depth appropriateness** — Is the level of detail suitable for the stated course level?
4. **Lecturer recommendation** — Would a lecturer at this level actually recommend this?

Resources score below 70 if the content is a landing page, index page, off-topic,
or too shallow for the stated course level. Resources with `is_relevant: false`
are rejected regardless of their score.

---

## Generated Files

Running this service creates the following files and folders in your project
directory. **Do not commit these to version control** (they are in `.gitignore`):

| File/Folder | What it is |
|---|---|
| `akadverse_resources.db` | SQLite database storing all approved resource metadata |
| `akadverse_faiss_index/` | Folder containing the persisted FAISS vector index files |

To reset the service to a clean state (wipe all stored resources), simply delete
both of these:

```bash
# Windows
del akadverse_resources.db
rmdir /s /q akadverse_faiss_index

# macOS/Linux
rm akadverse_resources.db
rm -rf akadverse_faiss_index
```

---

## Common Errors and Fixes

**`ModuleNotFoundError: No module named 'google.genai'`**
```bash
pip install google-genai
```

**`ModuleNotFoundError: No module named 'faiss'`**
```bash
pip install faiss-cpu
```

**`401 Unauthorized` from Serper**
Your Serper API key is invalid or has expired. Log in to [serper.dev](https://serper.dev)
and verify your key on the dashboard.

**`429 Too Many Requests` from Serper**
You have exceeded your monthly free tier quota of 2,500 searches. Wait for the
monthly reset or upgrade your Serper plan.

**`Read timed out` in scrape errors**
The target website was slow or rate-limiting your IP. Re-run the same request
after a 1–2 minute wait. The jitter delay significantly reduces the frequency
of this error but cannot eliminate it entirely for heavily loaded servers.

**`Address already in use` on startup**
Port 8007 is already occupied. Either stop the other process or run on a
different port:
```bash
uvicorn resource_puller:app --host 127.0.0.1 --port 8008 --reload
```

**All resources rejected with score 35/100**
You are likely submitting a category/index page URL rather than a direct article.
Ensure your URL points to a full tutorial or article page, not a listing page.

---

## Project Structure

```
akadverse-external-resources-puller/
│
├── resource_puller.py          # Main microservice — all logic lives here
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .gitignore                  # Excludes DB, FAISS index, and secrets
│
├── akadverse_resources.db      # Generated on first run — DO NOT COMMIT
└── akadverse_faiss_index/      # Generated on first run — DO NOT COMMIT
    ├── index.faiss
    └── index.pkl
```

---

## Part of the AkadVerse Platform

This microservice is **Tier 5** in the AkadVerse AI architecture, operating
within the E-Learning module alongside:

- Notes Creator (Port 8008)
- Quiz Generator (Port 8009)
- Concept Explainer (Port 8010)
- Slides Creator (Port 8011)

All Tier 5 services communicate with the rest of the platform via Apache Kafka
event bus (simulated locally with FastAPI webhooks during development).

---

*AkadVerse AI Architecture — v1.0 | Built at Covenant University, Nigeria*