"""
AkadVerse — External Resources Puller (Autonomous Research Agent)
Tier 5 | Microservice Port: 8011
========================================================================
v2.0 — Original autonomous agent build:
  - CHANGE 1: Autonomous search layer via /discover-resources endpoint.
  - CHANGE 2: Curriculum-aware evaluator prompt (course title, level, objectives).
  - CHANGE 3: FAISS index persisted to disk; thread-safe writes.
  - CHANGE 4: SQLite context manager prevents connection leaks.
  - CHANGE 5: GET /search-resources with pagination.
  - CHANGE 6: Concurrent scraping with asyncio.gather.

v2.1 — Bug fixes applied after first round of live testing:
  - FIX 1 (Search Provider): Replaced deprecated duckduckgo_search with Serper API.
  - FIX 2 (Score Threshold): Split quality gates — 70 for agent, 60 for manual.
            Also bumped content preview from 2000 to 4000 characters.
  - FIX 3 (DB Schema): Added migrate_db() for safe course_level column migration.

v2.2 — Bug fixes applied after second round of live testing:
  - FIX 4 (Embedding Model): Replaced deprecated models/embedding-001 with
            models/text-embedding-004.
  - FIX 5 (Scraper Robustness): Added BLOCKED_DOMAINS set, realistic browser
            User-Agent headers, and 4-strategy content extractor.
  - FIX 6 (Stale Prompt Label): Made preview length label dynamic.

v2.3 — Bug fixes applied after third round of live testing:
  - FIX 7 (Embedding API Version): Replaced LangChain GoogleGenerativeAIEmbeddings
            (routes through deprecated v1beta endpoint) with direct google-genai SDK
            calls via get_valid_embedding_model() + _embed_texts_with_sdk().
            The google-genai SDK uses the stable v1 endpoint where
            text-embedding-004 is supported.
  - FIX 8 (Medium Subdomain Gap): Changed blocked domain check from exact equality
            to endswith() so all subdomains (e.g. max-beneke.medium.com) are caught.
  - FIX 9 (FAISS Non-Fatal): store_approved_resource now returns bool. FAISS
            failures log a warning but do not raise — DB write is source of truth.

v2.4 — Bug fixes applied after fourth round of live testing:
  - FIX 10 (ListModels Embedding Discovery): Added get_valid_embedding_model() which
            calls client.models.list() and picks the best available embedding model
            dynamically — same pattern as get_valid_model_name() for generative
            models. Prevents hardcoded model names from breaking when Google
            deprecates or renames models. Priority order mirrors capability ranking.
  - FIX 11 (Scrape Timeout / Rate Limiting): Concurrent scraping of the same domain
            (e.g. 8 GFG URLs at once) triggers server-side rate limiting and read
            timeouts. Added per-request random jitter (0.5–2.5s delay) before each
            scrape and bumped REQUEST_TIMEOUT from 10s to 20s to handle slow
            responses without failing legitimate pages.
  - FIX 12 (Prompt label + preview_length variable): prompt template and
            evaluate_resource() updated to pass preview_length so the label
            always matches actual content sent to Gemini.
"""

import os
import random                                    # FIX 11: For scrape jitter delays
import asyncio
import sqlite3
import requests
import threading
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Dict, List

from bs4 import BeautifulSoup
# Serper API replaces duckduckgo_search (FIX 1). No extra install needed.
from fastapi import FastAPI, HTTPException, Form, Query
from pydantic import BaseModel, Field

# Unified Google GenAI SDK — used for both generation and embeddings (FIX 7)
from google import genai

# LangChain — GoogleGenerativeAIEmbeddings intentionally NOT imported.
# FIX 7: It routes through the deprecated v1beta endpoint. We call the
# google-genai SDK directly for embeddings instead.
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings   # Used only for FAISS.load_local signature
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

# =========================================================
# CONSTANTS
# =========================================================

DB_PATH = "akadverse_resources.db"
FAISS_INDEX_PATH = "akadverse_faiss_index"        # Folder where FAISS saves its files to disk

# FIX 2: Two separate quality gates instead of one.
# The autonomous agent is strict (it found the URL itself, so it must be excellent).
# Manual ingestion is lenient (the user is personally vouching for the link).
MIN_AUTO_RELEVANCE_SCORE = 70                     # Gate for /discover-resources (autonomous agent)
MIN_MANUAL_RELEVANCE_SCORE = 60                   # Gate for /ingest-resource (user-submitted URL)

MAX_SEARCH_CANDIDATES = 8                         # How many URLs Serper fetches per discovery run

# FIX 11: Bumped from 10s to 20s. Some GFG pages are slow to respond and were
# timing out at 10s even without rate-limit pressure. 20s gives them room.
REQUEST_TIMEOUT = 20

# FIX 11: Jitter range in seconds injected before each concurrent scrape.
# Spreading requests over 0.5–2.5s looks like human browsing and prevents
# server-side rate limiting when hitting the same domain multiple times.
SCRAPE_JITTER_MIN = 0.5
SCRAPE_JITTER_MAX = 2.5

# FIX 2: Bumped from 2000 to 4000 characters so Gemini can judge depth properly.
CONTENT_PREVIEW_LENGTH = 4000

# Serper API endpoint (FIX 1)
SERPER_SEARCH_URL = "https://google.serper.dev/search"

# FIX 5 & 8: Domains that actively block scrapers or sit behind paywalls.
# FIX 8: The check uses str.endswith() so ALL subdomains are matched,
# e.g. "max-beneke.medium.com" correctly matches "medium.com".
BLOCKED_DOMAINS = {
    "medium.com",
    "wsj.com",
    "ft.com",
    "bloomberg.com",
    "thetimes.co.uk",
    "telegraph.co.uk",
}

# CHANGE 3: A threading lock guards all FAISS write operations to prevent
# race conditions when multiple requests arrive concurrently.
faiss_lock = threading.Lock()

# =========================================================
# PYDANTIC MODELS
# =========================================================

class CourseContext(BaseModel):
    """
    CHANGE 2: Carries curriculum-specific context so Gemini can evaluate
    resources against the student's actual course, not just generic quality.
    """
    course_title: str = Field(description="e.g. 'Data Structures and Algorithms'")
    course_level: str = Field(description="e.g. '300 level', 'Postgraduate', 'Year 2'")
    learning_objectives: str = Field(
        description="Brief description of what the student needs to learn, e.g. 'Understand Big-O notation and tree traversal algorithms'"
    )


class ResourceEvaluation(BaseModel):
    """Schema for Gemini's structured evaluation output."""
    is_relevant: bool = Field(description="True if the resource is highly relevant to the topic, False otherwise.")
    relevance_score: int = Field(description="A score from 0 to 100 indicating academic quality and curriculum alignment.")
    summary: str = Field(description="A concise 2-sentence summary of what this resource covers.")
    justification: str = Field(description="Why this resource is or is not recommended given the student's course level and objectives.")


class ScrapedResource(BaseModel):
    """Schema for a single approved resource."""
    url: str
    title: str
    topic: str
    course_context: CourseContext
    evaluation: ResourceEvaluation


class DiscoveryResult(BaseModel):
    """Schema for the batch response from the /discover-resources endpoint."""
    topic: str
    total_candidates_checked: int
    total_approved: int
    approved_resources: List[ScrapedResource]
    rejected_urls: List[str]


class StoredResourceRow(BaseModel):
    """Schema for a row returned from the /search-resources query endpoint."""
    id: int
    topic: str
    url: str
    title: str
    score: int
    course_level: str


# =========================================================
# CHANGE 4: DATABASE CONNECTION — Context Manager Pattern
# =========================================================

def init_db():
    """
    Creates the SQLite database and table on startup if they do not exist.
    Separating init from usage keeps startup logic clean.
    """
    try:
        with get_db_connection() as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS curated_resources (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic         TEXT    NOT NULL,
                    url           TEXT    NOT NULL UNIQUE,   -- UNIQUE prevents duplicate URLs
                    title         TEXT    NOT NULL,
                    score         INTEGER NOT NULL,
                    course_level  TEXT    NOT NULL,
                    metadata_json TEXT    NOT NULL
                )
            ''')
            conn.commit()
        print("[DB] Database initialized successfully.")
    except sqlite3.Error as e:
        # Log and re-raise so the server does not silently start with a broken DB
        print(f"[DB ERROR] Initialization failed: {e}")
        raise


def migrate_db():
    """
    FIX 3: Safe schema migration — adds the 'course_level' column to any
    existing database that was created before this column was introduced.

    SQLite does not support 'ADD COLUMN IF NOT EXISTS', so we read the
    existing column names first and only run the ALTER TABLE if the column
    is missing. This makes the migration completely safe to re-run on startup
    — it is a no-op if the column already exists.

    Without this fix, any database created by an earlier version of this
    service would throw: "no such column: course_level" on every query.
    """
    try:
        with get_db_connection() as conn:
            # Read the actual columns present in the table
            cursor = conn.execute("PRAGMA table_info(curated_resources)")
            existing_columns = [row["name"] for row in cursor.fetchall()]

            if "course_level" not in existing_columns:
                # Add the missing column with a sensible default for old rows
                conn.execute(
                    "ALTER TABLE curated_resources ADD COLUMN course_level TEXT NOT NULL DEFAULT 'Unknown'"
                )
                conn.commit()
                print("[DB Migration] Added missing 'course_level' column to existing database.")
            else:
                print("[DB Migration] Schema is up to date. No changes needed.")

    except sqlite3.Error as e:
        # Migration failure is serious — log it clearly but do not crash the server,
        # since reads that don't touch course_level would still work fine.
        print(f"[DB Migration WARNING] Could not apply migration: {e}")


@contextmanager
def get_db_connection():
    """
    CHANGE 4: Context manager for SQLite connections.
    Guarantees the connection is always closed — even if an exception fires
    mid-operation — preventing connection leaks.

    Usage:
        with get_db_connection() as conn:
            conn.execute(...)
    """
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row   # Allows column access by name: row["title"]
        yield conn
    except sqlite3.Error as e:
        # Roll back any partial writes on error to keep the DB consistent
        if conn:
            conn.rollback()
        print(f"[DB ERROR] {e}")
        raise
    finally:
        if conn:
            conn.close()


# =========================================================
# MODEL DISCOVERY — Generative + Embedding (FIX 7 & FIX 10)
# =========================================================

def get_valid_model_name(api_key_str: str) -> str:
    """
    Dynamically discovers the best available Gemini generative model
    by calling client.models.list(), then matching against a priority list.

    Falls back to 'gemini-1.5-flash' if discovery fails entirely.
    This prevents hardcoded model names from breaking when Google deprecates
    or renames models.
    """
    try:
        client = genai.Client(api_key=api_key_str)

        # Collect all model names, stripping the "models/" prefix
        all_models = [
            m.name.replace("models/", "")
            for m in client.models.list()
            if m.name
        ]

        # Try preferred generative models in order of capability vs cost
        priority_order = [
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-pro",
        ]
        for preferred in priority_order:
            if preferred in all_models:
                print(f"[Model] Using generative model: {preferred}")
                return preferred

        # Last resort: use whatever is available
        if all_models:
            print(f"[Model] Fallback to first available: {all_models[0]}")
            return all_models[0]

    except Exception as e:
        print(f"[Model WARNING] Generative model discovery failed ({e}). Defaulting to 'gemini-1.5-flash'.")

    return "gemini-1.5-flash"


def get_valid_embedding_model(api_key_str: str) -> str:
    """
    FIX 10 (your idea): Dynamically discovers the best available Gemini
    EMBEDDING model by calling client.models.list() and filtering for models
    that support the 'embedContent' method.

    This mirrors get_valid_model_name() but targets embedding models specifically.
    Prevents the service from crashing when Google deprecates a hardcoded model
    name — the service automatically selects the next best option.

    Falls back to 'models/text-embedding-004' if discovery fails.
    """
    try:
        client = genai.Client(api_key=api_key_str)

        # Collect models that explicitly support embedContent
        embedding_models = []
        for m in client.models.list():
            if not m.name:
                continue
            # supported_actions is a list of strings like ["embedContent", "generateContent"]
            supported = getattr(m, "supported_actions", []) or []
            if "embedContent" in supported:
                embedding_models.append(m.name)  # Keep full "models/..." prefix for SDK calls

        print(f"[Embedding] Available embedding models: {embedding_models}")

        # Prefer models in order of quality and recency
        priority_order = [
            "models/text-embedding-005",   # Future-proofing: use if it exists
            "models/text-embedding-004",   # Current recommended stable model
            "models/text-multilingual-embedding-002",
            "models/embedding-001",        # Legacy fallback only
        ]
        for preferred in priority_order:
            if preferred in embedding_models:
                print(f"[Embedding] Using embedding model: {preferred}")
                return preferred

        # Use whatever embedding model was found, if any
        if embedding_models:
            print(f"[Embedding] Fallback to first available: {embedding_models[0]}")
            return embedding_models[0]

    except Exception as e:
        print(f"[Embedding WARNING] Model discovery failed ({e}). Defaulting to 'models/text-embedding-004'.")

    # Hard fallback — known to work on the stable v1 endpoint via the SDK
    return "models/text-embedding-004"


# =========================================================
# FIX 7: FAISS HELPERS — Direct SDK Embeddings (v1 endpoint)
# =========================================================

def _embed_texts_with_sdk(texts: List[str], model_name: str, api_key_str: str) -> List[List[float]]:
    """
    FIX 7: Generates embedding vectors by calling the google-genai SDK directly.

    Why not LangChain's GoogleGenerativeAIEmbeddings?
    LangChain routes embedding requests through the deprecated v1beta Gemini
    endpoint, where text-embedding-004 is not available. The google-genai SDK
    uses the stable v1 endpoint automatically, where all current models work.

    Args:
        texts:       List of strings to embed.
        model_name:  Full model name e.g. 'models/text-embedding-004'.
        api_key_str: Google API key as plain string.

    Returns:
        List of embedding vectors (each vector is a list of floats).
    """
    client = genai.Client(api_key=api_key_str)
    vectors: List[List[float]] = []

    for text in texts:
        result = client.models.embed_content(
            model=model_name,
            contents=text
        )

        # Defensive validation: SDK typing may mark embeddings/values as optional,
        # so validate structure explicitly before indexing to avoid runtime crashes.
        embeddings = getattr(result, "embeddings", None)
        if not embeddings:
            raise ValueError(
                "Embedding API returned no embeddings. "
                f"Model='{model_name}', input_length={len(text)}"
            )

        first_embedding = embeddings[0]
        values = getattr(first_embedding, "values", None)
        if values is None:
            raise ValueError(
                "Embedding API returned an embedding with no vector values. "
                f"Model='{model_name}', input_length={len(text)}"
            )

        # Normalize to a plain Python List[float] for static typing and FAISS.
        try:
            vector = [float(v) for v in values]
        except (TypeError, ValueError) as conv_err:
            raise ValueError(
                "Embedding vector contains non-numeric or invalid values. "
                f"Model='{model_name}', input_length={len(text)}"
            ) from conv_err

        if not vector:
            raise ValueError(
                "Embedding API returned an empty vector. "
                f"Model='{model_name}', input_length={len(text)}"
            )

        vectors.append(vector)

    return vectors


def _build_or_update_faiss_index(
    new_doc: Document,
    embedding_model: str,
    api_key_str: str
) -> FAISS:
    """
    FIX 7: Builds or updates the on-disk FAISS index using pre-computed
    embedding vectors from the google-genai SDK.

    FAISS.from_embeddings() and add_embeddings() both accept raw float vectors,
    so we never need to go through LangChain's embedding wrapper at all.

    The faiss_lock must be held by the caller before invoking this function
    to prevent concurrent write corruption.

    Args:
        new_doc:         LangChain Document to add to the index.
        embedding_model: Full model name returned by get_valid_embedding_model().
        api_key_str:     Google API key.

    Returns:
        Updated FAISS index object (caller should save it to disk).
    """
    # Generate the embedding vector for this document
    vectors = _embed_texts_with_sdk([new_doc.page_content], embedding_model, api_key_str)
    if not vectors:
        raise ValueError("Embedding generation returned no vectors for the document.")

    new_vector = vectors[0]
    embedding_dim = len(new_vector)

    if os.path.exists(FAISS_INDEX_PATH):
        try:
            # FakeEmbeddings satisfies FAISS.load_local's required signature but
            # is never actually called — we inject pre-computed vectors directly.
            fake_embedder = FakeEmbeddings(size=embedding_dim)
            existing = FAISS.load_local(
                FAISS_INDEX_PATH,
                fake_embedder,
                allow_dangerous_deserialization=True
            )
            # Inject the new document with its pre-computed vector
            existing.add_embeddings(
                text_embeddings=[(new_doc.page_content, new_vector)],
                metadatas=[new_doc.metadata]
            )
            return existing
        except Exception as load_err:
            # If the existing index is corrupt or incompatible, start fresh
            # rather than propagating the error and losing the new document.
            print(
                f"[FAISS WARNING] Could not load existing index ({load_err}). "
                "Creating a fresh index for this document."
            )

    # No existing index — build one from scratch with the single new document
    # Provide a concrete embedder object to satisfy FAISS type expectations.
    fake_embedder = FakeEmbeddings(size=embedding_dim)
    index = FAISS.from_embeddings(
        text_embeddings=[(new_doc.page_content, new_vector)],
        embedding=fake_embedder,
        metadatas=[new_doc.metadata]
    )
    return index


# =========================================================
# FASTAPI APP
# =========================================================


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """
    FastAPI lifespan handler for startup/shutdown work.
    Replaces deprecated @app.on_event("startup") and ensures DB setup errors
    are surfaced clearly instead of failing silently.
    """
    print("[Startup] Initializing AkadVerse Resources Puller...")
    try:
        init_db()
        # FIX 3: Patch existing databases that predate the course_level column.
        migrate_db()
        print("[Startup] Ready. Run with: uvicorn resource_puller:app --host 127.0.0.1 --port 8011 --reload")
        yield
    except Exception as e:
        # Raise startup failures so service health checks fail fast and visibly.
        print(f"[Startup ERROR] Lifespan initialization failed: {e}")
        raise
    finally:
        print("[Shutdown] AkadVerse Resources Puller stopped.")

app = FastAPI(
    title="AkadVerse — External Resources Puller (Autonomous Agent)",
    description=(
        "Tier 5 Research Agent: Autonomously discovers, evaluates, and curates "
        "external study resources aligned to a student's curriculum."
    ),
    version="2.0",
    lifespan=lifespan
)


# =========================================================
# CHANGE 2: CURRICULUM-AWARE EVALUATOR PROMPT
# =========================================================

evaluator_prompt = PromptTemplate(
    template="""You are an experienced university professor evaluating a web resource
for a student enrolled in the following course:

  Course Title:        {course_title}
  Course Level:        {course_level}
  Learning Objectives: {learning_objectives}
  Topic Being Studied: {topic}

Your job is to decide whether the following scraped web content is a HIGH-QUALITY,
ACCURATE, and CURRICULUM-APPROPRIATE resource for this specific student.

Scraped Content Preview (first {preview_length} characters of the page body):
---
{content}
---

Evaluation criteria:
  - Is the content directly relevant to the topic AND the course level?
  - Is it academically rigorous (not a shallow blog post or marketing page)?
  - Is the depth appropriate for the stated course level?
  - Would a lecturer at this level recommend this to their students?

Provide a strict JSON evaluation. Be appropriately critical — reward depth,
accuracy, and curriculum alignment. Penalise shallow tutorials, marketing pages,
and content that does not match the stated course level.""",
    input_variables=[
        "course_title", "course_level", "learning_objectives",
        "topic", "content", "preview_length"   # FIX 12: preview_length keeps label in sync
    ]
)


# =========================================================
# CORE HELPER: Scrape a single URL (used by both endpoints)
# =========================================================

async def scrape_url(url: str) -> Dict[str, str]:
    """
    Fetches and parses a single URL in a thread pool executor so it does
    not block the async event loop during the network call.

    FIX 5:  Uses realistic browser headers and a 4-strategy content extractor:
              1. <article>  — editorial sites and blogs
              2. <main>     — documentation and university pages
              3. Largest <div> with 500+ chars — custom CMS layouts
              4. <p> tags   — universal fallback

    FIX 11: Injects a random jitter delay before each request to spread load
            across concurrent calls to the same domain, preventing server-side
            rate limiting that caused read timeouts in testing.

    Returns a dict with keys: title, full_text, content_preview.
    Raises an exception on failure — callers handle it gracefully.
    """
    def _blocking_scrape() -> Dict[str, str]:
        # FIX 11: Random jitter before the network call to avoid triggering
        # rate limits when multiple pages from the same domain are scraped
        # concurrently (e.g. 8 GeeksForGeeks URLs in one discover run).
        jitter = random.uniform(SCRAPE_JITTER_MIN, SCRAPE_JITTER_MAX)
        import time
        time.sleep(jitter)

        # FIX 5: Full browser impersonation headers to defeat basic bot detection
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Extract page title with graceful fallback
        title = (
            soup.title.string.strip()
            if soup.title and soup.title.string
            else "Untitled Resource"
        )

        full_text = ""

        # Strategy 1: <article> — most editorial and blog sites use this
        article_tag = soup.find("article")
        if article_tag:
            full_text = article_tag.get_text(separator=" ", strip=True)

        # Strategy 2: <main> — documentation sites and university pages
        if len(full_text) < 200:
            main_tag = soup.find("main")
            if main_tag:
                full_text = main_tag.get_text(separator=" ", strip=True)

        # Strategy 3: Largest content-heavy <div> — custom CMS layouts
        if len(full_text) < 200:
            best_div_text = ""
            for div in soup.find_all("div"):
                div_text = div.get_text(separator=" ", strip=True)
                if len(div_text) > len(best_div_text) and len(div_text) > 500:
                    best_div_text = div_text
            full_text = best_div_text

        # Strategy 4: <p> tags — universal last resort
        if len(full_text) < 200:
            full_text = " ".join(
                p.get_text(separator=" ") for p in soup.find_all("p")
            ).strip()

        if len(full_text) < 100:
            raise ValueError(
                "Page has insufficient text after all extraction strategies. "
                "Likely a redirect, login wall, or JavaScript-only page."
            )

        return {
            "title": title,
            "full_text": full_text,
            "content_preview": full_text[:CONTENT_PREVIEW_LENGTH]
        }

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _blocking_scrape)


# =========================================================
# CORE HELPER: Evaluate a single scraped resource with Gemini
# =========================================================

def evaluate_resource(
    content_preview: str,
    topic: str,
    context: CourseContext,
    api_key_str: str
) -> ResourceEvaluation:
    """
    Sends the scraped content preview to Gemini for curriculum-aligned scoring.
    Uses get_valid_model_name() for dynamic model selection (never hardcoded).
    Returns a ResourceEvaluation Pydantic object.
    """
    selected_model = get_valid_model_name(api_key_str)

    llm = ChatGoogleGenerativeAI(
        model=selected_model,
        api_key=api_key_str,
        temperature=0.1   # Near-zero for consistent, analytical grading
    )

    # Bind the LLM to produce structured output matching our Pydantic schema
    structured_llm = llm.with_structured_output(ResourceEvaluation, method="json_mode")

    prompt_text = evaluator_prompt.format(
        course_title=context.course_title,
        course_level=context.course_level,
        learning_objectives=context.learning_objectives,
        topic=topic,
        content=content_preview,
        # FIX 12: Pass actual preview size so the prompt label always matches
        # the content length Gemini is actually receiving.
        preview_length=CONTENT_PREVIEW_LENGTH
    )

    evaluation: ResourceEvaluation = structured_llm.invoke(prompt_text)  # type: ignore
    return evaluation


# =========================================================
# CORE HELPER: Persist an approved resource to DB + FAISS
# =========================================================

def store_approved_resource(
    resource: ScrapedResource,
    full_text: str,
    api_key_str: str
) -> bool:
    """
    Saves an approved resource to:
      1. SQLite   — primary metadata store (source of truth)
      2. FAISS    — semantic search index (best-effort, non-fatal)

    FIX 7:  Uses _build_or_update_faiss_index() which calls the google-genai
            SDK directly for embeddings, bypassing LangChain's v1beta routing.
    FIX 9:  FAISS is non-fatal. If FAISS indexing fails, a warning is logged
            and the function still returns True because the DB write succeeded.
    FIX 10: Embedding model is discovered dynamically via get_valid_embedding_model()
            rather than hardcoded, so model deprecations are handled automatically.

    Returns:
        True  — DB write succeeded (resource is safely stored).
        False — DB write itself failed (resource was NOT stored).
    """
    # -- Step 1: SQLite Storage (source of truth) --
    try:
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO curated_resources
                  (topic, url, title, score, course_level, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    resource.topic,
                    resource.url,
                    resource.title,
                    resource.evaluation.relevance_score,
                    resource.course_context.course_level,
                    resource.model_dump_json()
                )
            )
            conn.commit()
        print(f"[DB] Stored: '{resource.title}' (score: {resource.evaluation.relevance_score})")
    except sqlite3.Error as e:
        # DB failure is fatal — the resource was not persisted anywhere
        print(f"[DB ERROR] Failed to store '{resource.title}': {e}")
        return False

    # -- Step 2: FAISS Semantic Indexing (best-effort, FIX 7+9+10) --
    doc = Document(
        page_content=full_text,
        metadata={
            "url": resource.url,
            "title": resource.title,
            "topic": resource.topic,
            "course_level": resource.course_context.course_level,
        }
    )

    try:
        # FIX 10: Discover the best available embedding model at runtime
        embedding_model = get_valid_embedding_model(api_key_str)

        # FIX 7: Lock the full read-modify-write cycle for thread safety
        with faiss_lock:
            updated_index = _build_or_update_faiss_index(doc, embedding_model, api_key_str)
            updated_index.save_local(FAISS_INDEX_PATH)

        print(f"[FAISS] Indexed: '{resource.title}' using {embedding_model}")
        print("[KAFKA MOCK] Published event 'resource.indexed' to the platform bus.")

    except Exception as faiss_err:
        # FIX 9: FAISS failure is a warning, NOT a fatal error.
        # The resource is safely in SQLite. Log it clearly and return True.
        print(
            f"[FAISS WARNING] Could not index '{resource.title}': {faiss_err}. "
            "Resource is stored in DB but will not appear in semantic search until re-indexed."
        )

    return True


# =========================================================
# ENDPOINT 1 (Original): Ingest a single user-provided URL
# =========================================================

@app.post("/ingest-resource", response_model=ScrapedResource, tags=["Manual Ingestion"])
async def ingest_resource(
    url: str = Form(..., description="The direct URL to evaluate and store."),
    topic: str = Form(..., description="The academic topic this resource relates to."),
    course_title: str = Form(..., description="e.g. 'Operating Systems'"),
    course_level: str = Form(..., description="e.g. '300 level'"),
    learning_objectives: str = Form(..., description="What the student needs to learn from this topic."),
    google_api_key: str = Form(...)
):
    """
    Manual ingestion endpoint. Evaluates and stores a single URL
    provided by the user against their specific course curriculum.
    """
    context = CourseContext(
        course_title=course_title,
        course_level=course_level,
        learning_objectives=learning_objectives
    )

    # Step 1: Scrape
    try:
        scraped = await scrape_url(url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to scrape URL: {e}")

    # Step 2: Evaluate with Gemini (curriculum-aware)
    try:
        evaluation = evaluate_resource(
            scraped["content_preview"], topic, context, google_api_key
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI evaluation error: {e}")

    # Step 3: Quality gate — use the lenient threshold for manual ingestion.
    # The user is personally vouching for this URL, so we give it more benefit
    # of the doubt than an autonomously discovered link (FIX 2).
    if not evaluation.is_relevant or evaluation.relevance_score < MIN_MANUAL_RELEVANCE_SCORE:
        raise HTTPException(
            status_code=406,
            detail=(
                f"Resource rejected. Score: {evaluation.relevance_score}/100. "
                f"Reason: {evaluation.justification}"
            )
        )

    # Step 4: Store approved resource.
    # FIX 9: store_approved_resource returns bool. Only raise 500 if the DB
    # write itself failed. FAISS failures are logged internally as warnings
    # and do not surface as errors to the caller.
    resource = ScrapedResource(
        url=url,
        title=scraped["title"],
        topic=topic,
        course_context=context,
        evaluation=evaluation
    )

    try:
        db_success = store_approved_resource(resource, scraped["full_text"], google_api_key)
        if not db_success:
            raise HTTPException(
                status_code=500,
                detail="Resource passed evaluation but could not be saved to the database."
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected storage error: {e}")

    return resource


# =========================================================
# ENDPOINT 2 (CHANGE 1): Autonomous Discovery Agent
# =========================================================

@app.post("/discover-resources", response_model=DiscoveryResult, tags=["Autonomous Agent"])
async def discover_resources(
    topic: str = Form(..., description="The topic to autonomously research, e.g. 'Binary Search Trees'."),
    course_title: str = Form(..., description="e.g. 'Data Structures and Algorithms'"),
    course_level: str = Form(..., description="e.g. '300 level'"),
    learning_objectives: str = Form(..., description="What should the student understand after reading the resources?"),
    google_api_key: str = Form(...),
    # FIX 1: Serper API key replaces the broken duckduckgo_search package.
    # Get your free key at https://serper.dev — 2,500 free searches/month.
    serper_api_key: str = Form(..., description="Your Serper API key from serper.dev (free tier available).")
):
    """
    Autonomous Research Agent endpoint.

    The agent:
      1. FIX 1 — Uses Serper API (Google Search) to discover candidate URLs.
      2. Concurrently scrapes all candidates (asyncio.gather).
      3. Evaluates each one against the student's curriculum.
      4. Stores all approved resources and returns the full curated batch.
    """
    context = CourseContext(
        course_title=course_title,
        course_level=course_level,
        learning_objectives=learning_objectives
    )

    # -- Step 1: Autonomous URL Discovery via Serper API --
    # medium.com removed from query since it's in BLOCKED_DOMAINS (FIX 8).
    # programiz.com and cp-algorithms.com added as reliable CS sources.
    search_query = (
        f"{topic} {course_title} explained tutorial"
        f" site:geeksforgeeks.org OR site:wikipedia.org OR site:docs.python.org"
        f" OR site:cs.princeton.edu OR site:programiz.com OR site:cp-algorithms.com"
    )
    print(f"[Agent] Searching via Serper for: '{topic}' ({course_level})...")

    try:
        serper_response = requests.post(
            SERPER_SEARCH_URL,
            headers={
                "X-API-KEY": serper_api_key,
                "Content-Type": "application/json"
            },
            json={
                "q": search_query,
                "num": MAX_SEARCH_CANDIDATES
            },
            timeout=REQUEST_TIMEOUT
        )
        serper_response.raise_for_status()
        serper_data = serper_response.json()
        organic_results = serper_data.get("organic", [])

        if not organic_results:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Serper returned no results for topic: '{topic}'. "
                    "Try a broader search term, or check your Serper API key."
                )
            )

        candidate_urls = [r["link"] for r in organic_results if r.get("link")]
        print(f"[Agent] Serper found {len(candidate_urls)} candidate URLs.")

    except HTTPException:
        raise
    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response else 0
        if status_code == 401:
            raise HTTPException(status_code=401, detail="Invalid Serper API key. Check your key at serper.dev.")
        elif status_code == 429:
            raise HTTPException(status_code=429, detail="Serper API rate limit reached. Wait before retrying.")
        else:
            raise HTTPException(status_code=502, detail=f"Serper API HTTP error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search discovery failed: {e}")

    # -- Step 1b: FIX 8 — Filter blocked/paywalled domains before scraping --
    # Use endswith() so ALL subdomains are matched, not just "www." variants.
    # e.g. "max-beneke.medium.com".endswith(".medium.com") == True
    from urllib.parse import urlparse

    allowed_urls: List[str] = []
    pre_rejected: List[str] = []

    for candidate in candidate_urls:
        try:
            hostname = urlparse(candidate).netloc.lower()
            is_blocked = any(
                hostname == blocked or hostname.endswith(f".{blocked}")
                for blocked in BLOCKED_DOMAINS
            )
            if is_blocked:
                matched = next(
                    b for b in BLOCKED_DOMAINS
                    if hostname == b or hostname.endswith(f".{b}")
                )
                print(f"[Agent] Skipping blocked domain: {candidate}")
                pre_rejected.append(
                    f"{candidate} (skipped — domain '{matched}' is paywalled or blocks scrapers)"
                )
            else:
                allowed_urls.append(candidate)
        except Exception:
            pre_rejected.append(f"{candidate} (skipped — could not parse URL)")

    if not allowed_urls:
        return DiscoveryResult(
            topic=topic,
            total_candidates_checked=len(candidate_urls),
            total_approved=0,
            approved_resources=[],
            rejected_urls=pre_rejected
        )

    print(f"[Agent] {len(allowed_urls)} URLs passed domain filter. Scraping concurrently...")

    # -- Step 2: Concurrent Scraping with asyncio.gather --
    # FIX 11: Each scrape_url call now injects a random jitter delay internally
    # to spread requests and avoid server-side rate limiting timeouts.
    scrape_tasks = [scrape_url(u) for u in allowed_urls]
    scrape_results = await asyncio.gather(*scrape_tasks, return_exceptions=True)

    # -- Step 3: Evaluate and store each successfully scraped page --
    approved_resources: List[ScrapedResource] = []
    # Seed with pre-filtered blocked entries so they appear in the final report
    rejected_urls: List[str] = list(pre_rejected)

    for url, result in zip(allowed_urls, scrape_results):
        # Skip URLs where the scrape itself raised an exception
        if isinstance(result, BaseException):
            print(f"[Agent] Scrape failed for {url}: {result}")
            rejected_urls.append(f"{url} (scrape error: {result})")
            continue

        # Defensive type guard — gather(return_exceptions=True) can return mixed types
        if not isinstance(result, dict):
            print(f"[Agent] Scrape returned unexpected type for {url}: {type(result).__name__}")
            rejected_urls.append(f"{url} (scrape error: unexpected result type)")
            continue

        title = result.get("title")
        content_preview = result.get("content_preview")
        full_text = result.get("full_text")

        # Validate all required fields are present and are strings
        if not isinstance(title, str) or not isinstance(content_preview, str) or not isinstance(full_text, str):
            print(f"[Agent] Scrape payload missing required fields for {url}.")
            rejected_urls.append(f"{url} (scrape error: incomplete payload)")
            continue

        # Evaluate with curriculum-aware Gemini prompt
        try:
            evaluation = evaluate_resource(content_preview, topic, context, google_api_key)
        except Exception as e:
            print(f"[Agent] Evaluation failed for {url}: {e}")
            rejected_urls.append(f"{url} (eval error: {e})")
            continue

        # Quality gate — stricter threshold for autonomous discovery (FIX 2)
        if not evaluation.is_relevant or evaluation.relevance_score < MIN_AUTO_RELEVANCE_SCORE:
            print(f"[Agent] Rejected: {url} (score: {evaluation.relevance_score})")
            rejected_urls.append(f"{url} (rejected — score: {evaluation.relevance_score}/100)")
            continue

        resource = ScrapedResource(
            url=url,
            title=title,
            topic=topic,
            course_context=context,
            evaluation=evaluation
        )

        # FIX 9: store_approved_resource returns bool — True = DB succeeded.
        # FAISS warnings are logged internally and do not abort the batch.
        try:
            db_success = store_approved_resource(resource, full_text, google_api_key)
            if db_success:
                approved_resources.append(resource)
                print(f"[Agent] Approved: '{title}' (score: {evaluation.relevance_score})")
            else:
                print(f"[Agent] DB storage failed for {url}")
                rejected_urls.append(f"{url} (storage error: database write failed)")
        except Exception as e:
            print(f"[Agent] Unexpected storage error for {url}: {e}")
            rejected_urls.append(f"{url} (storage error: {e})")

    return DiscoveryResult(
        topic=topic,
        # total_candidates_checked reflects ALL Serper results including blocked ones
        total_candidates_checked=len(candidate_urls),
        total_approved=len(approved_resources),
        approved_resources=approved_resources,
        rejected_urls=rejected_urls
    )


# =========================================================
# ENDPOINT 3 (CHANGE 5): Query Stored Resources with Pagination
# =========================================================

@app.get("/search-resources", response_model=List[StoredResourceRow], tags=["Retrieval"])
async def search_resources(
    topic: str = Query(..., description="The topic to search for in stored resources."),
    limit: int = Query(default=10, ge=1, le=50, description="Max results to return per page."),
    offset: int = Query(default=0, ge=0, description="Number of results to skip (for pagination).")
):
    """
    CHANGE 5 — Query the curated resource database.

    Searches stored resources by topic (partial match), ranked by relevance
    score (highest first). Supports pagination via limit and offset parameters.

    Example: GET /search-resources?topic=binary+trees&limit=5&offset=0
    """
    try:
        with get_db_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, topic, url, title, score, course_level
                FROM curated_resources
                WHERE topic LIKE ?
                ORDER BY score DESC
                LIMIT ? OFFSET ?
                """,
                (f"%{topic}%", limit, offset)
            ).fetchall()

        if not rows:
            raise HTTPException(
                status_code=404,
                detail=f"No stored resources found for topic: '{topic}'."
            )

        # Convert sqlite3.Row objects to our Pydantic schema
        return [
            StoredResourceRow(
                id=row["id"],
                topic=row["topic"],
                url=row["url"],
                title=row["title"],
                score=row["score"],
                course_level=row["course_level"]
            )
            for row in rows
        ]

    except HTTPException:
        raise
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database query error: {e}")


# =========================================================
# Run: uvicorn resource_puller:app --host 127.0.0.1 --port 8011 --reload
# =========================================================