"""
SentinelFlow document extraction & compliance-query microservice.

Wraps the existing ingestion / entity-extraction / RAG pipeline behind a
FastAPI app so it can run as a standalone service (uvicorn) rather than
only inline inside the Streamlit dashboard process. This is the actual
implementation behind the "FastAPI document extraction microservice"
description -- previously that was just the Streamlit script calling
functions in-process; this gives it a real HTTP interface, request
validation, and a health endpoint a load balancer or orchestrator could
poll.

Run locally:  uvicorn src.api.service:app --reload --port 8000
Docs:         http://localhost:8000/docs  (FastAPI auto-generates this)
"""

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.ingestion.content_processor import clean_content, chunk_text, scrape_content
from src.nlp.entity_extractor import extract_entities, extract_entities_grouped

app = FastAPI(
    title="SentinelFlow Document Extraction Service",
    description="NLP microservice for parsing unstructured RBI/SEBI regulatory text: "
                "boilerplate-cleaning, chunking, financial entity extraction, and "
                "RAG-based compliance Q&A over the vector vault.",
    version="0.2.0",
)


# --- Request / response models -------------------------------------------

class ExtractRequest(BaseModel):
    text: str = Field(..., description="Raw or pre-cleaned document text to parse.")
    clean_first: bool = Field(
        True, description="If true, run RBI boilerplate cleaning before extraction."
    )


class ExtractResponse(BaseModel):
    cleaned_text_preview: str
    entity_count: int
    entities: dict
    chunks: List[str]


class ScrapeRequest(BaseModel):
    url: str = Field(..., description="RBI press release URL to scrape and parse.")


class QueryRequest(BaseModel):
    question: str


class BatchQueryRequest(BaseModel):
    questions: List[str] = Field(..., min_length=1)


class QueryResponse(BaseModel):
    question: str
    answer: str


# --- Endpoints -------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest):
    """Runs the document-extraction pipeline (boilerplate cleaning ->
    chunking -> financial entity extraction) on a raw text blob, without
    touching the vector store or the LLM. Useful for testing extraction
    quality on a single document, or for a caller that wants entities
    without doing a full ingest-and-embed.
    """
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")

    cleaned = clean_content(req.text) if req.clean_first else req.text
    chunks = chunk_text(cleaned)
    entities = extract_entities_grouped(cleaned)
    entity_count = sum(len(v) for v in entities.values())

    return ExtractResponse(
        cleaned_text_preview=cleaned[:300],
        entity_count=entity_count,
        entities=entities,
        chunks=chunks,
    )


@app.post("/scrape-and-extract", response_model=ExtractResponse)
def scrape_and_extract(req: ScrapeRequest):
    """Fetches a live RBI press release URL and runs the same extraction
    pipeline as /extract. Network access to rbi.org.in is required for
    this endpoint; /extract is the offline-testable equivalent.
    """
    text = scrape_content(req.url)
    if not text:
        raise HTTPException(status_code=502, detail="Failed to scrape or parse the given URL.")

    chunks = chunk_text(text)
    entities = extract_entities_grouped(text)
    entity_count = sum(len(v) for v in entities.values())

    return ExtractResponse(
        cleaned_text_preview=text[:300],
        entity_count=entity_count,
        entities=entities,
        chunks=chunks,
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Single-question RAG query against the regulatory vector vault.
    Requires GROQ_API_KEY to be set (calls out to Groq for generation).
    """
    try:
        from src.agents.compliance_agent import query_regulatory_knowledge
        answer = query_regulatory_knowledge(req.question)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Query failed: {e}")
    return QueryResponse(question=req.question, answer=answer)


@app.post("/query/batch", response_model=List[QueryResponse])
def query_batch(req: BatchQueryRequest):
    """Batched RAG query for multiple questions at once. Retrieval against
    the vector vault is done in a single ChromaDB call across all
    questions (see vector_store.batch_query) rather than one call per
    question -- this is the optimized retrieval path, measured in
    benchmarks/benchmark_retrieval.py. Generation still happens once per
    question, since Groq doesn't batch chat completions.
    """
    try:
        from src.agents.compliance_agent import query_regulatory_knowledge_batch
        results = query_regulatory_knowledge_batch(req.questions)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Batch query failed: {e}")
    return [QueryResponse(**r) for r in results]


@app.get("/vault/stats")
def vault_stats():
    try:
        from src.ingestion.vector_store import initialize_db
        collection = initialize_db()
        return {"chunk_count": collection.count()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Vault unavailable: {e}")
