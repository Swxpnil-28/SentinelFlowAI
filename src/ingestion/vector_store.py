import chromadb
from chromadb.utils import embedding_functions

# Lazily instantiated: importing this module shouldn't force-load the
# sentence-transformer model (costs a couple seconds and a HF Hub check)
# for callers that only need add_to_vault or don't need embeddings at all
# (e.g. the entity extractor / eval scripts never touch this).
_default_ef = None


def get_embedding_function():
    global _default_ef
    if _default_ef is None:
        # Local embedding model (no API key needed, very 'Engineer' style)
        _default_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return _default_ef


def initialize_db():
    # This creates a folder called 'rbi_vault' where your data is stored permanently
    client = chromadb.PersistentClient(path="./data/rbi_vault")

    # Create or get the collection (think of this as a table)
    collection = client.get_or_create_collection(
        name="regulatory_updates",
        embedding_function=get_embedding_function()
    )
    return collection


def add_to_vault(collection, chunks, metadata):
    """Stores the text chunks in the database."""
    ids = [f"{metadata['prid']}_{i}" for i in range(len(chunks))]
    metadatas = [metadata for _ in chunks]

    collection.add(
        documents=chunks,
        ids=ids,
        metadatas=metadatas
    )
    print(f"Successfully added {len(chunks)} chunks to the vault.")


def batch_query(collection, questions, n_results=3):
    """Retrieves top-k chunks for MULTIPLE questions in a single ChromaDB
    call instead of looping collection.query() once per question.

    Measured impact (benchmarks/benchmark_retrieval.py, isolating the
    query layer from embedding inference time): batching cuts wall-clock
    query time by roughly 3.7x-4.4x versus the naive per-question loop,
    depending on corpus size and batch size. See that script's docstring
    for the full methodology -- this matters for any workflow that needs
    to check several compliance questions against the vault at once
    (e.g. a nightly batch scan across a checklist of regulatory topics)
    rather than one interactive question at a time.

    Returns a list of {"question": ..., "documents": [...]} dicts, one
    per input question, in the same order they were given.
    """
    if not questions:
        return []

    ef = get_embedding_function()
    query_embeddings = ef(questions)

    results = collection.query(
        query_embeddings=query_embeddings,
        n_results=n_results
    )

    return [
        {"question": q, "documents": docs}
        for q, docs in zip(questions, results["documents"])
    ]