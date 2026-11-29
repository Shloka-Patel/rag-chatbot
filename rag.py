"""Core RAG pipeline: read -> chunk -> embed -> store -> retrieve -> answer."""

import os
import re
import time
from pathlib import Path

import chromadb
from google import genai
from google.genai import types
from pypdf import PdfReader


# ---------- Configuration ----------

EMBED_MODEL = "gemini-embedding-001"

CHAT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
]

# Absolute database path for local and cloud deployment
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = str(BASE_DIR / "chroma_db")

COLLECTION = "docs"

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(
        timeout=30_000,
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
)


# ---------- Step 1: Read ----------

def load_pdf(path):
    """Return extracted text with page numbers."""

    reader = PdfReader(path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": i + 1,
                "text": text
            })

    return pages


# ---------- Step 2: Chunk ----------

HEADING = re.compile(
    r"Semester\s*:\s*(\d)\s+"
    r"(?:(.{0,60}?(?:Courses|Specialisation))|(?=Page:))"
)


def chunk_pages(pages, source, size=800, overlap=150, min_chars=30):
    """Split pages into overlapping chunks with section labels."""

    chunks = []
    section = None

    for p in pages:

        text = " ".join(p["text"].split())
        headings = []

        for m in HEADING.finditer(text):

            kind = m.group(2)

            if not kind:
                previous = (
                    headings[-1][1]
                    if headings
                    else (section or "")
                )

                kind = (
                    "Specialisation courses"
                    if "Specialisation" in previous
                    else "Generic Core Courses"
                )

            if "Specialisation" in kind:
                kind += " (optional Honours/Minor track)"
            else:
                kind += " (main programme)"

            headings.append((
                m.start(),
                f"Semester {m.group(1)}, {kind}"
            ))

        start = 0

        while start < len(text):

            piece = text[start:start + size]

            for pos, name in headings:
                if pos < start + len(piece) // 2:
                    section = name

            if len(piece) >= min_chars:

                label = f"[Section: {section}] " if section else ""

                chunks.append({
                    "id": f"{source}-p{p['page']}-{start}",
                    "text": label + piece,
                    "source": source,
                    "page": p["page"],
                })

            if start + size >= len(text):
                break

            start += size - overlap

        if headings:
            section = headings[-1][1]

    return chunks


# ---------- Step 3: Embed ----------

def embed(texts, task, batch_size=20):
    """Convert text into Gemini embedding vectors."""

    vectors = []

    for i in range(0, len(texts), batch_size):

        batch = texts[i:i + batch_size]

        for attempt in range(5):

            try:
                result = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task
                    ),
                )

                break

            except Exception as err:

                if (
                    "429" in str(err)
                    or "RESOURCE_EXHAUSTED" in str(err)
                ):
                    print(
                        "Free-tier limit reached, "
                        "waiting 30 seconds..."
                    )
                    time.sleep(30)

                else:
                    raise

        else:
            raise RuntimeError(
                "Still rate-limited after 5 tries. "
                "Try again in a few minutes."
            )

        vectors.extend(
            emb.values for emb in result.embeddings
        )

        if i + batch_size < len(texts):
            time.sleep(1)

    return vectors


# ---------- Step 4: Store ----------

def get_collection():
    """Open the persistent ChromaDB collection."""

    print(f"Database path: {DB_DIR}")

    print(
        "SQLite database exists:",
        os.path.isfile(
            os.path.join(DB_DIR, "chroma.sqlite3")
        )
    )

    db = chromadb.PersistentClient(path=DB_DIR)

    collection = db.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )

    print(f"Collection name: {collection.name}")
    print(f"Total indexed chunks: {collection.count()}")

    return collection


# Exclude pages containing unnecessary personal details

SKIP_PAGES = {
    "Final-Placement-Brochure-2023-27-batch.pdf": [22],
}


def index_pdf(path, source=None):
    """Read, chunk, embed and store a PDF."""

    source = source or os.path.basename(path)

    pages = [
        p for p in load_pdf(path)
        if p["page"] not in SKIP_PAGES.get(source, [])
    ]

    chunks = chunk_pages(pages, source)

    if not chunks:
        return 0

    print(
        f"Embedding {len(chunks)} chunks from {source}..."
    )

    vectors = embed(
        [c["text"] for c in chunks],
        "RETRIEVAL_DOCUMENT"
    )

    collection = get_collection()

    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        metadatas=[
            {
                "source": c["source"],
                "page": c["page"]
            }
            for c in chunks
        ],
    )

    print(
        f"Database now contains "
        f"{collection.count()} chunks."
    )

    return len(chunks)


# ---------- Step 5: Retrieve ----------

def retrieve(question, k=4):
    """Retrieve the closest chunks using semantic similarity."""

    collection = get_collection()
    total_chunks = collection.count()

    # Avoid querying an empty database
    if total_chunks == 0:
        print("WARNING: ChromaDB collection is empty.")
        return []

    # Do not request more results than available
    k = min(k, total_chunks)

    q_vec = embed(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    res = collection.query(
        query_embeddings=[q_vec],
        n_results=k
    )

    hits = []

    for text, meta, dist in zip(
        res["documents"][0],
        res["metadatas"][0],
        res["distances"][0]
    ):

        hits.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(dist, 3)
        })

    print(f"Retrieved chunks: {len(hits)}")
    print(
        "Retrieved distances:",
        [h["distance"] for h in hits]
    )

    return hits


# ---------- Step 6: Generate ----------

MAX_DISTANCE = 0.40

PROMPT = """You are a helpful assistant for students of Symbiosis Institute of Technology, Pune.
Answer the question using ONLY the context below, which comes from college documents.
If the answer is not in the context, reply exactly: "I couldn't find that in the documents."
If the context answers only part of the question, give that part and say what may be missing.
The context may contain tables flattened into plain text. Each course row starts with codes
like "TE7692 0701230704" followed by the course title; "[Section: ...]" tells you which
"(main programme)" courses are what every student takes. "(optional Honours/Minor track)"
courses are extra, optional specialisation courses. When asked about a semester's courses,
list the main programme courses first, and mention specialisation courses only as optional extras.
Keep the answer short and clear. After each fact, cite its source like [file.pdf, p.3].

Context:
{context}

Question: {question}
Answer:"""


def generate(prompt, rounds=3):
    """Generate an answer using the available Gemini models."""

    for round_number in range(1, rounds + 1):

        for model in CHAT_MODELS:

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                if response.text:
                    return response.text

            except Exception as err:

                print(
                    f"[round {round_number}: "
                    f"{model} unavailable: "
                    f"{str(err)[:40]}...]"
                )

        if round_number < rounds:

            wait = 10 * round_number

            print(
                f"[all models busy, waiting "
                f"{wait} seconds before trying again]"
            )

            time.sleep(wait)

    return (
        "Sorry, the AI service is busy right now. "
        "Please try again in a minute."
    )


# ---------- Complete RAG Pipeline ----------

def answer(question, k=8):
    """Retrieve relevant chunks and generate a grounded answer."""

    if get_collection().count() == 0:
        return (
            "The document knowledge base is currently empty. "
            "Please contact the application administrator.",
            []
        )

    hits = retrieve(question, k)

    good = [
        h for h in hits
        if h["distance"] <= MAX_DISTANCE
    ]

    print(f"Relevant chunks after filtering: {len(good)}")

    if not good:
        return "I couldn't find that in the documents.", []

    context = "\n\n".join(
        f"[{h['source']}, p.{h['page']}]\n{h['text']}"
        for h in good
    )

    reply = generate(
        PROMPT.format(
            context=context,
            question=question
        )
    )

    return reply, good
