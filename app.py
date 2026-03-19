import os
import uuid
import json
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec
import httpx
import PyPDF2
import pdfplumber
from pdf2image import convert_from_bytes
import docx
import io

load_dotenv()

# ── Config ──────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_AI_STUDIO_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-embeddings")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash")
EMBEDDING_MODEL = "gemini-embedding-2-preview"
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K = int(os.getenv("TOP_K", "5"))

FILES_RECORD = Path("data/files.json")
FILES_RECORD.parent.mkdir(parents=True, exist_ok=True)
IMAGES_DIR = Path("static/images")
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
DIAGRAM_PAGES_FILE = Path("data/diagram_pages.json")

# ── Initialize Clients ─────────────────────────────────
app = FastAPI(title="RAG System with Google Embedding 2")

genai_client = genai.Client(api_key=GOOGLE_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)


def get_index():
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(PINECONE_INDEX_NAME)


index = get_index()


# ── File Tracker ────────────────────────────────────────
def load_files_record() -> dict:
    if FILES_RECORD.exists():
        return json.loads(FILES_RECORD.read_text())
    return {}


def save_files_record(record: dict):
    FILES_RECORD.write_text(json.dumps(record, ensure_ascii=False, indent=2))


def load_diagram_pages() -> dict:
    if DIAGRAM_PAGES_FILE.exists():
        return json.loads(DIAGRAM_PAGES_FILE.read_text())
    return {}


# ── PDF Processing (per-page with images) ──────────────
def process_pdf_pages(content: bytes) -> list:
    """Returns list of dicts: {"page": int, "text": str, "image_path": str}"""
    doc_id = uuid.uuid4().hex[:12]
    img_dir = IMAGES_DIR / doc_id
    img_dir.mkdir(parents=True, exist_ok=True)

    # Convert all pages to images and save
    images = convert_from_bytes(content, dpi=150)
    image_paths = []
    for i, img in enumerate(images):
        rel_path = f"images/{doc_id}/page_{i + 1}.jpg"
        img.save(img_dir / f"page_{i + 1}.jpg", "JPEG", quality=80)
        image_paths.append(rel_path)

    # Try extracting text with pdfplumber (per page)
    page_texts = []
    has_text = False
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                page_texts.append(t)
                if t.strip():
                    has_text = True
    except Exception:
        page_texts = [""] * len(images)

    # If no text found, fallback to PyPDF2
    if not has_text:
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(content))
            page_texts = []
            for page in reader.pages:
                t = page.extract_text() or ""
                page_texts.append(t)
                if t.strip():
                    has_text = True
        except Exception:
            pass

    # If still no text, use Gemini Vision OCR
    if not has_text:
        page_texts = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            try:
                response = genai_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                        "Extract ALL text from this page image. Return only the text content in its original language, preserving paragraph structure. Do not add any commentary.",
                    ],
                )
                page_texts.append(response.text or "")
            except Exception:
                page_texts.append("")

    # Combine into result
    results = []
    for i in range(len(images)):
        text = page_texts[i] if i < len(page_texts) else ""
        img_path = image_paths[i] if i < len(image_paths) else ""
        results.append({"page": i + 1, "text": text, "image_path": img_path})

    return results


# ── Text Extraction (non-PDF) ──────────────────────────
def extract_text_plain(content: bytes, filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext in ("docx", "doc"):
        doc = docx.Document(io.BytesIO(content))
        return "\n".join(para.text for para in doc.paragraphs)

    try:
        return content.decode("utf-8", errors="ignore")
    except Exception:
        return content.decode("latin-1", errors="ignore")


# ── Chunking ───────────────────────────────────────────
def chunk_text(text: str) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP
    return chunks


# ── Embedding ──────────────────────────────────────────
def get_embeddings(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    embeddings = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSION,
            ),
        )
        embeddings.extend([e.values for e in result.embeddings])
    return embeddings


# ── API Endpoints ──────────────────────────────────────


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, detail="No filename provided")

    content = await file.read()
    ext = file.filename.lower().rsplit(".", 1)[-1] if "." in file.filename else ""

    # Build chunks with page info
    all_chunks = []  # list of {"text": str, "page": int, "image_path": str}

    if ext == "pdf":
        try:
            pages = process_pdf_pages(content)
        except Exception as e:
            raise HTTPException(502, detail=f"PDF processing error: {e}")

        for page_data in pages:
            if not page_data["text"].strip():
                continue
            page_chunks = chunk_text(page_data["text"])
            for chunk in page_chunks:
                all_chunks.append({
                    "text": chunk,
                    "page": page_data["page"],
                    "image_path": page_data["image_path"],
                })
    else:
        text = extract_text_plain(content, file.filename)
        if not text.strip():
            raise HTTPException(400, detail=f"Could not extract text from '{file.filename}'")
        for chunk in chunk_text(text):
            all_chunks.append({"text": chunk, "page": 0, "image_path": ""})

    if not all_chunks:
        raise HTTPException(400, detail=f"No text content found in '{file.filename}'")

    # Embed
    try:
        texts = [c["text"] for c in all_chunks]
        embeddings = get_embeddings(texts)
    except Exception as e:
        raise HTTPException(502, detail=f"Google Embedding API error: {e}")

    # Build vectors with image_path in metadata
    vectors = []
    for i, (chunk_data, embedding) in enumerate(zip(all_chunks, embeddings)):
        metadata = {
            "filename": file.filename,
            "chunk_index": i,
            "text": chunk_data["text"][:1000],
            "page": chunk_data["page"],
            "image_path": chunk_data["image_path"],
        }
        vectors.append({
            "id": f"doc_{uuid.uuid4().hex}",
            "values": embedding,
            "metadata": metadata,
        })

    # Upsert
    try:
        for i in range(0, len(vectors), 100):
            index.upsert(vectors=vectors[i : i + 100])
    except Exception as e:
        raise HTTPException(502, detail=f"Pinecone upsert error: {e}")

    # Track file
    record = load_files_record()
    record[file.filename] = {"chunks": len(all_chunks), "characters": sum(len(c["text"]) for c in all_chunks)}
    save_files_record(record)

    return {"message": f"Uploaded {file.filename}", "chunks": len(all_chunks)}


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[dict]] = []


@app.post("/api/chat")
async def chat(request: ChatRequest):
    # 1. Embed query
    query_embedding = get_embeddings([request.message], task_type="RETRIEVAL_QUERY")[0]

    # 2. Search Pinecone
    results = index.query(vector=query_embedding, top_k=TOP_K, include_metadata=True)

    # 3. Build context and collect images
    context_parts = []
    sources = []
    seen_images = set()

    for match in results.matches:
        if match.score > 0.3:
            meta = match.metadata
            context_parts.append(f"[{meta.get('filename', '?')} - Page {meta.get('page', '?')}]\n{meta.get('text', '')}")

            source = {
                "filename": meta.get("filename", "unknown"),
                "score": round(match.score, 3),
                "page": meta.get("page", 0),
            }

            img_path = meta.get("image_path", "")
            diagram_pages = load_diagram_pages()
            if img_path and img_path not in seen_images and diagram_pages.get(img_path, False):
                source["image_url"] = f"/{img_path}"
                seen_images.add(img_path)

            sources.append(source)

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant documents found in the database."

    system_prompt = f"""You are a helpful RAG assistant. Answer the user's question based on the provided context from their uploaded documents. If the context doesn't contain enough relevant information, say so honestly. Always cite which document and page the information comes from.

Context from documents:
{context}"""

    messages = [{"role": "system", "content": system_prompt}]
    if request.history:
        messages.extend(request.history[-10:])
    messages.append({"role": "user", "content": request.message})

    # 4. Stream from OpenRouter
    async def generate():
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": OPENROUTER_MODEL,
                    "messages": messages,
                    "max_tokens": 2048,
                    "stream": True,
                },
                timeout=60,
            ) as response:
                if response.status_code != 200:
                    error_body = await response.aread()
                    yield f"data: {json.dumps({'type': 'error', 'error': error_body.decode()})}\n\n"
                    return

                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                yield f"data: {json.dumps({'type': 'content', 'content': content})}\n\n"
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue

        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/stats")
async def get_stats():
    try:
        stats = index.describe_index_stats()
        return {"total_vectors": stats.total_vector_count}
    except Exception:
        return {"total_vectors": 0}


@app.get("/api/files")
async def list_files():
    return load_files_record()


@app.delete("/api/files/{filename}")
async def delete_file(filename: str):
    try:
        index.delete(filter={"filename": {"$eq": filename}})
        record = load_files_record()
        record.pop(filename, None)
        save_files_record(record)
        return {"message": f"Deleted {filename}"}
    except Exception as e:
        raise HTTPException(500, str(e))


# ── Serve Frontend ─────────────────────────────────────
app.mount("/", StaticFiles(directory="static", html=True), name="static")
