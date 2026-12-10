import os
import hashlib
import fitz
import docx
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = "/home/diego/local_ia/chroma_db"
RAG_DOCS_DIR = "/home/diego/local_ia/rag_docs"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(RAG_DOCS_DIR, exist_ok=True)

_client = None
_embed_fn = None


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client


def get_embedding_function():
    global _embed_fn
    if _embed_fn is None:
        _embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL,
            device="cpu"
        )
    return _embed_fn


def list_collections():
    client = get_client()
    return sorted([c.name for c in client.list_collections()])


def get_or_create_collection(name):
    clean_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in name.strip())
    if len(clean_name) < 3:
        clean_name = f"col_{clean_name}"
    client = get_client()
    return client.get_or_create_collection(
        name=clean_name,
        embedding_function=get_embedding_function()
    )


def delete_collection(name):
    client = get_client()
    client.delete_collection(name=name)


def extraer_texto_rag(ruta):
    ext = ruta.lower().split(".")[-1]
    if ext in ["txt", "md"]:
        with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    elif ext == "pdf":
        doc = fitz.open(ruta)
        paginas = []
        for idx, page in enumerate(doc, start=1):
            texto = page.get_text().strip()
            if texto:
                paginas.append(f"[Página {idx}]\n{texto}")
        return "\n\n".join(paginas)
    elif ext == "docx":
        doc = docx.Document(ruta)
        partes = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tabla in doc.tables:
            for fila in tabla.rows:
                celdas = [c.text.strip().replace("\n", " ") for c in fila.cells]
                if any(celdas):
                    partes.append(" | ".join(celdas))
        return "\n".join(partes)
    return ""


def dividir_en_chunks(texto, chunk_size=900, overlap=150):
    texto = " ".join(texto.split())
    if not texto:
        return []
    chunks = []
    inicio = 0
    longitud = len(texto)
    while inicio < longitud:
        fin = min(inicio + chunk_size, longitud)
        if fin < longitud:
            ultimo_espacio = texto.rfind(" ", inicio, fin)
            if ultimo_espacio > inicio + chunk_size // 2:
                fin = ultimo_espacio
        fragmento = texto[inicio:fin].strip()
        if fragmento:
            chunks.append(fragmento)
        if fin >= longitud:
            break
        inicio = max(fin - overlap, inicio + 1)
    return chunks


def indexar_archivo(collection_name, ruta_archivo, nombre_original=None, chunk_size=900, overlap=150):
    col = get_or_create_collection(collection_name)
    nombre = nombre_original or os.path.basename(ruta_archivo)
    texto = extraer_texto_rag(ruta_archivo)
    chunks = dividir_en_chunks(texto, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return 0

    file_hash = hashlib.md5(f"{collection_name}:{nombre}".encode("utf-8")).hexdigest()[:10]
    ids = [f"{file_hash}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": nombre, "chunk_index": i} for i in range(len(chunks))]

    col.upsert(ids=ids, documents=chunks, metadatas=metadatas)
    return len(chunks)


def listar_fuentes(collection_name):
    col = get_or_create_collection(collection_name)
    data = col.get(include=["metadatas"])
    conteo = {}
    for meta in data.get("metadatas", []):
        src = meta.get("source", "desconocido")
        conteo[src] = conteo.get(src, 0) + 1
    return conteo


def consultar_rag(collection_name, query, top_k=4):
    col = get_or_create_collection(collection_name)
    if col.count() == 0:
        return []
    res = col.query(
        query_texts=[query],
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"]
    )
    resultados = []
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        resultados.append({
            "text": doc,
            "source": meta.get("source", "desconocido"),
            "chunk_index": meta.get("chunk_index", 0),
            "distance": round(float(dist), 4)
        })
    return resultados
