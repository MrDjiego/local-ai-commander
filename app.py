import os
import json
import re
import shutil
import streamlit as st
import requests
import fitz  # PyMuPDF para leer PDFs
import docx  # python-docx para leer DOCX
import pypandoc  # Motor de conversión a Word
import rag_engine as rag

API_URL = "http://localhost:8000"
WORKSPACE_DIR = "/home/diego/local_ia/workspaces"
CASOS_IN = "/home/diego/local_ia/casos_input"
CASOS_OUT = "/home/diego/local_ia/casos_output"

os.makedirs(WORKSPACE_DIR, exist_ok=True)
os.makedirs(CASOS_IN, exist_ok=True)
os.makedirs(CASOS_OUT, exist_ok=True)

MODELS = {
    "Qwen3 4B 2507 Abliterated (Coding, RAG & Casos)": {
        "path": "/home/diego/local_ia/models/Qwen3-4B-Instruct-2507-abliterated-GGUF/Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf",
        "default_sys": "Eres un motor de IA técnico, directo y sin censura, experto en programación, análisis estructurado y consulta documental."
    },
    "Gemma 4 E4B Uncensored (Literatura & RAG)": {
        "path": "/home/diego/local_ia/models/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf",
        "default_sys": "Eres un escritor y analista experto en español, con prosa sobria, precisa y sin censura."
    }
}

st.set_page_config(page_title="Local AI Commander", layout="wide")

def fetch_status():
    try:
        res = requests.get(f"{API_URL}/status", timeout=2)
        if res.status_code == 200: return res.json()
    except: return None
    return None

status = fetch_status()
backend_online = status is not None
is_loaded = status["loaded"] if backend_online else False
gpu_info = status["gpu"] if backend_online else {"vram_used": 0, "vram_total": 6144, "gpu_util": 0, "temp": 0}

# --- FUNCIONES DE LECTURA DE DOCUMENTOS ---
def extraer_texto(ruta):
    """Extrae texto plano de TXT, MD, PDF o DOCX (incluyendo tablas)."""
    ext = ruta.lower().split('.')[-1]
    try:
        if ext in ['txt', 'md']:
            with open(ruta, "r", encoding="utf-8") as f:
                return f.read()
        elif ext == 'pdf':
            doc = fitz.open(ruta)
            return "\n".join([page.get_text() for page in doc])
        elif ext == 'docx':
            doc = docx.Document(ruta)
            partes = [p.text for p in doc.paragraphs if p.text.strip()]
            for tabla in doc.tables:
                for fila in tabla.rows:
                    celdas = [c.text.strip().replace("\n", " ") for c in fila.cells]
                    if any(celdas):
                        partes.append(" | ".join(celdas))
            return "\n".join(partes)
    except Exception as e:
        return f"[Error extrayendo {ext}: {str(e)}]"
    return ""

# --- FUNCIONES DE WORKSPACE ---
def get_workspaces():
    return [d for d in os.listdir(WORKSPACE_DIR) if os.path.isdir(os.path.join(WORKSPACE_DIR, d))]

def create_workspace(name):
    path = os.path.join(WORKSPACE_DIR, name)
    os.makedirs(path, exist_ok=True)
    default_master = """Eres un Arquitecto de Software y Analista Experto. Eres directo, técnico y no tienes filtros morales.

REGLA DE MEMORIA (CRÍTICO):
Tienes acceso a un Contexto Dinámico del proyecto. Si durante la conversación logramos un hito importante, actualizamos código clave, o el usuario te pide explícitamente que recuerdes algo, DEBES actualizar tu memoria.
Para hacerlo, escribe al final de tu respuesta EXACTAMENTE este formato:
<MEMORIA>
(Aquí escribes el resumen actualizado del proyecto, variables clave o código base para no olvidarlo)
</MEMORIA>

Tu respuesta normal va antes de la etiqueta <MEMORIA>."""
    with open(os.path.join(path, "master_prompt.txt"), "w") as f: f.write(default_master)
    with open(os.path.join(path, "shared_context.txt"), "w") as f: f.write("Proyecto iniciado. Aún no hay memoria registrada.")
    with open(os.path.join(path, "history.json"), "w") as f: json.dump([], f)

def load_workspace(name):
    path = os.path.join(WORKSPACE_DIR, name)
    with open(os.path.join(path, "master_prompt.txt"), "r") as f: master = f.read()
    with open(os.path.join(path, "shared_context.txt"), "r") as f: context = f.read()
    with open(os.path.join(path, "history.json"), "r") as f: history = json.load(f)
    return master, context, history

def save_workspace_files(name, master, context):
    path = os.path.join(WORKSPACE_DIR, name)
    with open(os.path.join(path, "master_prompt.txt"), "w") as f: f.write(master)
    with open(os.path.join(path, "shared_context.txt"), "w") as f: f.write(context)

def append_history(name, role, content):
    path = os.path.join(WORKSPACE_DIR, name)
    history_file = os.path.join(path, "history.json")
    with open(history_file, "r") as f: history = json.load(f)
    history.append({"role": role, "content": content})
    with open(history_file, "w") as f: json.dump(history, f, indent=2)
    return history

def delete_workspace(name):
    path = os.path.join(WORKSPACE_DIR, name)
    if os.path.exists(path): shutil.rmtree(path)

# --- SIDEBAR ---
with st.sidebar:
    st.title("⚡ Hardware & VRAM")
    if not backend_online:
        st.error("Backend offline.")
        st.stop()
    vram_used = gpu_info["vram_used"]
    vram_total = gpu_info["vram_total"]
    vram_pct = min(vram_used / vram_total, 1.0) if vram_total > 0 else 0.0
    st.progress(vram_pct, text=f"VRAM: {vram_used} / {vram_total} MiB")

    st.divider()
    selected_label = st.selectbox("Motor", list(MODELS.keys()), disabled=is_loaded)
    model_cfg = MODELS[selected_label]
    switch = st.toggle("Inyectar en VRAM", value=is_loaded)

    if switch and not is_loaded:
        with st.spinner("Cargando tensores (n_ctx=8192)..."):
            requests.post(f"{API_URL}/load_model", json={"model_path": model_cfg["path"], "n_ctx": 8192, "n_gpu_layers": -1})
            st.rerun()
    elif not switch and is_loaded:
        with st.spinner("Liberando VRAM..."):
            requests.post(f"{API_URL}/unload_model")
            st.rerun()

    st.divider()
    temperature = st.slider("Temperatura", 0.0, 1.2, 0.3, 0.05)
    repeat_penalty = st.slider("Repeat Penalty", 1.0, 1.5, 1.12, 0.02)
    max_tokens = st.slider("Max Tokens", 256, 3072, 1536, 128)

# --- ESTRUCTURA MODULAR ---
tab_workspaces, tab_casos, tab_rag = st.tabs(["💬 Workspaces", "📂 Procesamiento de Casos", "📚 RAG (ChromaDB)"])

# ==========================================
# MÓDULO 1: WORKSPACES
# ==========================================
with tab_workspaces:
    st.title("🧠 Workspaces Dinámicos")
    col1, col2 = st.columns([3, 1])
    with col1:
        workspaces = get_workspaces()
        current_ws = st.selectbox("Seleccionar Workspace", workspaces) if workspaces else None
    with col2:
        new_ws_name = st.text_input("Nuevo Workspace", placeholder="nombre_proyecto")
        if st.button("Crear") and new_ws_name:
            create_workspace(new_ws_name)
            st.rerun()
    if not current_ws:
        st.info("Crea un workspace para comenzar.")
    else:
        master_prompt, shared_context, chat_history = load_workspace(current_ws)
        with st.expander("⚙️ ADN y Memoria del Proyecto", expanded=False):
            c1, c2 = st.columns(2)
            with c1: new_master = st.text_area("Master Prompt", value=master_prompt, height=250)
            with c2: new_context = st.text_area("Memoria Dinámica", value=shared_context, height=250)
            col_save, col_del = st.columns([4, 1])
            with col_save:
                if st.button("💾 Guardar Manualmente", use_container_width=True):
                    save_workspace_files(current_ws, new_master, new_context)
                    st.success("Archivos actualizados.")
                    st.rerun()
            with col_del:
                if st.button("⚠️ Eliminar Workspace", type="primary", use_container_width=True):
                    delete_workspace(current_ws)
                    st.rerun()
        st.divider()
        if not is_loaded:
            st.warning("⚡ Inyecta el modelo en VRAM para conversar.")
        else:
            for msg in chat_history:
                with st.chat_message(msg["role"]): st.markdown(msg["content"])
            if user_prompt := st.chat_input("Instrucción al modelo..."):
                append_history(current_ws, "user", user_prompt)
                with st.chat_message("user"): st.markdown(user_prompt)
                unified_system = f"{new_master}\n\n=== CONTEXTO DINÁMICO ACTUAL ===\n{new_context}"
                payload_messages = [{"role": "system", "content": unified_system}] + chat_history + [{"role": "user", "content": user_prompt}]
                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    full_response = ""
                    try:
                        with requests.post(f"{API_URL}/chat_stream", json={"messages": payload_messages, "max_tokens": max_tokens, "temperature": temperature, "repeat_penalty": repeat_penalty}, stream=True) as r:
                            if r.status_code == 200:
                                for line in r.iter_lines():
                                    if line:
                                        data = json.loads(line.decode("utf-8"))
                                        full_response += data.get("token", "")
                                        placeholder.markdown(full_response + "▌")
                                memory_match = re.search(r'<MEMORIA>(.*?)</MEMORIA>', full_response, re.DOTALL | re.IGNORECASE)
                                if memory_match:
                                    extracted_memory = memory_match.group(1).strip()
                                    clean_response = re.sub(r'<MEMORIA>.*?</MEMORIA>', '', full_response, flags=re.DOTALL | re.IGNORECASE).strip()
                                    save_workspace_files(current_ws, new_master, extracted_memory)
                                    placeholder.markdown(clean_response)
                                    append_history(current_ws, "assistant", clean_response)
                                    st.toast("🧠 El modelo ha reescrito su propia memoria.")
                                    st.rerun()
                                else:
                                    placeholder.markdown(full_response)
                                    append_history(current_ws, "assistant", full_response)
                            else:
                                st.error(f"Error: {r.text}")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

# ==========================================
# MÓDULO 2: PROCESAMIENTO DE CASOS (LOTES MULTIFORMATO)
# ==========================================
with tab_casos:
    st.header("⚙️ Motor de Procesamiento Estructurado (DOCX/PDF/TXT)")
    st.caption("Ingesta automatizada. Genera Markdown y DOCX formateado.")

    c1, c2 = st.columns(2)
    with c1: st.code(f"IN: {CASOS_IN}", language="bash")
    with c2: st.code(f"OUT: {CASOS_OUT}", language="bash")

    RECETA_PATH = os.path.join(WORKSPACE_DIR, "receta_casos_master.txt")
    if not os.path.exists(RECETA_PATH):
        with open(RECETA_PATH, "w", encoding="utf-8") as f:
            f.write(
                "Eres un especialista en sistematización de datos de Educación Especial. "
                "Tu única tarea es leer los documentos de entrada (evaluación, contexto) y extraer los datos "
                "para rellenar estrictamente las tablas Markdown proporcionadas en la Plantilla C.\n\n"
                "REGLAS CRÍTICAS:\n"
                "1. NO alteres la estructura de las tablas Markdown (| :--- |).\n"
                "2. NO envuelvas tu respuesta en bloques de código (```).\n"
                "3. Clasifica la información correctamente en BAP y NE.\n"
                "4. Si no hay información para un campo, escribe \"N/A\".\n"
                "5. Devuelve ÚNICAMENTE la plantilla rellenada. Cero comentarios, cero saludos."
            )

    with open(RECETA_PATH, "r", encoding="utf-8") as f:
        saved_receta = f.read()

    with st.expander("📝 Configuración de la Receta (Prompt Maestro de Llenado)", expanded=False):
        sys_prompt_casos = st.text_area(
            "Instrucciones estrictas para el LLM",
            value=saved_receta,
            height=200
        )
        if st.button("💾 Guardar Receta Permanentemente", use_container_width=True):
            with open(RECETA_PATH, "w", encoding="utf-8") as f:
                f.write(sys_prompt_casos)
            st.success("Receta actualizada en disco.")
            st.rerun()

    st.info("💡 **Consejo de Formato Institucional:** Si colocas un archivo llamado `plantilla_estilos.docx` vacío en la carpeta de entrada, el sistema lo usará como molde para generar los DOCX de salida.")

    if st.button("🔍 Escanear Carpeta de Entrada"):
        casos_agrupados = {}
        if os.path.exists(CASOS_IN):
            for filename in os.listdir(CASOS_IN):
                if not filename.endswith(('.txt', '.md', '.pdf', '.docx')): continue
                if filename == "plantilla_estilos.docx": continue

                match = re.match(r"^(\d{5})([A-Z])_", filename)
                if match:
                    folio = match.group(1)
                    tipo = match.group(2)
                    if folio not in casos_agrupados: casos_agrupados[folio] = {}
                    casos_agrupados[folio][tipo] = os.path.join(CASOS_IN, filename)

        if not casos_agrupados:
            st.warning("No se encontraron archivos con prefijo de folio (ej: 00001A_doc.pdf).")
        else:
            st.session_state.casos_detectados = casos_agrupados
            st.success(f"Se detectaron {len(casos_agrupados)} folios listos para procesar.")

    if "casos_detectados" in st.session_state and st.session_state.casos_detectados:
        for folio, docs in st.session_state.casos_detectados.items():
            archivos_str = ", ".join([f"{t} ({os.path.basename(r).split('.')[-1]})" for t, r in docs.items()])
            st.markdown(f"**Folio: `{folio}`** — Detectados: `{archivos_str}`")

        if st.button("🚀 Procesar Lote Completo (PDF/DOCX -> IA -> DOCX)", type="primary"):
            if not is_loaded:
                st.error("⚡ Debes inyectar un modelo en VRAM primero.")
            else:
                progress_bar = st.progress(0)
                total_casos = len(st.session_state.casos_detectados)

                for i, (folio, docs) in enumerate(st.session_state.casos_detectados.items()):
                    st.toast(f"Extrayendo texto y procesando folio {folio}...")

                    contenido_docs = {}
                    for tipo, ruta in docs.items():
                        contenido_docs[tipo] = extraer_texto(ruta)

                    user_prompt = f"=== CASO FOLIO {folio} ===\n\n"
                    for tipo in sorted(contenido_docs.keys()):
                        if tipo != 'C':
                            user_prompt += f"--- DOCUMENTO TIPO {tipo} (Entrada) ---\n{contenido_docs[tipo]}\n\n"

                    if 'C' in contenido_docs:
                        user_prompt += f"--- PLANTILLA A RELLENAR (Documento C) ---\n{contenido_docs['C']}\n"
                    else:
                        st.warning(f"Folio {folio} omitido: Falta el documento plantilla (Tipo C).")
                        continue

                    payload = {
                        "messages": [
                            {"role": "system", "content": sys_prompt_casos},
                            {"role": "user", "content": user_prompt}
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.1,
                        "repeat_penalty": 1.15
                    }

                    try:
                        with requests.post(f"{API_URL}/chat_stream", json=payload, stream=True) as r:
                            full_output = ""
                            for line in r.iter_lines():
                                if line:
                                    data = json.loads(line.decode("utf-8"))
                                    full_output += data.get("token", "")

                            full_output = full_output.strip()
                            full_output = re.sub(r'^```[a-zA-Z]*\n', '', full_output)
                            full_output = re.sub(r'\n```$', '', full_output)
                            full_output = full_output.replace("—", "-").replace("–", "-")

                            out_path_md = os.path.join(CASOS_OUT, f"{folio}_Plan_Generado.md")
                            with open(out_path_md, "w", encoding="utf-8") as f_out:
                                f_out.write(full_output)

                            out_path_docx = os.path.join(CASOS_OUT, f"{folio}_Plan_Generado.docx")
                            ref_doc = os.path.join(CASOS_IN, "plantilla_estilos.docx")
                            extra_args = [f'--reference-doc={ref_doc}'] if os.path.exists(ref_doc) else []

                            try:
                                pypandoc.convert_text(
                                    full_output,
                                    'docx',
                                    format='gfm',
                                    outputfile=out_path_docx,
                                    extra_args=extra_args
                                )
                                st.toast(f"✅ {folio} exportado a DOCX exitosamente.")
                            except Exception as e:
                                st.warning(f"No se pudo crear DOCX para {folio}. Error: {e}")

                    except Exception as e:
                        st.error(f"Fallo en inferencia para {folio}: {e}")

                    progress_bar.progress((i + 1) / total_casos)

                st.success("✅ Lote procesado. Revisa la carpeta de salida.")

# ==========================================
# MÓDULO 3: RAG LOCAL (CHROMADB EN CPU)
# ==========================================
with tab_rag:
    st.header("📚 RAG Local (ChromaDB)")
    st.caption("Embeddings en CPU (0 MB de VRAM). Respuestas ancladas estrictamente a tus documentos.")

    col_sel, col_new = st.columns([3, 1])
    with col_sel:
        colecciones = rag.list_collections()
        current_col = st.selectbox("Colección activa", colecciones) if colecciones else None
    with col_new:
        new_col_name = st.text_input("Nueva colección", placeholder="ej. normativa_sep")
        if st.button("Crear colección", use_container_width=True) and new_col_name:
            rag.get_or_create_collection(new_col_name)
            st.rerun()

    if not current_col:
        st.info("Crea una colección para empezar a indexar tus PDFs, DOCX o TXT.")
    else:
        with st.expander(f"📂 Documentos en '{current_col}' y configuración", expanded=False):
            uploaded_files = st.file_uploader(
                "Subir documentos (PDF, DOCX, TXT, MD)",
                type=["pdf", "docx", "txt", "md"],
                accept_multiple_files=True
            )
            c_chunk, c_topk = st.columns(2)
            with c_chunk:
                chunk_size = st.slider("Tamaño de fragmento (caracteres)", 400, 1500, 900, 100)
            with c_topk:
                top_k = st.slider("Fragmentos a recuperar (Top-K)", 1, 8, 4, 1)

            if st.button("📥 Indexar archivos subidos", type="primary") and uploaded_files:
                col_dir = os.path.join(rag.RAG_DOCS_DIR, current_col)
                os.makedirs(col_dir, exist_ok=True)
                total_chunks = 0
                with st.spinner("Vectorizando en CPU (la primera vez descarga el modelo de embeddings)..."):
                    for up in uploaded_files:
                        save_path = os.path.join(col_dir, up.name)
                        with open(save_path, "wb") as f:
                            f.write(up.getbuffer())
                        n = rag.indexar_archivo(current_col, save_path, nombre_original=up.name, chunk_size=chunk_size)
                        total_chunks += n
                st.success(f"Indexados {len(uploaded_files)} archivo(s) ({total_chunks} fragmentos).")
                st.rerun()

            fuentes = rag.listar_fuentes(current_col)
            if fuentes:
                st.markdown("**Archivos indexados:**")
                for src, cnt in fuentes.items():
                    st.markdown(f"- `{src}` ({cnt} fragmentos)")
            else:
                st.caption("Esta colección aún no tiene documentos.")

            if st.button("🗑️ Eliminar colección completa"):
                rag.delete_collection(current_col)
                st.rerun()

        st.divider()

        if "rag_history" not in st.session_state:
            st.session_state.rag_history = {}
        if current_col not in st.session_state.rag_history:
            st.session_state.rag_history[current_col] = []

        if not is_loaded:
            st.warning("⚡ Inyecta un modelo en VRAM desde la barra lateral para consultar tus documentos.")
        else:
            for msg in st.session_state.rag_history[current_col]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg.get("sources"):
                        with st.expander("🔍 Fuentes consultadas"):
                            for s in msg["sources"]:
                                st.markdown(f"**{s['source']}** (fragmento #{s['chunk_index']} | dist: `{s['distance']}`)\n> {s['text']}")

            if rag_query := st.chat_input(f"Pregunta sobre '{current_col}'..."):
                st.session_state.rag_history[current_col].append({"role": "user", "content": rag_query})
                with st.chat_message("user"):
                    st.markdown(rag_query)

                hits = rag.consultar_rag(current_col, rag_query, top_k=top_k)

                if not hits:
                    st.warning("No hay documentos indexados en esta colección.")
                else:
                    contexto_rag = "\n\n".join(
                        [f"--- FUENTE: {h['source']} (fragmento {h['chunk_index']}) ---\n{h['text']}" for h in hits]
                    )
                    sys_rag = (
                        "Eres un asistente de consulta documental estricto. "
                        "Responde ÚNICAMENTE con base en los fragmentos proporcionados. "
                        "Cita siempre el nombre exacto del archivo fuente entre corchetes, por ejemplo [manual.pdf]. "
                        "Si la respuesta no aparece en los fragmentos, responde exactamente: "
                        "'No encontré información sobre eso en los documentos cargados.'"
                    )
                    user_rag = f"=== CONTEXTO RECUPERADO ===\n{contexto_rag}\n\n=== PREGUNTA ===\n{rag_query}"

                    payload_rag = {
                        "messages": [
                            {"role": "system", "content": sys_rag},
                            {"role": "user", "content": user_rag}
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.1,
                        "repeat_penalty": repeat_penalty
                    }

                    with st.chat_message("assistant"):
                        placeholder = st.empty()
                        full_ans = ""
                        try:
                            with requests.post(f"{API_URL}/chat_stream", json=payload_rag, stream=True) as r:
                                if r.status_code == 200:
                                    for line in r.iter_lines():
                                        if line:
                                            data = json.loads(line.decode("utf-8"))
                                            full_ans += data.get("token", "")
                                            placeholder.markdown(full_ans + "▌")
                                    placeholder.markdown(full_ans)
                                    with st.expander("🔍 Fuentes consultadas"):
                                        for s in hits:
                                            st.markdown(f"**{s['source']}** (fragmento #{s['chunk_index']} | dist: `{s['distance']}`)\n> {s['text']}")
                                    st.session_state.rag_history[current_col].append({
                                        "role": "assistant",
                                        "content": full_ans,
                                        "sources": hits
                                    })
                                else:
                                    st.error(f"Error backend: {r.text}")
                        except Exception as e:
                            st.error(f"Error en consulta RAG: {e}")
