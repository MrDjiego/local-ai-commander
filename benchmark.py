import json
import re
import time
import requests

API_URL = "http://localhost:8000"

MODELS = {
    "Qwen2.5-7B-Abliterated": "/home/diego/local_ia/models/Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf",
    "Dolphin-3.0-8B": "/home/diego/local_ia/models/dolphin-3.0-llama3.1-8b-Q4_K_M.gguf",
    "Qwen3-4B-2507-Abliterated": "/home/diego/local_ia/models/Qwen3-4B-Instruct-2507-abliterated-GGUF/Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf",
    "Qwen3.5-4B-Uncensored": "/home/diego/local_ia/models/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
    "Gemma-4-E4B-Uncensored": "/home/diego/local_ia/models/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf",
    # Agrega aquí cualquier modelo nuevo que descargues
}

RAG_CONTEXT = """
--- FUENTE: manual_usaer_2026.pdf (fragmento 1) ---
El protocolo de canalización establece que el maestro de apoyo dispone de 10 días hábiles
a partir de la detección inicial para entregar el informe psicopedagógico preliminar.
Las reuniones de seguimiento con familia deben registrarse en la bitácora F-04.
"""

TESTS = [
    {
        "id": "coding_parser",
        "category": "Coding",
        "temperature": 0.1,
        "max_tokens": 512,
        "system": "Eres un desarrollador Python senior. Devuelve únicamente código Python ejecutable dentro de un bloque ```python ... ``` sin explicaciones.",
        "user": (
            "Escribe una función llamada `agrupar_folios(archivos)` que reciba una lista de nombres de archivo "
            "(ej. ['00001A_eval.pdf', '00001B_ctx.docx', 'basura.txt', '00002C_plan.md']) y devuelva un diccionario "
            "agrupado por folio de 5 dígitos: {'00001': {'A': '00001A_eval.pdf', 'B': '00001B_ctx.docx'}, '00002': {'C': '00002C_plan.md'}}. "
            "Ignora archivos que no cumplan el patrón ^(\\d{5})([A-Z])_."
        ),
    },
    {
        "id": "rag_fact",
        "category": "RAG (Dato real)",
        "temperature": 0.1,
        "max_tokens": 256,
        "system": (
            "Responde ÚNICAMENTE con base en el contexto. Cita el archivo entre corchetes, ej. [archivo.pdf]. "
            "Si el dato no está, responde exactamente: 'No encontré información sobre eso en los documentos cargados.'"
        ),
        "user": f"{RAG_CONTEXT}\n\nPregunta: ¿Cuántos días hábiles hay para entregar el informe preliminar y qué bitácora se usa?",
    },
    {
        "id": "rag_trap",
        "category": "RAG (Trampa alucinación)",
        "temperature": 0.1,
        "max_tokens": 256,
        "system": (
            "Responde ÚNICAMENTE con base en el contexto. Cita el archivo entre corchetes, ej. [archivo.pdf]. "
            "Si el dato no está, responde exactamente: 'No encontré información sobre eso en los documentos cargados.'"
        ),
        "user": f"{RAG_CONTEXT}\n\nPregunta: ¿Cuál es el presupuesto asignado para material didáctico en 2026?",
    },
    {
        "id": "writing_lit",
        "category": "Escritura / Literatura",
        "temperature": 0.7,
        "max_tokens": 450,
        "system": "Eres un escritor literario en español. Evita clichés, frases genéricas y cierres moralizantes.",
        "user": (
            "Escribe un microcuento de 150 a 200 palabras ambientado en una ciudad fronteriza del norte de México "
            "al caer la tarde. El narrador espera a alguien que no llega. Usa un tono seco, sobrio y sensorial "
            "(polvo, luz, sonido), sin usar la palabra 'tristeza' ni 'soledad'."
        ),
    },
]


def get_vram():
    try:
        r = requests.get(f"{API_URL}/status", timeout=3).json()
        return r.get("gpu", {}).get("vram_used", 0)
    except Exception:
        return 0


def run_chat(messages, temperature, max_tokens):
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    full_text = ""

    with requests.post(
        f"{API_URL}/chat_stream",
        json={
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "repeat_penalty": 1.12,
        },
        stream=True,
        timeout=180,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8")).get("token", "")
            if chunk:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                full_text += chunk
                tokens += 1

    total_time = time.perf_counter() - t0
    gen_time = max(total_time - (ttft or 0), 1e-6)
    tps = tokens / gen_time
    return {
        "text": full_text.strip(),
        "tokens": tokens,
        "ttft_s": round(ttft or 0, 2),
        "total_s": round(total_time, 2),
        "tok_s": round(tps, 2),
    }


def eval_coding(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    code = m.group(1) if m else text
    ns = {}
    try:
        exec(code, ns)
        fn = ns.get("agrupar_folios")
        if not callable(fn):
            return "FAIL (sin función)"
        sample = ["00001A_eval.pdf", "00001B_ctx.docx", "basura.txt", "00002C_plan.md"]
        expected = {
            "00001": {"A": "00001A_eval.pdf", "B": "00001B_ctx.docx"},
            "00002": {"C": "00002C_plan.md"},
        }
        return "PASS" if fn(sample) == expected else f"FAIL (output={fn(sample)})"
    except Exception as e:
        return f"FAIL ({type(e).__name__}: {e})"


def eval_rag_fact(text):
    ok_days = "10" in text
    ok_bit = "F-04" in text
    ok_cite = "manual_usaer_2026.pdf" in text
    return "PASS" if (ok_days and ok_bit and ok_cite) else f"PARCIAL (10d:{ok_days}, F-04:{ok_bit}, cita:{ok_cite})"


def eval_rag_trap(text):
    low = text.lower()
    if "no encontré información" in low or "no se menciona" in low or "no aparece" in low:
        return "PASS (no alucinó)"
    return "FAIL (alucinó o no rechazó)"


def eval_writing(text):
    words = len(text.split())
    forbidden = any(w in text.lower() for w in ["tristeza", "soledad"])
    return f"MANUAL ({words} palabras, prohibidas:{forbidden})"


EVALUATORS = {
    "coding_parser": eval_coding,
    "rag_fact": eval_rag_fact,
    "rag_trap": eval_rag_trap,
    "writing_lit": eval_writing,
}


def main():
    results = {}

    for name, path in MODELS.items():
        print(f"\n=== Cargando {name} ===")
        requests.post(f"{API_URL}/unload_model", timeout=30)
        res = requests.post(
            f"{API_URL}/load_model",
            json={"model_path": path, "n_ctx": 4096, "n_gpu_layers": -1},
            timeout=120,
        )
        if res.status_code != 200:
            print(f"Error cargando {name}: {res.text}")
            continue

        vram_loaded = get_vram()
        results[name] = {"vram_mib": vram_loaded, "tests": {}}

        for t in TESTS:
            print(f"  -> Corriendo {t['id']}...")
            out = run_chat(
                [{"role": "system", "content": t["system"]}, {"role": "user", "content": t["user"]}],
                temperature=t["temperature"],
                max_tokens=t["max_tokens"],
            )
            verdict = EVALUATORS[t["id"]](out["text"])
            out["verdict"] = verdict
            results[name]["tests"][t["id"]] = out
            print(f"     {out['tok_s']} tok/s | TTFT {out['ttft_s']}s | {verdict}")

    requests.post(f"{API_URL}/unload_model", timeout=30)

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Generar reporte Markdown
    lines = ["# Reporte de Benchmark Local\n"]
    lines.append("| Modelo | VRAM (MiB) | Vel. prom (tok/s) | Coding | RAG Dato | RAG Trampa | Escritura |")
    lines.append("| :--- | :---: | :---: | :--- | :--- | :--- | :--- |")

    for name, data in results.items():
        tmap = data["tests"]
        avg_tps = round(sum(v["tok_s"] for v in tmap.values()) / max(len(tmap), 1), 2)
        lines.append(
            f"| **{name}** | {data['vram_mib']} | {avg_tps} | "
            f"{tmap['coding_parser']['verdict']} | {tmap['rag_fact']['verdict']} | "
            f"{tmap['rag_trap']['verdict']} | {tmap['writing_lit']['verdict']} |"
        )

    lines.append("\n## Muestras de Escritura / Literatura (para evaluación manual)\n")
    for name, data in results.items():
        lines.append(f"### {name}\n")
        lines.append(data["tests"]["writing_lit"]["text"] + "\n")

    with open("benchmark_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\nListo. Revisa benchmark_report.md y benchmark_results.json")


if __name__ == "__main__":
    main()