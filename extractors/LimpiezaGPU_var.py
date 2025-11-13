# LimpiezaGPU_var.py — Variables: extrae el último valor reportado (head/meta + "Actual/Latest")
import os, re, time, traceback
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

try:
    from bs4 import BeautifulSoup
    _HAS_BS4 = True
except Exception:
    _HAS_BS4 = False

# ========= Config =========
MODEL_ID = os.getenv("VAR_MODEL_ID", "jinaai/ReaderLM-v2")  # p.ej. "jinaai/ReaderLM-0.5B"
MAX_HTML_CHARS    = 12_000       # recorte agresivo (nos concentramos en head/inicio)
MAX_TOKENS_PROMPT = int(os.getenv("VAR_MAX_TOKENS_PROMPT", "640"))
MAX_NEW_TOKENS    = int(os.getenv("VAR_MAX_NEW_TOKENS", "96"))
FOCUS_WINDOW      = 1800         # ventana alrededor de matches útiles
HEAD_SLICE_CHARS  = 6000         # prioriza el head y primeras zonas del body

VAR_DEBUG = bool(int(os.getenv("VAR_DEBUG", "0")))

PROMPT_TMPL = """Eres un extractor de variables económicas.

Objetivo:
- Extrae exclusivamente el ÚLTIMO valor reportado de la variable y su periodo (si está), priorizando meta description, título y bloques “Actual/Latest”.

Instrucciones:
- Busca primero en <title>, <meta name="description">, og:description y el primer bloque de la página con “Actual”, “Latest”, “Último”.
- Si hay varias cifras, elige la primera que describa el valor más reciente de la serie.
- Devuelve solo el resultado dentro de <md> y </md>, en 2-3 líneas máximo:
  - **Valor:** <número + % si aplica>
  - **Periodo:** <mes y año si aparece, N/D si no>
  - **Unidad:** <percent/%, N/D si no se menciona>

HINTS:
{HINTS}

HTML:
{HTML}

<md>
"""

# ========= Utilidades =========
def _dbg(msg: str):
    if VAR_DEBUG:
        print(f"[VAR] {msg}")

def html_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()

MONTHS_EN = ("january|february|march|april|may|june|july|august|september|october|november|december")
MONTHS_ES = ("enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre")
MONTHS_RX = re.compile(rf"\b({MONTHS_EN}|{MONTHS_ES})\b", re.I)

def _norm_num(txt: str) -> str:
    # 33,60 -> 33.60 ; quita espacios finos
    t = (txt or "").strip().replace("\xa0", "").replace("&nbsp;", "")
    if "," in t and "." not in t:
        t = t.replace(",", ".")
    return t

def _head_block(raw: str) -> str:
    # recorta head y primeras secciones del body
    m_head = re.search(r"<head\b.*?</head>", raw, re.I | re.S)
    head = m_head.group(0) if m_head else raw[:2000]
    body_first = re.search(r"<body\b.*?", raw, re.I)
    start = body_first.start() if body_first else 0
    first_body = raw[start : start + HEAD_SLICE_CHARS]
    return (head + "\n" + first_body)[:MAX_HTML_CHARS]

# ========= Pre-limpieza ligera =========
CLEAN_PATTERNS = [
    (r"<!--.*?-->", ""),
    (r"<script\b[^>]*>.*?</script>", ""),
    (r"<style\b[^>]*>.*?</style>", ""),
    (r"<svg\b[^>]*>.*?</svg>", ""),
    (r"\s{2,}", " "),
]
_clean = [(re.compile(p, re.S | re.I), repl) for p, repl in CLEAN_PATTERNS]

def preclean_html(raw: str) -> str:
    for rx, repl in _clean:
        raw = rx.sub(repl, raw)
    # elimina bloques de navegación/footers comunes
    for cls in ["breadcrumb","share","carousel","swiper","drawer",
                "searchBar","shelf","header","footer","navbar","sidebar"]:
        raw = re.sub(rf"<[^>]*class=['\"][^\"']*{cls}[^\"']*['\"][^>]*>.*?</[^>]+>", "", raw, flags=re.S|re.I)
    return raw

def focus_html(raw: str) -> str:
    # 1) head + primeras zonas
    base = _head_block(raw)

    # 2) ventanas alrededor de palabras guía
    pats = [
        r'Actual\b', r'Latest\b', r'Último\b', r'Ultimo\b',
        r'percent\b', r'%', r'Inflation Rate', r'CPI', r'YoY', r'Interanual', r'Anual',
        r"This page provides the latest reported value", r"Latest Value", r"Actual Value",
    ]
    seen, chunks = [], [base]
    for pat in pats:
        for m in re.finditer(pat, raw, re.I):
            i = max(0, m.start() - FOCUS_WINDOW); j = min(len(raw), m.end() + FOCUS_WINDOW)
            key = (i//1000, j//1000)
            if key not in seen:
                chunks.append(raw[i:j]); seen.append(key)
    s = "\n\n".join(chunks)
    return s[:MAX_HTML_CHARS]

# ========= Extracción heurística del último valor =========
def _meta(raw: str, name: str) -> str:
    # busca <meta name="description" content="..."> o property="og:description"
    rx = re.compile(rf'<meta[^>]+(?:name|property)\s*=\s*["\']{re.escape(name)}["\'][^>]+content\s*=\s*["\'](.*?)["\']', re.I|re.S)
    m = rx.search(raw)
    return m.group(1).strip() if m else ""

def _title(raw: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I|re.S)
    return html_text(m.group(1)) if m else ""

def _guess_country_variable(title_txt: str) -> Tuple[str, str]:
    # Ej: "Argentina Inflation Rate" -> ("Argentina","Inflation Rate")
    t = (title_txt or "").strip()
    m = re.match(r"([A-Za-zÁÉÍÓÚÑáéíóúñ ]+)\s+[-–—]?\s*([A-Za-z ]+)$", t)
    if m:
        pais = m.group(1).strip()
        varr = m.group(2).strip()
        return pais, varr
    # fallback simple
    tokens = t.split()
    if len(tokens) >= 3:
        return tokens[0], " ".join(tokens[1:])
    return "", t

def _extract_latest_from_text(txt: str) -> Tuple[str, str, str]:
    """
    Devuelve (valor, unidad, periodo). unidad: 'percent' o '%' cuando corresponde.
    Busca frases tipo: 'decreased to 33.60 percent in August ... 2025'
    """
    s = " ".join(txt.split())
    # 1) patrón 'to X percent in Month ... (of) YYYY'
    rx1 = re.compile(
        rf'\b(?:increase[ds]?|decrease[ds]?|rose|fell|slipped|jumped|stood|was|came)\s+to\s+([\d.,]+)\s*(percent|%)\s+in\s+({MONTHS_EN}|{MONTHS_ES})(?:\s+(?:of\s+)?(\d{{4}}))?',
        re.I
    )
    m = rx1.search(s)
    if m:
        val = _norm_num(m.group(1)); unit = m.group(2).lower()
        month = m.group(3); year = m.group(4) or ""
        periodo = f"{month} {year}".strip()
        return val, ("percent" if "percent" in unit else "%"), periodo

    # 2) 'Latest/Actual ... X % (Month YYYY)?'
    rx2 = re.compile(
        rf'(?:Latest|Actual|Último|Ultimo)\s*(?:Value|Reading|Print)?\s*[:\-]?\s*([\d.,]+)\s*(percent|%)\b(?:.*?\b({MONTHS_EN}|{MONTHS_ES})\b(?:\s+(\d{{4}}))?)?',
        re.I
    )
    m = rx2.search(s)
    if m:
        val = _norm_num(m.group(1)); unit = m.group(2).lower()
        month = m.group(3) or ""; year = m.group(4) or ""
        periodo = (f"{month} {year}").strip() if month or year else ""
        return val, ("percent" if "percent" in unit else "%"), periodo

    # 3) genérico: 'X percent in Month (YYYY)'
    rx3 = re.compile(
        rf'\b([\d.,]+)\s*(percent|%)\s*(?:in|at)\s+({MONTHS_EN}|{MONTHS_ES})(?:\s+(\d{{4}}))?',
        re.I
    )
    m = rx3.search(s)
    if m:
        val = _norm_num(m.group(1)); unit = m.group(2).lower()
        month = m.group(3) or ""; year = m.group(4) or ""
        periodo = f"{month} {year}".strip()
        return val, ("percent" if "percent" in unit else "%"), periodo

    # 4) último recurso: primera cifra con '%' cerca de 'Latest/Actual'
    rx4 = re.compile(r'(Latest|Actual|Último|Ultimo)[^%]{0,80}?([\d.,]+)\s*%', re.I)
    m = rx4.search(s)
    if m:
        return _norm_num(m.group(2)), "%", ""

    # nada
    return "", "", ""

def parse_fields(raw: str) -> Dict[str, str]:
    """
    Extrae el último valor reportado con heurística “head-first”.
    """
    # 1) Priorizar head/meta
    head = _head_block(raw)
    title_txt = _title(head)
    meta_desc = _meta(head, "description") or _meta(head, "og:description")

    pais, variable = _guess_country_variable(title_txt)

    # Intento 1: meta description (TradingEconomics suele poner el último valor aquí)
    val, unit, period = _extract_latest_from_text(meta_desc)
    _dbg(f"meta_desc latest -> val={val}, unit={unit}, per={period}")

    # Intento 2: título + primeras zonas si no salió
    if not val:
        base_text = html_text(head)[:4000]
        val, unit, period = _extract_latest_from_text(base_text)
        _dbg(f"title/head latest -> val={val}, unit={unit}, per={period}")

    # Intento 3: body temprano con “Actual/Latest”
    if not val:
        first_body = preclean_html(_head_block(raw))
        body_txt = html_text(first_body)[:8000]
        val, unit, period = _extract_latest_from_text(body_txt)
        _dbg(f"body early latest -> val={val}, unit={unit}, per={period}")

    fields = {
        "valor": val,
        "unidad": unit or ("percent" if re.search(r"\bpercent\b|%", meta_desc, re.I) else ""),
        "periodo": period,
        "variable": variable,
        "pais": pais,
    }
    # string directo útil para hints
    if fields["valor"]:
        if fields["unidad"] and fields["unidad"] != "N/D":
            fields["valor_str"] = f"{fields['valor']} {fields['unidad']}"
        else:
            fields["valor_str"] = fields["valor"]

    return fields

def build_hints(fields: Dict[str,str]) -> str:
    hints = []
    if fields.get("variable"):
        hints.append(f"- Variable: {fields['variable']}")
    if fields.get("pais"):
        hints.append(f"- País: {fields['pais']}")
    if fields.get("valor_str"):
        hints.append(f"- Candidato_valor: {fields['valor_str']}")
    if fields.get("periodo"):
        hints.append(f"- Candidato_periodo: {fields['periodo']}")
    # recordatorio de prioridad para el modelo
    hints.append("- Prioriza meta description y bloque 'Actual/Latest' del inicio.")
    s = "\n".join(hints)
    return s[:400]

# ========= CUDA/atención =========
os.environ.setdefault("PYTORCH_SDP_ATTENTION", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

def _disable_sdp():
    try:
        from torch.nn.attention import sdpa_kernel
        sdpa_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
    except Exception:
        try:
            from torch.backends.cuda import sdp_kernel
            sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
        except Exception:
            pass

# ========= Carga del modelo =========
def load_model(model_id=MODEL_ID):
    use_cuda = torch.cuda.is_available()
    torch_dtype = torch.float16 if use_cuda else torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    max_memory = {"cpu": "8GiB"}
    if use_cuda:
        max_memory[0] = "3.0GiB"

    _disable_sdp()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
        max_memory=max_memory,
        trust_remote_code=True,
        attn_implementation="eager",
    ).eval()
    model.config.use_cache = False

    print(f"[INFO] CUDA disponible: {use_cuda}")
    if use_cuda:
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)} | dtype={torch_dtype}")
    return tok, model

# ========= Tokens utils =========
def count_tokens(tok, s: str) -> int:
    return tok(s, return_tensors="pt", add_special_tokens=True)["input_ids"].shape[1]

def chunk_html_by_tokens(tok, html: str, max_prompt_tokens: int, hints: str) -> List[str]:
    prefix = PROMPT_TMPL.format(HTML="", HINTS=hints)
    prefix_toks = count_tokens(tok, prefix)
    max_html_tokens = max(96, max_prompt_tokens - prefix_toks - 16)
    ids = tok(html, add_special_tokens=False)["input_ids"]
    chunks = []
    for i in range(0, len(ids), max_html_tokens):
        sub_ids = ids[i:i+max_html_tokens]
        chunk = tok.decode(sub_ids, skip_special_tokens=True)
        chunks.append(chunk)
    # para variables, con 1-2 chunks suele bastar
    return chunks[:2] or [""]

# ========= Post-proceso Markdown =========
def extract_md(txt: str) -> str:
    start = txt.find("<md>"); end = txt.rfind("</md>")
    if start != -1 and end != -1 and end > start:
        return txt[start+4:end].strip()
    return txt.strip()

def sanitize_md(md: str) -> str:
    md = re.sub(r"<[^>]+>", "", md)
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()

def ensure_min_fields(md: str, fields: Dict[str,str]) -> str:
    # Asegura formato mínimo
    header = "## Variable económica"
    if fields.get("variable") or fields.get("pais"):
        var = fields.get("variable") or "Variable"
        pais = fields.get("pais") or ""
        header = f"## {var}" + (f" — {pais}" if pais else "")
    if not re.search(r"^##\s+", md, re.M):
        md = f"{header}\n\n" + md

    def has(label): return re.search(rf"^\*\*{re.escape(label)}:\*\*", md, re.I|re.M) is not None
    if fields.get("valor_str") and not has("Valor"):
        md += f"\n**Valor:** {fields['valor_str']}"
    elif fields.get("valor") and not has("Valor"):
        v = fields['valor'] + (f" {fields['unidad']}" if fields.get("unidad") else "")
        md += f"\n**Valor:** {v}"

    if fields.get("periodo") and not has("Periodo"):
        md += f"\n**Periodo:** {fields['periodo']}"
    if fields.get("unidad") and not has("Unidad"):
        md += f"\n**Unidad:** {fields['unidad'] or 'N/D'}"

    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    return md

# ========= Stopping criteria para </md> =========
class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_ids: List[int]): self.stop_ids = stop_ids
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        seq = input_ids[0].tolist()
        if len(seq) < len(self.stop_ids): return False
        return seq[-len(self.stop_ids):] == self.stop_ids

# ========= Generación segura =========
def generate_md_from_chunk(tok, model, html_chunk: str, hints: str,
                           max_prompt_tokens: int, max_new_tokens: int) -> str:
    prompt = PROMPT_TMPL.format(HTML=html_chunk, HINTS=hints)
    stop_ids = tok("</md>", add_special_tokens=False)["input_ids"]
    stopping = StoppingCriteriaList([StopOnTokens(stop_ids)])

    def _run(mpt, mnt):
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=mpt)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
        print(f"[INFO] tokens_entrada={inputs['input_ids'].shape[1]}, max_new_tokens={mnt}")
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=mnt,
                temperature=0.1,
                top_p=0.9,
                repetition_penalty=1.0,
                do_sample=False,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                stopping_criteria=stopping,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        md_only = sanitize_md(extract_md(txt))
        return md_only

    try:
        return _run(max_prompt_tokens, max_new_tokens)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        print("[WARN] OOM en generación. Reintentando con límites más bajos…")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _run(max(384, max_prompt_tokens // 2), max(64, max_new_tokens // 2))

# ========= Pipeline =========
def html_to_md(tok, model, html: str, fields: Dict[str,str]) -> str:
    hints = build_hints(fields)
    chunks = chunk_html_by_tokens(tok, html, MAX_TOKENS_PROMPT, hints)
    outputs = []
    for idx, ch in enumerate(chunks, 1):
        print(f"[CHUNK] {idx}/{len(chunks)}")
        md_part = generate_md_from_chunk(tok, model, ch, hints, MAX_TOKENS_PROMPT, MAX_NEW_TOKENS)
        if md_part:
            outputs.append(md_part)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    md = "\n\n".join(outputs[:1])  # con variables, normalmente 1 chunk basta
    md = ensure_min_fields(md, fields)
    return md

def process_file(tok, model, in_path: Path, out_dir: Path) -> Optional[Path]:
    try:
        raw = in_path.read_text(encoding="utf-8", errors="ignore")
        raw_focus = focus_html(raw[:MAX_HTML_CHARS])
        cleaned = preclean_html(raw_focus)
        fields = parse_fields(raw)   # usa el HTML original (head) para señales
        md = html_to_md(tok, model, cleaned, fields)
        out_path = out_dir / (in_path.stem + ".md")
        out_path.write_text(md, encoding="utf-8")
        return out_path
    except Exception:
        err = traceback.format_exc()
        (out_dir / (in_path.stem + ".error.txt")).write_text(err, encoding="utf-8")
        print(f"[ERROR] {in_path.name}:\n{err}")
        return None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ========= Main =========
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="archivo .html o carpeta")
    ap.add_argument("-o","--out", default="tests_md", help="carpeta de salida")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    tok, model = load_model(MODEL_ID)

    files = [in_path] if in_path.is_file() else sorted(in_path.rglob("*.html"))
    ok = fail = 0
    for f in files:
        t0 = time.time()
        print(f"[RUN] {f.name} …")
        p = process_file(tok, model, f, out_dir)
        dt = time.time() - t0
        if p: print(f"[OK]   {f.name} → {p.name}  ({dt:.1f}s)"); ok += 1
        else: print(f"[FAIL] {f.name}  ({dt:.1f}s)"); fail += 1

    print(f"\nHecho. Éxitos: {ok} | Fallos: {fail} | Salida: {out_dir.resolve()}")

if __name__ == "__main__":
    main()