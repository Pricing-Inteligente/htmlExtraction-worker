# LimpiezaGPU.py — GPU 4 GB: chunking por tokens + HINTS VTEX + salida <md>…</md> + anti-OOM
import os, re, time, traceback, sys, json, unicodedata
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

try:
    from bs4 import BeautifulSoup, Comment, NavigableString
    _HAS_BS4 = True
except Exception:
    _HAS_BS4 = False

#  Config
MODEL_ID = "jinaai/ReaderLM-v2"       
MAX_HTML_CHARS    = 14_000            # recorte por caracteres 
MAX_TOKENS_PROMPT = 896               
MAX_NEW_TOKENS    = 128               
FOCUS_WINDOW      = 2500              # ventana alrededor de matches útiles

# modo debug para precio (imprime por qué se descarta/acepta un candidato)
PRICE_DEBUG = bool(int(os.getenv("PRICE_DEBUG", "0")))


# Ajustes de robustez multi-país
SMALL_PRICE_DEFER = float(os.getenv("PRICE_DEFER_LT", "20"))    # umbral para “precio pequeño” del JSON-LD
REQUIRE_SYMBOL_FOR_BIG = bool(int(os.getenv("PRICE_REQUIRE_SYMBOL_FOR_BIG", "1")))  # exigir símbolo para el “precio grande”


#  Monedas
CURRENCY_SYMS = r'(?:US\$|MX\$|S/\.?|R\$|B/\.|₡|₲\.?|G?s\.?|\$)'


# Moneda por dominio/retail 
def _currency_info(html: str) -> dict:
    """
    Devuelve {'sym': '…', 'decimals': 0|2, 'space': True|False} según el país del retail.
    Países soportados: MX, BR, AR, CO, CL, PE, EC, CR, PA, PY.
    """
    low = (html or "").lower()

    # Paraguay (PYG)
    if (".com.py" in low) or any(k in low for k in ["casarica", "superseis", "biggie.com.py"]):
        return {"sym": "₲",   "decimals": 0, "space": False}

    # Costa Rica (CRC)
    if (".co.cr" in low) or any(k in low for k in ["peridomicilio", "automercado", "masxmenos"]):
        return {"sym": "₡ ",  "decimals": 0, "space": True}

    # Chile (CLP)
    if (".cl" in low) or any(k in low for k in ["alvi.cl", "jumbo.cl", "lider.cl", "santaisabel.cl"]):
        return {"sym": "$",   "decimals": 0, "space": False}

    # Colombia (COP)
    if (".com.co" in low) or any(k in low for k in ["olimpica.com", "exito.com", "carulla.com", "tiendasd1.com"]):
        return {"sym": "$",   "decimals": 0, "space": False}

    # México (MXN)
    if (".com.mx" in low) or any(k in low for k in ["chedraui", "soriana", "walmart.com.mx", "heb.com.mx", "lacomer", "fresko"]):
        return {"sym": "$",   "decimals": 2, "space": False}

    # Argentina (ARS)
    if (".com.ar" in low) or any(k in low for k in ["coto.com.ar", "jumbo.com.ar", "carrefour.com.ar", "dinoonline.com.ar"]):
        return {"sym": "$",   "decimals": 2, "space": False}

    # Perú (PEN)
    if (".com.pe" in low) or any(k in low for k in ["plazavea", "tottus", "metro.pe", "wong.pe"]):
        return {"sym": "S/ ", "decimals": 2, "space": True}

    # Ecuador (USD)
    if (".com.ec" in low) or any(k in low for k in ["supermaxi", "mi comisariato", "tia.com.ec", "superaki"]):
        return {"sym": "$",   "decimals": 2, "space": False}

    # Panamá (PAB/USD)
    if (".com.pa" in low) or any(k in low for k in ["super99", "ribasmith", "supermercadoselrey"]):
        return {"sym": "B/. ", "decimals": 2, "space": True}

    # Brasil (BRL)
    if (".com.br" in low) or any(k in low for k in ["carrefour.com.br", "paodeacucar", "extra.com.br"]):
        return {"sym": "R$ ", "decimals": 2, "space": True}

    # Default (dolarizados/otros)
    return {"sym": "$", "decimals": 2, "space": False}

def _fmt_money_local(html_or_low: str, amount: float | str) -> str:
    """Formatea el monto con la moneda local detectada. Mantiene separador de miles si viene en str."""
    info = _currency_info(html_or_low)
    sym = info["sym"]
    # si ya es texto “bonito” (con miles), lo respetamos
    if isinstance(amount, str):
        amt = amount.strip()
        # quita espacio duplicado si 'sym' ya tiene espacio
        if amt.startswith(sym.strip()):
            return amt
        return f"{sym}{amt}" if info["space"] or sym.endswith((" ", "/ ")) else f"{sym}{amt}"
    # numérico → forma local básica (sin meternos con comas BR para no arriesgar)
    dec = info["decimals"]
    if dec == 0:
        txt = f"{int(round(float(amount))):,}".replace(",", ".")
    else:
        txt = f"{float(amount):,.2f}".replace(",", "_").replace(".", ".").replace("_", ",") 
        # dejamos punto decimal por seguridad cross-país
    return f"{sym}{txt}"



PROMPT_TMPL = """Convierte el siguiente HTML en Markdown limpio para análisis de producto.

Instrucciones:
- Conserva únicamente información del producto (nombre, marca, cantidad/unidad, precio, descripción, referencia).
- Elimina menús, footers, anuncios, scripts y botones sociales.
- Usa Markdown con títulos (## para nombre de producto).
- Representa el precio en formato **Precio:** $XX.XX (si aparece).
- No inventes información.
- Si un dato no aparece en el HTML, escribe N/D.
- Devuelve la respuesta EXCLUSIVAMENTE entre <md> y </md>, sin repetir estas instrucciones ni mostrar el bloque HTML.

HINTS (si aparecen, respétalos):
{HINTS}

HTML:
{HTML}

<md>
"""

# Utilidades comunes
def html_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()

def _log_price(msg: str):
    if PRICE_DEBUG:
        print(f"[PRICE] {msg}", file=sys.stderr)

# Pre-limpieza agresiva
CLEAN_PATTERNS = [
    (r"<!--.*?-->", ""),
    (r"<script\b(?![^>]*type=['\"]application/ld\+json['\"]).*?</script>", ""),
    (r"<style\b[^>]*>.*?</style>", ""),
    (r"<svg\b[^>]*>.*?</svg>", ""),
    (r"\s{2,}", " "),
]
_clean = [(re.compile(p, re.S | re.I), repl) for p, repl in CLEAN_PATTERNS]

def preclean_html(raw: str) -> str:
    for rx, repl in _clean:
        raw = rx.sub(repl, raw)
    for cls in ["breadcrumb","share","relatedProducts","carousel","swiper","drawer",
                "searchBar","shelf","header","footer"]:
        raw = re.sub(rf"<[^>]*class=['\"][^\"']*{cls}[^\"']*['\"][^>]*>.*?</[^>]+>",
                     "", raw, flags=re.S|re.I)
    return raw

def focus_html(raw: str) -> str:
    pats = [
        r'Precio', r'\$\s?\d', r'R\$\s?\d',
        r'currencyInteger', r'currencyFraction', r'currencyGroup', r'currencyDecimal',
        r'currencyContainer', r'product-price', r'data-fixed-price',
        r'itemprop="price"', r'og:price:amount', r'priceCurrency',
        r'"@type"\s*:\s*"Offer"', r'"offers"\s*:', r'"price"\s*:', r'lowPrice', r'highPrice'
    ]
    seen, chunks = [], []
    for pat in pats:
        m = re.search(pat, raw, re.I)
        if m:
            i = max(0, m.start() - FOCUS_WINDOW); j = min(len(raw), m.end() + FOCUS_WINDOW)
            key = (i//1000, j//1000)
            if key not in seen:
                chunks.append(raw[i:j]); seen.append(key)
    s = "\n\n".join(chunks) if chunks else raw
    return s[:MAX_HTML_CHARS]

# Helpers de precio
def _clean_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def _norm_amount_preserve_thousands(txt: str) -> str:
    """
    Normaliza: 8.698,57 -> 8.698.57 ; 6.089,00 -> 6.089.00 ; 2400 -> 2400
    (preservamos el punto de miles y convertimos coma decimal a punto)
    """
    txt = txt.strip()
    if "," in txt:
        txt = txt.replace(",", ".")
    txt = txt.replace("\xa0", "").replace("&nbsp;", "")
    return txt

def _is_listprice_class(classes) -> bool:
    """Detecta clases de precio tachado/lista para descartarlo."""
    cls = " ".join(classes or [])
    bad = ["list-price", "listprice", "old-price", "oldprice", "strike"]
    return any(b in cls for b in bad)

def _has_ancestor_class(node, pattern: str, up: int = 5) -> bool:
    """
    Devuelve True si algún ancestro (hasta 'up' niveles) matchea con el patrón de clase.
    Útil para descartar precios tachados/strike.
    """
    try:
        rx = re.compile(pattern, re.I)
        cur = node
        for _ in range(up):
            if not cur:
                break
            cls = " ".join(cur.get("class", [])) if hasattr(cur, "get") else ""
            if rx.search(cls or ""):
                return True
            cur = getattr(cur, "parent", None)
    except Exception:
        pass
    return False



def _is_olimpica(raw: str) -> bool:
    low = (raw or "").lower()
    return ("olimpica.com" in low) or ("olimpica" in low and "supertiendas" in low)



def _is_alvi(raw: str) -> bool:
    r = (raw or "").lower()
    return ("alvi.cl" in r) or ("alvicl.vtexassets.com" in r) or ("clubalvi" in r)

def _is_jumbo(raw: str) -> bool:
    r = (raw or "").lower()
    # variantes de jumbo
    return ("jumbo.cl" in r) or ("tiendasjumbo" in r) or ("jumboqaio" in r)




def _in_related_section(node, up: int = 8) -> bool:
    """
    True si el nodo está dentro de módulos de relacionados/upsell/cross-sell/carouseles.
    Evita que precios de carruseles (slick, related, etc.) contaminen el fallback global.
    """
    try:
        cur = node
        for _ in range(up):
            if not cur:
                break
            if not hasattr(cur, "get"):
                cur = getattr(cur, "parent", None); continue
            idtxt  = (cur.get("id") or "").lower()
            clstxt = " ".join(cur.get("class", [])).lower()
            blob = f"{idtxt} {clstxt}"
            if any(k in blob for k in (
                "related", "relacionad", "upsell", "cross-sell", "crosssell",
                "productos-relacionados", "product-related",
                "slick-track", "slick-slide", "carousel", "product-carousel",
                "widget_products"
            )):
                return True
            cur = getattr(cur, "parent", None)
    except Exception:
        pass
    return False


def _collect_segmented_amount_anywhere(doc: str) -> Optional[str]:
    ...
    try:
        soup = BeautifulSoup(doc, "lxml")
        seen_parents = set()
        found = []
        for node in soup.find_all("span", class_=re.compile(r"currency(Integer|Group|Decimal|Fraction)", re.I)):
            parent = node.parent
            if not parent or id(parent) in seen_parents:
                continue
            seen_parents.add(id(parent))
            if _has_ancestor_class(parent, r"(?:strikePrice|strike|tach)", 6):
                continue
            around = parent.get_text(" ", strip=True).lower()
            

            # filtros rápidos de contexto PUM/antes (ahora también con ml)
            unit_or_pum = [
                " c/u", "/kg", "/ kg", "por kg",
                "/g", "/ g", "por g",
                "/l", "/ l", "por l",
                "/ml", "/ ml", "por ml",
                " x kg", " x g", " x l", " x ml",
                "gramo", "litro", "mililitro"
            ]
            if "antes" in around or any(p in around for p in unit_or_pum):
                continue

            # chequeo central de PUM (usa el detector común)
            if _looks_like_pum_context(around):
                continue

            parts = []
            for sel in ["span[class*='currencyGroup']","span[class*='currencyInteger']","span[class*='currencyDecimal']","span[class*='currencyFraction']"]:
                for s in parent.select(sel):
                    parts.append(s.get_text(strip=True))
            txt = _clean_spaces("".join(parts))
            m = re.search(r'(R\$|\$)?\s*([\d\.\,]+)', txt)
            if m:
                sym = m.group(1) or "$"
                amt = _norm_amount_preserve_thousands(m.group(2))
                # guardar pero NO devolver aún
                if re.sub(r"[^\d]", "", amt) not in ("", "0"):
                    score = 0
                    cls_chain = " ".join(parent.get("class", []))
                    if re.search(r"(regular-price|sellingPrice)", cls_chain, re.I): score += 2
                    if "summary" in cls_chain: score -= 2
                    found.append((score, f"{sym}{amt}"))
        if found:
            found.sort(key=lambda x: x[0], reverse=True)
            return found[0][1]
    except Exception:
        pass
    return None




#JSON-LD robusto (Product -> offers)
def _iter_ldjson_objects(doc: str):
    """Itera objetos de todos los <script type="application/ld+json"> de forma robusta."""
    if not _HAS_BS4:
        return
    try:
        soup = BeautifulSoup(doc, "lxml")
    except Exception:
        return
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = (tag.string or tag.text or "").strip()
        if not raw:
            continue
        parsed = None
        # intento directo
        try:
            parsed = json.loads(raw)
        except Exception:
            # fix común: múltiples objetos pegados "}{"
            try:
                fixed = "[" + re.sub(r"}\s*{", "},{", raw) + "]"
                parsed = json.loads(fixed)
            except Exception:
                continue
        # normaliza a lista
        if isinstance(parsed, dict):
            parsed = [parsed]
        for obj in parsed or []:
            yield obj

def _pick_from_offers(offers) -> Optional[float]:
    """Dado un dict/list offers de schema.org, devuelve price válido (>0) si existe."""
    if isinstance(offers, list):
        for off in offers:
            v = _pick_from_offers(off)
            if v: return v
        return None
    if not isinstance(offers, dict):
        return None
    for key in ("price", "lowPrice", "highPrice"):
        if key in offers:
            try:
                val = float(str(offers[key]).replace(",", ".").strip())
                if val > 0:
                    return val
            except Exception:
                pass
    return None

def _extract_price_from_ldjson(doc: str) -> Optional[float]:
    "Busca Product/Offer/AggregateOffer en JSON-LD y devuelve un float > 0 si encuentra"
    try:
        for obj in _iter_ldjson_objects(doc):
            if not isinstance(obj, dict):
                continue
            t = obj.get("@type")
            # normaliza tipo a lista para facilitar matching
            types = t if isinstance(t, list) else [t]
            if any(tt == "Product" for tt in types):
                v = _pick_from_offers(obj.get("offers"))
                if v and v > 0:
                    return v
            if any(tt in ("Offer", "AggregateOffer") for tt in types):
                v = _pick_from_offers(obj)
                if v and v > 0:
                    return v
    except Exception as e:
        _log_price(f"LD+JSON parse error: {e}")
    return None




def extract_price(raw: str) -> str:
    """
    Pipeline paso-a-paso:
      1) Carrefour/VTEX: currencyContainer del precio del producto (evitando dynamic-weight y list-price)
      1c)visible .price -> "$56.00" (rehecho: recoge todos y elige el mayor, sin usar ancla)
      1c.1)Frecuento:ps-product_price-right (descarta <del>/<s>)
      1d)D1(VTEX CO):leer commertialOffer/spotPrice/Price/ListPrice/TotalValuePlusInterestRate
      2)VTEX:concatenación de spans(Code/Literal/Integer/Group/Decimal/Fraction)
      2b)currencyInteger/Group/.. bajo un mismo padre aunque no sea 'currencyContainer'
      3) data-fixed-price="true"
      4) Metadatos:
         4a)JSON-LD robusto (Product->offers: price/lowPrice/highPrice) con defer si es “pequeño”
         4b)Regex tolerante Offer/AggregateOffer con números con/sin comillas (con defer si es “pequeño”)
         4c)itemprop=price / og:price:amount (con defer si es “pequeño”)
      5)JSON/estado VTEX: sellingPrice / commertialOffer / Price / spotPrice
      5b)Heurística genérica CTA/adyacente (sin selector específico)
      6)Fallback con símbolo + filtros de contexto

    Además:
      - Si el candidato elegido es “pequeño” (< SMALL_PRICE_DEFER) y se detecta un precio grande local (con miles)
        fuera de contexto de 'antes/strike/PUM', se prefiere ese precio grande.
      - EXCEPCIÓN: en D1 (d1.com.co) NO se aplica ese override.
    """
    raw_norm = _clean_spaces(preclean_html(raw))
    candidates: List[tuple] = []

    # Símbolos de moneda (unificado) y versión estricta (no letras justo antes)
    CURRENCY_SYMS = r'(?:US\$|MX\$|S/\.?|R\$|B/\.|₡|₲|Gs\.?|\$)'
    STRICT_SYM = r'(?<![A-Za-z])' + CURRENCY_SYMS

    info = _currency_info(raw_norm)
    SYM_HINT = info["sym"]

    # Heurística CTA genérica (sin selector específico) 
    CTA_WORDS = [
        "comprar", "adicionar", "adiciona", "aggiungi", "add", "añadir", "agregar",
        "carrito", "carrinho", "cart", "bag", "basket", "cesta", "buy", "shop", "checkout"
    ]
    DISCOUNT_WORDS_BAD = [  # señales de "precio anterior"
        "antes", "list", "list-price", "tachado", "strikethrough", "line-through"
    ]
    DISCOUNT_WORDS_GOOD = [  # señales de "precio actual" en promos
        "por", "agora", "ahora", "now", "hoje"
    ]
    PHONE_RX = re.compile(r'(?:0?800|0800|300\d)[\s\-]*\d{2,}|\d{2,3}\s*\d{3,}\s*\d{3,}', re.I)
    URL_NEAR_RX = re.compile(r'https?://', re.I)

    def _has_any_class(el, substrs):
        try:
            cls = " ".join(el.get("class", []))
            return any(s in cls for s in substrs)
        except Exception:
            return False

    def _near_text(el, max_up=3, max_siblings=4):
        "Texto de elemento, padres (hasta 3) y algunos hermanos; para evaluar contexto."
        parts = []
        try:
            parts.append(el.get_text(" ", strip=True))
            p = el
            up = 0
            while p and up < max_up:
                p = p.parent
                if not p:
                    break
                parts.append(p.get_text(" ", strip=True))
                up += 1
            # algunos hermanos del padre inmediato
            if el.parent:
                sibs = list(el.parent.find_all(recursive=False))
                for s in sibs[:max_siblings]:
                    if s is el:
                        continue
                    parts.append(s.get_text(" ", strip=True))
        except Exception:
            pass
        low = _clean_spaces(" ".join(parts)).lower()
        return low

    def _looks_like_pum_context(ctx: str) -> bool:
        
        ctx = ctx.lower()

        # Señales positivas: si vemos estas clases/palabras cerca, no es PUM/antes/ahorro.
        POSITIVE_MARKERS = [
            "base__price",        
            "current-price", "selling-price", "final-price",
            "sf-price__regular", "price__current", "price-to-pay"
        ]
        if any(p in ctx for p in POSITIVE_MARKERS):
            return False

        # Señales de promo/PUM/impuestos 
        promo_bad = any(p in ctx for p in [
            "2x", "3x", "combo", "promo", "oferta", "desconto", "descuento", "leve", "pague"
        ])
        unit_bad = any(p in ctx for p in [
            " c/u", "/kg", "/ kg", "por kg", "/g", "/ g", "por g",
            "/l", "/ l", "por l", "/ml", "/ ml", "por ml",
            "/100", "100 g", "100g", "pum", "gramo", "por gramo", "unid", "unidade", "unidad", "por unidad"
        ])

        x_unit_bad = any(p in ctx for p in [
            " x ml", " x g", " x kg", " x l", " x lt", " x unidad", " x un", " x unid"
        ])


        tax_bad = any(p in ctx for p in [
            "sin impuestos", "sem impostos", "pricewithouttaxes",
            "sin iva", "con iva", "iva incl", "iva excl", "iva incluido", "iva excluido"
        ])

        # Señales de precio anterior / tachado / ahorro
        strike_bad = any(p in ctx for p in [
            "antes", "list", "list-price", "old-price", "listprice",
            "tachado", "strikethrough", "line-through",
            "prod-crossed-out__price", "special-off", "ahorro", "save", "saving", "ahorra", "rebaja"
        ])


        if re.search(r'\b\d+[.,]?\d*\s*(?:x|por)\s*(?:ml|g|kg|l|lt|un|unid|unidad)\b', ctx, re.I):
            return True

        return promo_bad or unit_bad or x_unit_bad or tax_bad or strike_bad


    def _score_price_context(el, sym, amt_str):
        """
        Puntúa el match por contexto:
        + CTA cerca
        + 'por'/'agora/ahora' favorece
        - 'antes'/'list' y similares penaliza
        - teléfonos / URLs / PUM
        """
        score = 0
        low = _near_text(el)

        # Señales positivas
        if any(w in low for w in CTA_WORDS):
            score += 3
        if any(w in low for w in DISCOUNT_WORDS_GOOD):
            score += 1

        # Señales negativas
        if any(w in low for w in DISCOUNT_WORDS_BAD):
            score -= 2
        if PHONE_RX.search(low):
            score -= 3
        if URL_NEAR_RX.search(low):
            score -= 2
        if _looks_like_pum_context(low):
            score -= 3

        # Botón/CTA por clases comunes
        if _has_any_class(el, ["btn", "button", "buy", "cart", "carrinho", "carrito", "cta"]):
            score += 2
        if getattr(el, "name", None) == "button":
            score += 2
        if getattr(el, "name", None) == "a" and (el.get("href") or el.get("onclick")):
            score += 1

        # valor razonable (pequeño suele ser el precio actual en 'de/por')
        try:
            v = float(amt_str.replace(",", "."))
            if v <= 0:
                score -= 2
            if v > 999999:  # evita teléfonos 
                score -= 3
        except Exception:
            pass

        return score, low

    def _finalize_local(v: str) -> str:
        s = (v or "").strip()
        # a) Si ya tiene símbolo + dígito se respeta.
        if re.match(rf'^{CURRENCY_SYMS}\s*\d', s):
            return s
        # b) Si trae decimales aunque no tenga símbolo, prefija el hint.
        if re.search(r'\d+[.,]\d{2}\b', s):
            return (SYM_HINT + s) if not re.match(rf'^{CURRENCY_SYMS}', s) else s
        # c) Convertir a float y formatear por moneda local.
        n = _money_to_float_for_threshold(s)
        return _fmt_money_local(raw_norm, n) if n > 0 else s

    def _find_big_local_price(raw_txt: str) -> str:
        REQUIRE_SYMBOL_FOR_BIG = bool(int(os.getenv("PRICE_REQUIRE_SYMBOL_FOR_BIG", "1")))
        L = _clean_spaces(re.sub(r"<[^>]+>", " ", raw_txt))
        L_lower_no_diac = _strip_diacritics(L.lower())
        num_rx = re.compile(
            r'(?:(S/|R\$|\$|₡|B/\.|₲|Gs\.?)\s*[:\.]?\s*)?'  
            r'('
            r'\d{1,3}(?:[.\s]\d{3})+(?:[.,]\d{2})?'          
            r'|\d{4,}(?:[.,]\d{2})?'                         
            r')'
            r'(?!\d)',
            re.I
        )
        ANCHOR_WORDS = (
            "precio", "preço", "preco", "precio final", "precio web", "precio online",
            "precio regular", "precio normal", "precio sin descuento", "precio hoy",
            "price", "listprice", "spotprice"
        )
        NEAR_WIN = 120
        anchor_rx = re.compile(r"\b(" + "|".join(map(re.escape, ANCHOR_WORDS)) + r")\b", re.I)
        anchor_rx_nd = re.compile(
            r"\b(" + "|".join(map(re.escape, tuple(_strip_diacritics(w) for w in ANCHOR_WORDS))) + r")\b",
            re.I
        )

        def _near_anchor(pos: int) -> bool:
            a = max(0, pos - NEAR_WIN)
            b = min(len(L), pos + NEAR_WIN)
            seg = L[a:b]
            seg_nd = L_lower_no_diac[a:b]
            return (anchor_rx.search(seg) is not None) or (anchor_rx_nd.search(seg_nd) is not None)

        BAD_NEAR = (
            "ahorra", "ahorro", "descuento", "rebaja", "%", "antes", "tachado", "strike",
            "/kg", "por kg", "/ g", "por g", "/ l", "por l", " c/u", "unidad", "unid",
            "installments", "numberofinstallments", "interest", "interes",
            "paymentsystem", "payment", "visa", "mastercard", "diners", "american express",
            "googletagmanager", "google_tag_manager", "flashtalking", "servedby",
            "optimonk", "iframe", "container/", "cb=", "v=", "utm_", "gclid", "fbq(",
            "tarjeta", "cencosud", "bono", "beneficio", "beneficios", "puntos", "club", "cupón", "cupon", "cashback"

        )

        def _bad_ctx(pos: int) -> bool:
            a = max(0, pos - 160)
            b = min(len(L_lower_no_diac), pos + 160)
            ctx = L_lower_no_diac[a:b]
            return any(bad in ctx for bad in BAD_NEAR)

        def _to_float_any(txt: str) -> Optional[float]:
            t = txt.replace("\xa0", "").replace("&nbsp;", "").strip()
            try:
                if "," in t and "." in t:
                    if t.rfind(",") > t.rfind("."):
                        return float(t.replace(".", "").replace(",", "."))
                    else:
                        return float(t.replace(",", ""))
                if "," in t:
                    if re.search(r",\d{1,2}$", t):
                        return float(t.replace(".", "").replace(",", "."))
                    return float(t.replace(",", ""))
                return float(t)
            except Exception:
                return None

        cands = []
        for m in num_rx.finditer(L):
            sym = (m.group(1) or "").strip()
            raw_num = m.group(2).strip()
            pos = m.start(2)

            digits_only = re.sub(r"\D", "", raw_num)
            if len(digits_only) >= 8:
                _log_price(f"[LOCAL] descartado '{raw_num}' por longitud={len(digits_only)} (parece id/ean/hash)")
                continue
            if REQUIRE_SYMBOL_FOR_BIG and not sym:
                _log_price(f"[LOCAL] descartado '{raw_num}' por no tener símbolo y REQUIRE_SYMBOL_FOR_BIG=1")
                continue
            if _bad_ctx(pos):
                a = max(0, pos - 80)
                b = min(len(L_lower_no_diac), pos + 80)
                ctx_preview = L_lower_no_diac[a:b].replace("\n", " ")
                _log_price(f"[LOCAL] descartado '{sym}{raw_num}' por contexto: '{ctx_preview[:140]}'")
                continue

            valf = _to_float_any(raw_num)
            if valf is None:
                continue
            near = _near_anchor(pos)
            cands.append((valf, sym, raw_num, near))

            a = max(0, pos - 80)
            b = min(len(L), pos + 80)
            ctx_preview = _clean_spaces(L[a:b])
            _log_price(f"[LOCAL] cand={sym}{raw_num} -> {valf:.3f} anchored={near} ctx='{ctx_preview[:140]}'")

        if not cands:
            return ""
        anchored = [c for c in cands if c[3]]
        pool = anchored or cands
        best = max(pool, key=lambda x: x[0])
        scope = "anchored" if anchored else "all"
        _log_price(f"[LOCAL] best-from-{scope}: {best[1]}{best[2]} -> {best[0]:.3f} anchored={best[3]}")
        out_txt = (best[1] or SYM_HINT) + best[2]
        if not re.match(rf'^{CURRENCY_SYMS}', out_txt):
            out_txt = SYM_HINT + out_txt
        return out_txt

    def _money_to_float_for_threshold(s: str) -> float:
        m = re.search(r'([\d\.,]+)', s or "")
        if not m:
            return 0.0
        t = m.group(1)
        if '.' in t and ',' in t:
            t = t.replace('.', '').replace(',', '.')
        else:
            if '.' in t and len(t.rsplit('.', 1)[-1]) == 3:
                t = t.replace('.', '')
            t = t.replace(',', '.')
        try:
            return float(t)
        except Exception:
            return 0.0

    big_local_hint = _find_big_local_price(raw_norm)
    jsonld_small_backup = ""

    #(1) CARREFOUR/VTEX: currencyContainer
    try:
        if _HAS_BS4:
            soup = BeautifulSoup(raw_norm, "lxml")

            # 1a) Carrefour
            if not candidates:
                for cont in soup.select("span.valtech-carrefourar-product-price-0-x-currencyContainer"):
                    if _is_listprice_class(cont.get("class", [])):
                        _log_price("descartado Carrefour por list-price")
                        continue
                    parent_classes = " ".join(cont.parent.get("class", [])) if cont.parent else ""
                    if "dynamic-weight-price-0-x-" in parent_classes:
                        _log_price("descartado Carrefour por dynamic-weight")
                        continue
                    txt = _clean_spaces(cont.get_text(separator="", strip=True))
                    mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                    if mtxt:
                        sym = mtxt.group(1) or SYM_HINT
                        amt = _norm_amount_preserve_thousands(mtxt.group(2))
                        val = f"{sym}{amt}"
                        candidates.append(("carrefour_container_text", val, "Carrefour currencyContainer"))
                        _log_price(f"Carrefour product-price -> {val}")
                        break

            # 1b) Genérico VTEX product-price
            if not candidates:
                for cont in soup.select("span[class*='product-price-0-x-currencyContainer']"):
                    if _is_listprice_class(cont.get("class", [])):
                        _log_price("descartado product-price por list-price")
                        continue
                    parent_classes = " ".join(cont.parent.get("class", [])) if cont.parent else ""
                    if "dynamic-weight-price-0-x-" in parent_classes or _has_ancestor_class(cont, r"(?:strikePrice|strike)", 4):
                        _log_price("descartado product-price por dynamic-weight/strike")
                        continue
                    around = (cont.parent.get_text(" ", strip=True) if cont.parent else "")
                    if _looks_like_pum_context(around):
                        _log_price("descartado product-price por contexto PUM/Antes")
                        continue
                    txt = _clean_spaces(cont.get_text(separator="", strip=True))
                    mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                    if mtxt:
                        sym = mtxt.group(1) or SYM_HINT
                        amt = _norm_amount_preserve_thousands(mtxt.group(2))
                        val = f"{sym}{amt}"
                        candidates.append(("vtex_container_text", val, "product-price currencyContainer"))
                        _log_price(f"VTEX product-price container -> {val}")
                        break

            # 1b.2) Magento: price-box del producto principal
            if not candidates:
                box = soup.select_one("div.price-box.price-final_price[data-product-id]")
                if box:
                    # (a) meta itemprop=price
                    mmeta = box.select_one("meta[itemprop='price'][content]")
                    if mmeta and mmeta.get("content"):
                        amt = _norm_amount_preserve_thousands(mmeta["content"])
                        sym = SYM_HINT
                        vis = box.select_one("span.price")
                        if vis:
                            m = re.search(r'^(S/|R\$|\$|₡|₲)', vis.get_text(strip=True))
                            if m:
                                sym = m.group(1)
                        val = f"{sym}{amt}"
                        candidates.append(("magento_price_box_meta", val, "Magento price-box meta[itemprop=price]"))
                        _log_price(f"Magento price-box (meta) -> {val}")
                    # (b) data-price-amount
                    if not candidates:
                        w = box.select_one("[data-price-type='finalPrice'][data-price-amount]")
                        if w and w.has_attr("data-price-amount"):
                            try:
                                num = float(str(w["data-price-amount"]).replace(",", "."))
                                val = _fmt_money_local(raw_norm, num)
                                candidates.append(("magento_price_box_amount", val, "Magento data-price-amount finalPrice"))
                                _log_price(f"Magento price-box (amount) -> {val}")
                            except Exception:
                                pass
                    # (c) visible span.price
                    if not candidates:
                        vis = box.select_one("span.price")
                        if vis:
                            txt = _clean_spaces(vis.get_text(strip=True))
                            m = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                            if m:
                                sym = m.group(1) or SYM_HINT
                                amt = _norm_amount_preserve_thousands(m.group(2))
                                val = f"{sym}{amt}"
                                candidates.append(("magento_price_box_visible", val, "Magento price-box span.price"))
                                _log_price(f"Magento price-box (visible) -> {val}")

            # 1c.1) Frecuento: ps-product__price-right (descarta <del>/<s>)
            if not candidates:
                boxes = soup.select("h4.ps-product__price-right, *[class*='ps-product__price-right']")
                best_num = -1.0
                best_val = ""
                def _cls_to_str(c):
                    if isinstance(c, (list, tuple)):
                        return " ".join(map(str, c)).lower()
                    return str(c or "").lower()
                for box in boxes:
                    for bad in box.find_all(["del", "s"]):
                        bad.extract()
                    for bad in box.find_all(True, class_=lambda c: c and any(k in _cls_to_str(c) for k in ["price-mobile","mobile","old","list","strike","tach"])):
                        bad.extract()
                    direct_text = []
                    for child in box.children:
                        if isinstance(child, NavigableString):
                            t = str(child)
                            if t and t.strip():
                                direct_text.append(t.strip())
                    joined = " ".join(direct_text)
                    for m in re.finditer(rf'(?:{CURRENCY_SYMS})?\s*([0-9]{{1,3}}(?:[.,][0-9]{{3}})*[.,][0-9]{{2}})', joined):
                        amt_raw = m.group(1)
                        amt = _norm_amount_preserve_thousands(amt_raw)
                        val = f"{SYM_HINT}{amt}"
                        num = _money_to_float_for_threshold(val)
                        if num > best_num:
                            best_num = num
                            best_val = val
                if best_val:
                    candidates.append(("frecuento_price_right", best_val, "ps-product__price-right (direct-text max)"))
                    _log_price(f"Frecuento ps-product__price-right (max) -> {best_val}")

            # 1c.2) AutoMercado (CR): span.medium-text con ₡/$ como texto directo (no tachado)
            if not candidates:
                try:
                    boxes = soup.select("span.medium-text")
                    found_vals = []
                    for box in boxes:
                        if _has_ancestor_class(box, r"(?:strikePrice|strike|tach)", 5):
                            continue
                        txt = _clean_spaces(box.get_text(separator="", strip=True))
                        if not re.search(rf"{CURRENCY_SYMS}", txt):
                            continue
                        m = re.search(rf'{CURRENCY_SYMS}\s*([\d]{{1,3}}(?:[.,]\d{{3}})*(?:[.,]\d{{2}})?|[\d]+)', txt)
                        if not m:
                            continue
                        amt = _norm_amount_preserve_thousands(m.group(1))
                        sym_match = re.search(rf"{CURRENCY_SYMS}", txt)
                        sym = sym_match.group(0) if sym_match else SYM_HINT
                        val = f"{sym}{amt}"
                        found_vals.append((_money_to_float_for_threshold(val), val))
                    if found_vals:
                        found_vals.sort(key=lambda t: t[0], reverse=True)
                        best_val = found_vals[0][1]
                        candidates.append(("automercado_medium_text", best_val, "span.medium-text"))
                        _log_price(f"AutoMercado span.medium-text -> {best_val}")
                except Exception as e:
                    _log_price(f"AutoMercado medium-text error: {e}")



         # 1c.3) Precio actual con clase base__price (evita 'old' y 'ahorro')
            if not candidates and _HAS_BS4:
                try:
                    soup = BeautifulSoup(raw_norm, "lxml")
                    nodes = soup.select(".base__price")
                    for node in nodes:
                        # Texto directo del precio actual
                        txt = _clean_spaces(node.get_text(" ", strip=True))
                        m = re.search(rf"{CURRENCY_SYMS}\s*([\d]{{1,3}}(?:[.,]\d{{3}})*(?:[.,]\d{{2}})?)", txt)
                        if m:
                            amt = _norm_amount_preserve_thousands(m.group(1))
                            val = f"{SYM_HINT}{amt}"
                            candidates.append(("base_price_class", val, ".base__price (precio actual)"))
                            _log_price(f"base__price -> {val}")
                            break
                except Exception as e:
                    _log_price(f"base__price error: {e}")






            # 1c.3) PlazaVea (PE - VTEX): precio online del PDP
            if not candidates:
                try:
                    box = soup.select_one("div.ProductCard__price.ProductCard__price--online div.ProductCard__content__price")
                    if box:
                        cur = box.select_one(".ProductCard__price__currency")
                        ent = box.select_one(".ProductCard__price__integer")
                        dec = box.select_one(".ProductCard__price__decimal")
                        if ent and dec:
                            sym = (cur.get_text(strip=True) if cur else "S/").replace("S/.", "S/").replace("s/", "S/").strip()
                            amt = _norm_amount_preserve_thousands(f"{ent.get_text(strip=True)}{dec.get_text(strip=True)}")
                            val = f"{sym}{amt}" if sym in ("S/", "R$") else f"{sym} {amt}"
                            candidates.append(("plazavea_online_price", val, "PlazaVea ProductCard online"))
                            _log_price(f"PlazaVea online -> {val}")
                    if not candidates:
                        root = soup.select_one("div.ProductCard.ga-product-item[data-ga-price]")
                        if root and root.get("data-ga-price"):
                            p = root["data-ga-price"].strip()
                            if re.search(r'^\d+(?:[.,]\d+)?$', p):
                                amt = _norm_amount_preserve_thousands(p)
                                val = f"S/{amt}"
                                candidates.append(("plazavea_ga_price", val, "PlazaVea data-ga-price"))
                                _log_price(f"PlazaVea data-ga-price -> {val}")
                except Exception as e:
                    _log_price(f"PlazaVea block error: {e}")

            # WooCommerce / CasaRica
            if not candidates:
                try:
                    el = soup.select_one("#producto-precio")
                    if el:
                        txt = _clean_spaces(el.get_text(separator=" ", strip=True))
                        mtxt = re.search(rf'({CURRENCY_SYMS})\s*[:\.]?\s*([\d\.\,]+)', txt)
                        if mtxt and re.search(r'\d', mtxt.group(2)):
                            sym = mtxt.group(1) or SYM_HINT
                            amt = _norm_amount_preserve_thousands(mtxt.group(2))
                            val = f"{sym}{amt}"
                            candidates.append(("woocommerce_primary_price", val, "#producto-precio"))
                            _log_price(f"#producto-precio -> {val}")
                    if not candidates:
                        summary = soup.select_one(".entry-summary, .summary, .product-summary, article.product .summary")
                        if summary:
                            el = summary.select_one("ins .amount, ins .woocommerce-Price-amount, ins .ecommercepro-Price-amount")
                            if not el:
                                for cand in summary.select(".price .amount, .woocommerce-Price-amount, .ecommercepro-Price-amount, [itemprop='price']"):
                                    if any(p.name in ('del', 's') for p in cand.parents if getattr(p, 'name', None)):
                                        continue
                                    if _has_ancestor_class(cand, r"(?:strikePrice|strike|tach|old|list)", 5):
                                        continue
                                    el = cand
                                    break
                            if el:
                                txt = _clean_spaces(el.get_text(separator=" ", strip=True))
                                mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                                if mtxt:
                                    sym = mtxt.group(1) or SYM_HINT
                                    amt = _norm_amount_preserve_thousands(mtxt.group(2))
                                    val = f"{sym}{amt}"
                                    candidates.append(("woocommerce_primary_price", val, "summary .price"))
                                    _log_price(f"Woo primary -> {val}")
                except Exception as e:
                    _log_price(f"Woo primary block error: {e}")



            # Salemma (PY): precio principal dentro de <p class="pricedetails-off"> ... "Gs. 17.400 por unidad"
            if not candidates:
                try:
                    soup = BeautifulSoup(raw_norm, "lxml")
                    for ptag in soup.select("p.pricedetails-off"):
                        txt = _clean_spaces(ptag.get_text(" ", strip=True))
                        m = re.search(rf'({CURRENCY_SYMS})\s*([\d\.\,]+)', txt, re.I)
                        if not m:
                            continue
                        # Nota: en Salemma "por unidad" es el precio final, ya no se filtra por PUM (ver parche 1)
                        sym = m.group(1) or SYM_HINT
                        amt = _norm_amount_preserve_thousands(m.group(2))
                        val = f"{sym}{amt}"
                        candidates.append(("salemma_pricedetails", val, "Salemma p.pricedetails-off"))
                        _log_price(f"Salemma p.pricedetails-off -> {val}")
                        break
                except Exception as e:
                    _log_price(f"Salemma block error: {e}")


            

            # 1c) visible .price (sin ancla, elige el mayor)
            if not candidates:
                found: List[Tuple[float, str, str]] = []  # (num, "$x.xx", txt_full)
                for cont in soup.select(".price"):
                    cls = " ".join(cont.get("class", []))
                    if any(b in cls for b in ["old", "list", "tach", "strike"]):
                        _log_price("descartado .price por clase tach/list")
                        continue
                    if _has_ancestor_class(cont, r"(?:strikePrice|strike|tach)", 5):
                        _log_price("descartado .price por ancestro strike")
                        continue
                    if _in_related_section(cont):
                        _log_price("descartado .price en sección relacionados/upsell/carousel")
                        continue
                    if any(p.name in ("del", "s") for p in cont.parents if getattr(p, "name", None)):
                        _log_price("descartado .price por estar dentro de <del>/<s>")
                        continue
                    txt_full = _clean_spaces(cont.get_text(separator="", strip=True))
                    mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt_full)
                    if not mtxt:
                        continue
                    sym = mtxt.group(1) or SYM_HINT
                    amt = _norm_amount_preserve_thousands(mtxt.group(2))
                    val = f"{sym}{amt}"
                    found.append((_money_to_float_for_threshold(val), val, txt_full))
                if found:
                    found.sort(key=lambda t: t[0], reverse=True)
                    _, best_val, _ = found[0]
                    candidates.append(("visible_price_class", best_val, ".price visible (max)"))
                    _log_price(f".price visible -> {best_val}")

            # 1d) VTEX: sellingPrice
            if not candidates:
                try:
                    cont = soup.select_one("div[class*='sellingPrice'] span[class*='currencyContainer']")
                    if cont:
                        if _has_ancestor_class(cont, r"(?:^|[-\s])(?:strikePrice|strike)(?:[-\s]|$)", 5):
                            _log_price("descartado sellingPrice por ancestro strike")
                        else:
                            txt = _clean_spaces(cont.get_text(separator="", strip=True))
                            mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                            if mtxt:
                                sym = mtxt.group(1) or SYM_HINT
                                amt = _norm_amount_preserve_thousands(mtxt.group(2))
                                val = f"{sym}{amt}"
                                candidates.append(("vtex_sellingPrice_container", val, "sellingPrice currencyContainer"))
                                _log_price(f"VTEX sellingPrice container -> {val}")
                                return _finalize_local(val)
                    if not candidates:
                        box = soup.select_one("div[class*='sellingPrice']")
                        if box:
                            classes_chain = " ".join(box.get("class", []))
                            if re.search(r"(?:^|[-\s])(?:strikePrice|strike)(?:[-\s]|$)", classes_chain, re.I):
                                _log_price("descartado sellingPrice box por clase strike")
                            else:
                                parts = []
                                for sel in [
                                    "span[class*='currencyCode']",
                                    "span[class*='currencyLiteral']",
                                    "span[class*='currencyInteger']",
                                    "span[class*='currencyGroup']",
                                    "span[class*='currencyDecimal']",
                                    "span[class*='currencyFraction']",
                                ]:
                                    for s in box.select(sel):
                                        parts.append(s.get_text(strip=True))
                                txt = _clean_spaces("".join(parts))
                                mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                                if mtxt:
                                    sym = mtxt.group(1) or SYM_HINT
                                    amt = _norm_amount_preserve_thousands(mtxt.group(2))
                                    val = f"{sym}{amt}"
                                    candidates.append(("vtex_sellingPrice_segmented", val, "sellingPrice segmented spans"))
                                    _log_price(f"VTEX sellingPrice segmented -> {val}")
                                    return _finalize_local(val)
                except Exception as e:
                    _log_price(f"VTEX sellingPrice error: {e}")


            # 1e) VTEX variante "regular-price" (ej. Bretas)
            if not candidates:
                try:
                    conts = soup.select(
                        "div[class*='regular-price'] span[class*='currencyContainer'], "
                        "span[class*='currencyContainer']"
                    )
                    found = []
                    for cont in conts:
                        chain = " ".join((cont.get("class") or [])) + " " + " ".join(((cont.parent or {}).get("class") or []))
                        # descartar contenedores problemáticos
                        if re.search(r"(summary|hide-price|minicart|cart|shelf|list)", chain, re.I):
                            continue
                        if _has_ancestor_class(cont, r"(?:strikePrice|strike)", 5):
                            continue

                        around = (cont.parent.get_text(" ", strip=True) if cont.parent else "")
                        if _looks_like_pum_context(around):
                            # <- evita agarrar "R$ 4,11 x ml" (PUM)
                            _log_price("descartado currencyContainer por contexto PUM/Antes")
                            continue

                        txt = _clean_spaces(cont.get_text(separator="", strip=True))
                        mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                        if not mtxt:
                            continue
                        sym = (mtxt.group(1) or SYM_HINT or "").strip() or "R$"
                        amt = _norm_amount_preserve_thousands(mtxt.group(2))

                        # descarta ceros
                        if re.sub(r"[^\d]", "", amt) in ("", "0"):
                            continue


                        # chequeo PUM adicional en cadena extendida (sube algunos niveles)
                        pctx = []
                        box = cont
                        for _ in range(4):
                            if not box: break
                            try:
                                pctx.append(box.get_text(" ", strip=True))
                            except Exception:
                                pass
                            box = getattr(box, "parent", None)
                        pctx_low = _clean_spaces(" ".join(pctx)).lower()
                        if _looks_like_pum_context(pctx_low):
                            _log_price("descartado currencyContainer (1e) por PUM extendido")
                            continue



                        val = f"{sym}{amt}"
                        # pequeño score por señales positivas del ancestro
                        score = 0
                        anc = " ".join((cont.parent or {}).get("class") or [])
                        if re.search(r"(regular-price|sellingPrice)", anc, re.I): score += 2
                        if re.search(r"(bretas|carulla|exito|paodeacucar|jumbo)", chain, re.I): score += 1
                        found.append((score, val))

                    if found:
                        found.sort(key=lambda x: (x[0], float(re.sub(r"[^\d\.]", "", x[1].replace(",", ".")))), reverse=True)
                        val = found[0][1]
                        candidates.append(("vtex_regularPrice_container", val, "regular/visible currencyContainer"))
                        _log_price(f"VTEX regular/sanitized container -> {val}")
                        # NOTA: **no** hacemos return aquí; dejamos que otros pasos (JSON, etc.) compitan
                except Exception as e:
                    _log_price(f"VTEX regular-price error: {e}")


            


            # Biggie:
            if not candidates:
                try:
                    node = soup.select_one("p.priceArticle span")
                    if node:
                        txt = _clean_spaces(node.get_text(" ", strip=True))
                        m = re.search(r'(?:₲|Gs\.?)?\s*[:\.]?\s*([\d\.]+(?:,\d{2})?)', txt, re.I)
                        if m:
                            amt = _norm_amount_preserve_thousands(m.group(1))
                            val = f"₲{amt}"
                            candidates.append(("biggie_priceArticle", val, "Biggie priceArticle"))
                            _log_price(f"Biggie priceArticle -> {val}")
                except Exception as _e:
                    _log_price(f"Biggie selector error: {_e}")

            # Biggie fallback:
            if not candidates:
                try:
                    m = re.search(r'window\.__NUXT__=\([^)]*?price\s*=\s*(\d{3,})', raw_norm)
                    if m:
                        amt_num = m.group(1)
                        amt = _norm_amount_preserve_thousands(amt_num)
                        val = f"₲{amt}"
                        candidates.append(("biggie_nuxt_price", val, "Biggie __NUXT__ price"))
                        _log_price(f"Biggie __NUXT__ price -> {val}")
                except Exception as _e:
                    _log_price(f"Biggie __NUXT__ parse error: {_e}")

            # LaComer (MX)
            if not candidates:
                try:
                    node = soup.select_one(
                        "span.txt-without-line, span.txt-without-line.ng-binding, "
                        "span.txt-whitout-line, span.txt-whitout-line.ng-binding"
                    )
                    if node:
                        txt = _clean_spaces(node.get_text(" ", strip=True))
                        txt = re.sub(r'\bM\.?\s*N\.?\b', '', txt, flags=re.I) 
                        txt = re.sub(r'\b(pieza|pza|pz|unidad(?:es)?|unid)\b', '', txt, flags=re.I)
                        m = re.search(r'(?:R\$|\$)\s*[:\.]?\s*([\d]{1,3}(?:[.\s]\d{3})*(?:[.,]\d{2})?|[\d]+(?:[.,]\d{2})?)', txt)
                        if m:
                            amt = _norm_amount_preserve_thousands(m.group(1))
                            val = f"{SYM_HINT}{amt}"
                            candidates.append(("lacomer_txt_line", val, "LaComer txt-(w)hithout-line"))
                            _log_price(f"LaComer txt-(w)hithout-line -> {val}")
                    if not candidates:
                        hid = soup.select_one("input#artPrlin[value], input[name='artPrlin'][value], input[name='artPrven'][value]")
                        if hid and hid.get("value"):
                            v = hid["value"].strip()
                            if re.search(r'^\d+(?:[.,]\d+)?$', v):
                                if soup.find(string=re.compile(r'\bM\.N\.\b', re.I)) or re.search(r'priceCurrency.{0,40}MXN', raw_norm, re.I):
                                    amt = _norm_amount_preserve_thousands(v)
                                    val = f"{SYM_HINT}{amt}"
                                    candidates.append(("lacomer_hidden_price", val, "LaComer hidden artPrlin/artPrven"))
                                    _log_price(f"LaComer hidden -> {val}")
                except Exception as e:
                    _log_price(f"LaComer block error: {e}")

            # Alsuper (Angular)
            if not candidates:
                try:
                    box = soup.select_one("div.as-price-container")
                    if box:
                        lab = box.select_one(
                            "mat-label.as-discount-price, "
                            "mat-label.as-font-red-blood, "
                            "mat-label:not([class*='line-through']):not([class*='original'])"
                        )
                        def _grab_val(node):
                            txt = _clean_spaces(node.get_text(separator="", strip=True))
                            m = re.search(rf'({CURRENCY_SYMS})\s*([\d\.\,]+)', txt)
                            if not m:
                                return None
                            sym = m.group(1) or SYM_HINT
                            amt = _norm_amount_preserve_thousands(m.group(2))
                            return f"{sym}{amt}"
                        if lab:
                            val = _grab_val(lab)
                            if val:
                                candidates.append(("alsuper_vigente_label", val, "Alsuper price-container (vigente)"))
                                _log_price(f"Alsuper vigente -> {val}")
                        if not candidates:
                            for n in box.select("*"):
                                cls = " ".join(n.get("class", []))
                                if re.search(r"(line-through|original)", cls, re.I):
                                    continue
                                val = _grab_val(n)
                                if val:
                                    candidates.append(("alsuper_container_any", val, "Alsuper price-container (fallback)"))
                                    _log_price(f"Alsuper fallback container -> {val}")
                                    break
                except Exception as e:
                    _log_price(f"Alsuper parse error: {e}")

            # Pão de Açúcar: CurrentPrice (evita PUM/ComparativePrice)
            if not candidates:
                try:
                    host = soup.select_one("div[class*='CurrentPrice']")
                    if host:
                        aria = host.get("aria-label", "") or ""
                        m = re.search(r'(R\$)\s*([\d\.\,]+)', aria)
                        if not m:
                            node = host.select_one("p")
                            txt = _clean_spaces(node.get_text(separator="", strip=True)) if node else ""
                            m = re.search(r'(R\$)\s*([\d\.\,]+)', txt)
                        if m:
                            sym = m.group(1)
                            amt = _norm_amount_preserve_thousands(m.group(2))
                            val = f"{sym}{amt}"
                            around = " ".join([aria, host.get_text(" ", strip=True)]).lower()
                            is_comparative = "comparativeprice" in around
                            is_pum_generic = (
                                re.search(r'\bpre(ç|c)o\s+por\b', around, re.I) or
                                re.search(r'\bpor\s+(?:\d+(?:[.,]\d+)?\s*)?(?:kg|g|l|lt|ml|un|unid|unidade|m|cm|litro?s?|quilo?s?)\b', around, re.I)
                            )
                            if not is_comparative and not is_pum_generic:
                                candidates.append(("paodeacucar_currentprice", val, "Pão de Açúcar CurrentPrice"))
                                _log_price(f"Pão de Açúcar CurrentPrice -> {val}")
                    if not candidates:
                        node = soup.select_one("a[class*='Price-sc-']")
                        if node:
                            txt = _clean_spaces(node.get_text(separator="", strip=True))
                            m = re.search(r'(R\$)\s*([\d\.\,]+)', txt)
                            if m:
                                sym = m.group(1)
                                amt = _norm_amount_preserve_thousands(m.group(2))
                                val = f"{sym}{amt}"
                                candidates.append(("pa_modal_price", val, "Pão de Açúcar modal Price"))
                                _log_price(f"Pão de Açúcar modal Price -> {val}")
                except Exception as e:
                    _log_price(f"Pão de Açúcar CurrentPrice error: {e}")

            # PriceSmart (Vue/Nuxt)
            if not candidates:
                try:
                    node = soup.select_one(".product-price .sf-price__regular, .sf-price__regular")
                    if node:
                        txt = _clean_spaces(node.get_text(" ", strip=True))
                        m = re.search(r'(?:US?\$|\$)\s*([\d]{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?)', txt)
                        if m:
                            amt = _norm_amount_preserve_thousands(m.group(1))
                            val = f"{SYM_HINT}{amt}"
                            candidates.append(("pricesmart_sf_regular", val, "PriceSmart sf-price__regular"))
                            _log_price(f"PriceSmart regular -> {val}")
                except Exception as e:
                    _log_price(f"PriceSmart block error: {e}")

    except Exception as e:
        _log_price(f"BS4 containers error: {e}")

    # (2) VTEX: concatenación de spans 
    if not candidates and _HAS_BS4:
        try:
            soup = BeautifulSoup(raw_norm, "lxml")
            for cont in soup.select("span[class*='currencyContainer']"):
                if _has_ancestor_class(cont, r"(?:strikePrice|strike|tach)", 5):
                    _log_price("descartado currencyContainer por ancestro strike")
                    continue

                # Contexto inmediato (padre)
                around = (cont.parent.get_text(" ", strip=True) if cont.parent else "")
                if _looks_like_pum_context(around):
                    _log_price("descartado currencyContainer por contexto PUM/Antes")
                    continue

                # PUM extendido: subir varios ancestros, no solo el padre inmediato
                pctx = []
                box = cont
                for _ in range(4):
                    if not box:
                        break
                    try:
                        pctx.append(box.get_text(" ", strip=True))
                    except Exception:
                        pass
                    box = getattr(box, "parent", None)
                pctx_low = _clean_spaces(" ".join(pctx)).lower()
                if _looks_like_pum_context(pctx_low):
                    _log_price("descartado currencyContainer (2) por PUM extendido")
                    continue

                # Extrae y arma el valor segmentado
                parts = []
                for sel in [
                    "span[class*='currencyCode']",
                    "span[class*='currencyLiteral']",
                    "span[class*='currencyInteger']",
                    "span[class*='currencyGroup']",
                    "span[class*='currencyDecimal']",
                    "span[class*='currencyFraction']",
                ]:
                    for s in cont.select(sel):
                        parts.append(s.get_text(strip=True))

                txt = _clean_spaces("".join(parts))
                mtxt = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                if not mtxt:
                    continue

                sym = mtxt.group(1) or SYM_HINT
                amt = _norm_amount_preserve_thousands(mtxt.group(2))

                # evita ceros tipo R$ 0,00
                if re.sub(r"[^\d]", "", amt) in ("", "0"):
                    continue

                val = f"{sym}{amt}"
                candidates.append(("vtex_segmentado", val, "concat spans VTEX"))
                _log_price(f"VTEX segmentado -> {val}")
                return _finalize_local(val)
        except Exception as e:
            _log_price(f"BS4 VTEX segmentado error: {e}")

    # (2b) Segmentado suelto 
    if not candidates:
        loose = _collect_segmented_amount_anywhere(raw_norm)
        if loose:
            candidates.append(("seg_anywhere", loose, "currency* bajo mismo padre"))
            _log_price(f"seg-anywhere -> {loose}")
            return _finalize_local(loose)

    # (3) data-fixed-price 
    if not candidates and _HAS_BS4:
        try:
            soup = BeautifulSoup(raw_norm, "lxml")
            el = soup.select_one("span[data-fixed-price='true']")
            if el:
                txt = el.get_text(strip=True)
                txt = re.sub(rf'^{CURRENCY_SYMS}\s*', '', txt)
                amt = _norm_amount_preserve_thousands(txt)
                val = f"{SYM_HINT}{amt}"
                candidates.append(("data_fixed_price", val, "data-fixed-price"))
                _log_price(f"data-fixed-price -> {val}")
        except Exception as e:
            _log_price(f"BS4 data-fixed-price error: {e}")

    # (4) Metadatos 
    if not candidates:
        v = _extract_price_from_ldjson(raw_norm)
        if v and v > 0:
            if v < SMALL_PRICE_DEFER:
                if big_local_hint:
                    jsonld_small_backup = _fmt_money_local(raw_norm, v)
                    _log_price(f"JSON-LD pequeño {jsonld_small_backup} diferido; prefiriendo precio local grande {big_local_hint}")
                else:
                    val = _fmt_money_local(raw_norm, v)
                    candidates.append(("jsonld_product_offers", val, "JSON-LD Product.offers"))
                    _log_price(f"JSON-LD Product.offers -> {val}")
            else:
                val = _fmt_money_local(raw_norm, v)
                candidates.append(("jsonld_product_offers", val, "JSON-LD Product.offers"))
                _log_price(f"JSON-LD Product.offers -> {val}")

        if not candidates:
            m = re.search(r'"@type"\s*:\s*"(?:Offer|AggregateOffer)".{0,240}?(?:lowPrice|highPrice|price)"?\s*:\s*"?(\d+(?:\.\d+)?)"?', raw_norm, re.I | re.S)
            if m:
                try:
                    v2 = float(m.group(1))
                    if v2 > 0:
                        if v2 < SMALL_PRICE_DEFER:
                            if big_local_hint:
                                jsonld_small_backup = _fmt_money_local(raw_norm, v2)
                                _log_price(f"Offer/AggregateOffer pequeño {jsonld_small_backup} diferido; hay precio local {big_local_hint}")
                            else:
                                val = _fmt_money_local(raw_norm, v2)
                                candidates.append(("json_offer_regex", val, "Offer/AggregateOffer regex"))
                                _log_price(f"Offer/AggregateOffer regex -> {val}")
                        else:
                            val = _fmt_money_local(raw_norm, v2)
                            candidates.append(("json_offer_regex", val, "Offer/AggregateOffer regex"))
                            _log_price(f"Offer/AggregateOffer regex -> {val}")
                except Exception:
                    pass

        if not candidates:
            m = re.search(r'itemprop\s*=\s*"price"[^>]*content\s*=\s*"([\d\.\,]+)"', raw_norm, re.I)
            if m:
                amt_raw = m.group(1)
                try:
                    v3 = float(amt_raw.replace(".", "").replace(",", "."))
                except Exception:
                    v3 = None
                if v3 is not None and v3 < SMALL_PRICE_DEFER and big_local_hint:
                    jsonld_small_backup = _fmt_money_local(raw_norm, v3)
                    _log_price(f"itemprop=price pequeño {jsonld_small_backup} diferido; hay precio local {big_local_hint}")
                else:
                    amt = _norm_amount_preserve_thousands(amt_raw)
                    val = f"{SYM_HINT}{amt}"
                    candidates.append(("meta_itemprop_price", val, "itemprop=price"))
                    _log_price(f"itemprop=price -> {val}")

        if not candidates:
            m = re.search(r'property\s*=\s*"og:price:amount"[^>]*content\s*=\s*"([\d\.\,]+)"', raw_norm, re.I)
            if m:
                amt_raw = m.group(1)
                try:
                    v4 = float(amt_raw.replace(".", "").replace(",", "."))
                except Exception:
                    v4 = None
                if v4 is not None and v4 < SMALL_PRICE_DEFER and big_local_hint:
                    jsonld_small_backup = _fmt_money_local(raw_norm, v4)
                    _log_price(f"og:price:amount pequeño {jsonld_small_backup} diferido; hay precio local {big_local_hint}")
                else:
                    amt = _norm_amount_preserve_thousands(amt_raw)
                    val = f"{SYM_HINT}{amt}"
                    candidates.append(("meta_og_price_amount", val, "og:price:amount"))
                    _log_price(f"og:price:amount -> {val}")

    # (5) JSON VTEX / estados 
    if not candidates:
        for key in ["commertialOffer", "sellingPrice", "Price", "spotPrice"]:
            for mm in re.finditer(rf'"{key}"\s*:\s*(\d{{4,7}}(?:\.\d+)?)', raw, re.I):
                try:
                    v = float(mm.group(1))
                    if v >= 100000 and (v % 100 == 0):
                        v = v / 100.0
                    val = _fmt_money_local(raw_norm, v)
                    candidates.append(("json_state", val, f'JSON "{key}"'))
                    _log_price(f'JSON {key} -> {val}')
                    break
                except Exception:
                    pass
            if candidates:
                break

        




        # --- Carrefour BR (mercado.carrefour.com.br) buy-box ---
    if not candidates and _HAS_BS4:
        try:
            soup = BeautifulSoup(raw_norm, "lxml")
            for el in soup.select("span.text-blue-royal.font-bold.whitespace-nowrap.text-xl"):
                # evita carruseles/relacionados
                if _in_related_section(el):
                    continue
                txt = _clean_spaces(el.get_text(separator="", strip=True))
                m = re.search(rf'({CURRENCY_SYMS})?\s*([\d\.\,]+)', txt)
                if not m:
                    continue
                sym = m.group(1) or SYM_HINT
                amt = _norm_amount_preserve_thousands(m.group(2))
                val = f"{sym}{amt}"
                candidates.append(("carrefour_container_text", val, "Carrefour BR buy-box"))
                _log_price(f"Carrefour BR buy-box -> {val}")
                break
        except Exception as e:
            _log_price(f"Carrefour BR block error: {e}")





        # (5b) Heurística genérica CTA/adyacente 
    if not candidates and _HAS_BS4:
        try:
            soup = BeautifulSoup(raw_norm, "lxml")

            price_rx = re.compile(
                rf'({STRICT_SYM})\s*(?:&nbsp;)?\s*(\d{{1,3}}(?:[.,]\d{{3}})*(?:[.,]\d{{2}})?|\d+)',
                re.I
            )

            scored = []
            for el in soup.find_all(string=re.compile(STRICT_SYM, re.I)):
                # NEW: evita precios en carruseles/relacionados
                parent = el.parent or el
                if _in_related_section(parent):
                    continue

                txt = _clean_spaces(str(el))
                m = price_rx.search(txt)
                if not m:
                    continue
                sym, num = m.group(1), m.group(2)
                amt = _norm_amount_preserve_thousands(num)

                score, ctx_low = _score_price_context(parent, sym, amt)

                if sym.strip() == "" or not re.search(r'\d', amt):
                    continue

                # NEW: guarda también el valor numérico para desempatar por monto
                num_val = _money_to_float_for_threshold(f"{sym}{amt}")
                scored.append((score, num_val, sym, amt, parent, ctx_low))

            if scored:
                # NEW: primero score, luego monto
                scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                score, _, sym, amt, el, ctx_low = scored[0]
                if score >= 1:
                    val = f"{sym}{amt}"
                    candidates.append(("cta_generic", val, "heurística CTA"))
                    _log_price(f"Heurística CTA -> {val} | score={score} | ctx: {ctx_low[:160]}")
        except Exception as e:
            _log_price(f"Heurística CTA error: {e}")



    #(6) Fallback símbolo + filtros
    if not candidates:
        price_rx = re.compile(
            rf'({STRICT_SYM})\s*(?:&nbsp;)?\s*(\d{{1,3}}(?:[.,]\d{{3}})*(?:[.,]\d{{2}})?|\d+)',
            re.I
        )
        for mm in price_rx.finditer(raw_norm):
            sym = mm.group(1) or SYM_HINT
            amt = _norm_amount_preserve_thousands(mm.group(2))
            i = mm.start(2)
            a = max(0, i - 160)
            b = min(len(raw_norm), i + 180)
            ctx = raw_norm[a:b].lower().replace("\n", " ")
            if _looks_like_pum_context(ctx):
                _log_price(f"descartado {sym}{amt} por contexto (PUM/Antes/tachado) | ctx: {ctx[:160]}")
                continue
            val = f"{sym}{amt}"
            candidates.append(("fallback_symbol", val, "regex símbolo + filtros"))
            _log_price(f"candidato OK {val} | ctx: {ctx[:160]}")
            break

    # Selección
    STRONG_SOURCES = {
        "paodeacucar_currentprice", "pa_modal_price",
        "biggie_priceArticle", "biggie_nuxt_price", "woocommerce_primary_price",
        "lacomermx_txt", "lacomer_txt_line", "lacomer_hidden_price",
        "alsuper_vigente_label", "alsuper_container_any",
        "vtex_sellingPrice_container", "vtex_sellingPrice_segmented",
        "magento_price_box_meta", "magento_price_box_amount", "magento_price_box_visible",
        "carrefour_container_text", "vtex_container_text",
        "automercado_medium_text", "frecuento_price_right", "visible_price_class",
        "plazavea_online_price", "plazavea_ga_price", "pricesmart_sf_regular", "salemma_pricedetails"
    }
    IS_D1 = re.search(r"d1\.com\.co", raw_norm, re.I) is not None
    IS_JUMBO_CO = bool(re.search(r'(?:jumbocolombia|jumbo\.com\.co|tiendasjumbo)', raw_norm, re.I))

    if candidates:
        tag, val, why = candidates[0]

        # Preferencia Jumbo CO: si tenemos precio de estado JSON o un local razonable, usarlo
        if IS_JUMBO_CO:
            # 1) JSON del estado (Price/spotPrice) si existe
            json_pref = next(((t, v, w) for (t, v, w) in candidates if t == "json_state"), None)
            if json_pref:
                tag, val, why = json_pref
                _log_price("Preferencia JumboCO: usando JSON state")
            else:
                # 2) Como respaldo, el mejor local entre 1.000 y 500.000 COP, evitando bonos/tarjetas
                def _ok_ctx(vs: str) -> bool:
                    # evita bonos/tarjetas/cencosud/beneficios
                    return not re.search(r'\b(bono|tarjeta|cencosud|beneficio|beneficios|puntos|club|cup[oó]n|cashback)\b', raw_norm, re.I)
                non_fb = [(t, v, w) for (t, v, w) in candidates if t != "fallback_symbol"]
                best = None; best_num = -1.0
                for t, v, w in non_fb:
                    n = _money_to_float_for_threshold(v)
                    if 1000 <= n <= 500000 and _ok_ctx(v):
                        if n > best_num:
                            best = (t, v, w); best_num = n
                if best:
                    tag, val, why = best
                    _log_price(f"Preferencia JumboCO: usando mejor local {val}")





        # Override por “precio local grande”
        if (not IS_D1) and big_local_hint:
            if tag in STRONG_SOURCES:
                _log_price(f"Skip override: strong source {tag}")
                big_local_hint = ""

        if (not IS_D1) and big_local_hint:
            REQUIRE_SYMBOL_FOR_BIG = bool(int(os.getenv("PRICE_REQUIRE_SYMBOL_FOR_BIG", "1")))
            has_symbol_and_digit = bool(re.match(rf'^{CURRENCY_SYMS}\s*\d', big_local_hint.strip()))
            if REQUIRE_SYMBOL_FOR_BIG and not has_symbol_and_digit:
                _log_price(f"Override bloqueado: big_local '{big_local_hint}' no tiene símbolo+digito (REQUIRE_SYMBOL_FOR_BIG=1)")
            else:
                chosen_num = _money_to_float_for_threshold(val)
                big_num = _money_to_float_for_threshold(big_local_hint)

                def _sym(s: str) -> str:
                    m = re.match(rf'^{CURRENCY_SYMS}', (s or "").strip())
                    return m.group(0) if m else ""

                chosen_sym = _sym(val)
                local_sym = _sym(big_local_hint)

                if chosen_sym and local_sym and chosen_sym != local_sym:
                    _log_price(f"Skip override: currency mismatch {chosen_sym} vs {local_sym}")
                else:
                    is_dollarish = chosen_sym in ("$", "US$", "MX$")
                    if is_dollarish and (0 < chosen_num < SMALL_PRICE_DEFER <= big_num):
                        _log_price(f"Override: {val} es pequeño (<{SMALL_PRICE_DEFER}); usando precio local grande {big_local_hint}")
                        val = big_local_hint
                        tag, why = ("override_big_local", "precio grande local (validado)")




            # --- PARCHE: Nunca permitir que fallback_symbol (p. ej. $0) gane si hay otro candidato > 0
    if candidates:
        # Si hay algún candidato > 0 que NO sea fallback, preferirlo
        non_fallback = [(t, v, w) for (t, v, w) in candidates if t != "fallback_symbol"]
        def _as_float(s: str) -> float:
            # convierte $, R$, etc. a float robusto
            m = re.search(r'([\d\.\,]+)', s or "")
            if not m: 
                return 0.0
            n = m.group(1).replace(".", "").replace(",", ".")
            try: 
                return float(n)
            except: 
                return 0.0
        if non_fallback:
            best_real = max(non_fallback, key=lambda tvw: _as_float(tvw[1]))
            if _as_float(best_real[1]) > 0:
                tag, val, why = best_real  # forzamos el mejor > 0


        _log_price("Candidatos:\n  - " + "\n  - ".join(f"{t}: {v} ← {w}" for t, v, w in candidates))
        _log_price(f"Elegido: {tag} = {val} (motivo: {why})")
        return _finalize_local(val)

    # Respaldo si solo hubo JSON-LD pequeño
    if jsonld_small_backup:
        _log_price(f"No hubo precio local grande; usando respaldo JSON-LD: {jsonld_small_backup}")
        return jsonld_small_backup

    _log_price("No se detectaron candidatos de precio.")
    return ""







# Helpers de extracción
def _extract_quantity_unit(name: str):
    """
    Extrae cantidad + unidad del nombre del producto.
    Ejemplos válidos: '1 kg', '900g', '500 ml', '700 g', '1 Lt', '1l', '1 pieza',
    '500GR', '500 gramos', '1 kgr', '1 kilo', '2 pzas', '6 pack'
    """
    if not name:
        return "", ""

    m = re.search(
        r'(\d+(?:[.,]\d+)?)\s*'
        r'(kg|kgr|kilo(?:s)?|g|gr(?:s|m)?|gramo(?:s)?|l|lt|ml|oz|un|u|unidad(?:es)?|pieza(?:s)?|pza(?:s)?|pack)\b',
        name,
        re.I
    )
    if m:
        cantidad = m.group(1).replace(",", ".")
        unit = m.group(2).lower()
        # normalización de alias
        unit = {
            "unidad": "un", "unidades": "un", "u": "un",
            "pieza": "un", "piezas": "un",
            "pza": "pza", "pzas": "pza",
            "lt": "l",
            # gramos
            "gr": "g", "grs": "g", "grm": "g", "gramo": "g", "gramos": "g",
            # kilos
            "kgr": "kg", "kilo": "kg", "kilos": "kg",
        }.get(unit, unit)
        return cantidad, unit

    return "", ""



def _normalize_unit(u: str) -> str:
    u = (u or "").strip().lower()
    return {
    # equivalentes a unidad
    "unidad": "un", "unidades": "un", "u": "un",
    # litros
    "lt": "l",
    # onzas con punto
    "oz.": "oz",
    # gramos
    "gr": "g", "grs": "g", "grm": "g", "gramo": "g", "gramos": "g",
    # kilos
    "kgr": "kg", "kilo": "kg", "kilos": "kg",
}.get(u, u)

def _extract_unit_from_price_context(raw: str) -> str:
    pats = [
        fr'{CURRENCY_SYMS}\s*\d[\d\.\,]*\s*[xX]\s*(kg|kgr|kilo(?:s)?|g|gr(?:s|m)?|gramo(?:s)?|l|lt|ml|oz|un|u|unidad(?:es)?)\b',
        fr'{CURRENCY_SYMS}\s*\d[\d\.\,]*\s*/\s*(kg|kgr|kilo(?:s)?|g|gr(?:s|m)?|gramo(?:s)?|l|lt|ml|oz|un|u|unidad(?:es)?)\b',
    ]
    for pat in pats:
        m = re.search(pat, raw, flags=re.I)
        if m:
            return _normalize_unit(m.group(1))
    return ""



def _soup_text_first(doc: str, selector: str) -> str:
    """Devuelve texto/valor del primer elemento encontrado por CSS selector.
       Si es <input>, usa el atributo value."""
    if not _HAS_BS4:
        return ""
    try:
        soup = BeautifulSoup(doc, "lxml")
        el = soup.select_one(selector)
        if not el:
            return ""
        if el.name == "input":
            return (el.get("value") or "").strip()
        return el.get_text(separator=" ", strip=True)
    except Exception:
        return ""

def _extract_reference(raw: str):
    """
    Busca referencia en HTML o JSON embebido (incluye inputs de LaComer).
    Preferencia: EAN → PLU si existen (Coto Digital).
    """
    # Preferir EAN/PLU si están presentes
    m = re.search(r'(?i)\bEAN\b\D*([0-9]{8,14})', raw)
    if m:
        return m.group(1).strip()
    m = re.search(r'(?i)\bPLU\b\D*([0-9]{3,})', raw)
    if m:
        return m.group(1).strip()

    # Patrones existentes
    m = re.search(r'product-identifier__value">([^<]+)', raw, re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r'"reference"\s*:\s*"([^"]+)"', raw, re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r'itemprop\s*=\s*"sku"[^>]*content\s*=\s*"([^"]+)"', raw, re.I)
    if m:
        return m.group(1).strip()
    # Angular/LaComer: inputs ocultos
    ref = _soup_text_first(raw, "#artEan") or _soup_text_first(raw, "#artean")
    return ref or ""

# utilitario de normalización ligera para nombre 
def _norm_text(s: str) -> str:
    s = re.sub(r'\s+', ' ', s or '').strip()
    s = re.sub(r'[()\[\],;:|/\\]', ' ', s)
    return s

_STOPWORDS_NAME = {
    "de", "del", "la", "el", "los", "las", "para", "con", "y", "en", "por",
    "zip", "pack","paquete", "premium", "clásico", "clasico", "integral", "multidefensa",
    "descremada", "entera", "parcialmente", "semi", "semidescremada", "bajo", "sin",
    "azúcar", "azucar", "mascabo", "light", "x", "un", "una", "kg", "g", "l", "lt", "ml",
    "unidad", "unidades", "gr","oz", "contenido", "neto", "orgánica", "organica", "natural"
}

_COMMON_BRANDS = {
    "la serenisima",    "mayagüez", "mayaguez",
 "serenisima","auto signature", "nido", "nestlé", "nestle", "alpina", "alquería", "alqueria",
    "alpura", "colanta", "coca-cola", "coca cola", "pepsi", "heinz", "hellmann's", "hellmanns", "minuto verde",
    "beepure", "dove", "nivea", "sedal", "pantene", "colgate", "oral-b", "oral b",
    "knorr", "arcor", "bagley", "la paulina", "sancor", "ilolay", "amana", "campero","lavazza","parmalat", "el pocillo",
    "italac", "qualitá", "qualita", "pão de açúcar", "pao de acucar", "extra mercado"
}

# stopwords que NO son marca
_BRAND_ANTIWORDS = {
    "grown", "mountain",       
    "oro", "grano", "cafe", "café", "molido", "tostado",
    "instantaneo", "instantáneo", "descafeinado",
    "qualita", "qualità", "rossa", "gold", "light", "pack"
}

def _guess_brand_from_name(name: str) -> str | None:
    if not name:
        return None

    lower = name.lower()

    # 1) Diccionario: match más largo primero (bordes de palabra)
    for b in sorted(_COMMON_BRANDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(b)}\b", lower):
            return " ".join(p.capitalize() for p in b.split())

    # 2) Patrón con determinante (EL|LA|LOS|LAS) + palabra en mayúsculas (El Pocillo, La Paulina)
    m = re.search(r'\b(EL|LA|LOS|LAS)\s+([A-ZÁÉÍÓÚÜÑ]{3,})\b', name)
    if m and m.group(2).lower() not in _BRAND_ANTIWORDS:
        return m.group(1).title() + " " + m.group(2).title()

    # 3) Primera palabra en mayúsculas que no sea anti-word (token a token)
    for w in re.findall(r'\b[A-ZÁÉÍÓÚÜÑ]{3,}\b', name):
        wl = w.lower()
        if wl not in _BRAND_ANTIWORDS:
            return w.title()

    # 4) Último recurso: primera palabra "normal" que no sea stopword/antiword
    for w in re.findall(r'\b[\wÁÉÍÓÚÜÑáéíóúüñ]{3,}\b', name):
        wl = _strip_diacritics(w.lower())
        if wl not in _STOPWORDS_NAME and wl not in _BRAND_ANTIWORDS:
            return w.title()

    return None




# Normalizador de marca (alias BR y expansión) 
def _strip_diacritics(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(ch))

# Alias seguros (sin atajos ambiguos)
_BRAND_ALIASES = {
    "pao de acucar": "Pão de Açúcar",
    "pão de açúcar": "Pão de Açúcar",
    "extra mercado": "Extra Mercado",
    "qualita": "Qualitá",
    "italac": "ITALAC",
    "guarana antarctica": "Guaraná Antarctica",
    "carrefour": "Carrefour",
}

_VALID_TWO_LETTER_BRANDS = {"LG", "HP", "GE"}  # acrónimos aceptados de 2 letras

# Genéricas que no queremos como marca final
_GENERIC_BRANDS_NORM = {
    "frutas y verduras propias", "jumbo artesanal", "marca propia",
    "nuestras marcas", "propias", "sin marca", "sin marca 2", "sin marca 3",
    "granel", "unidad", "Paquete", "descripcion""rebajon", "rebajón"  # ← nuevas
}


def _is_generic_brand(b: str) -> bool:
    bn = _strip_diacritics((b or "").lower()).strip()
    return bn in _GENERIC_BRANDS_NORM or bn.startswith("sin marca")

def _prefer_brand_from_name(current: str, name: str, html: str = "") -> str:
    """
    Prefiere la marca inferida del nombre solo si:
      - la marca actual está vacía o es genérica, o
      - la marca inferida es una 'marca conocida' (_COMMON_BRANDS) y la actual no lo es,
        o (más estricto) si la inferida está en el nombre y también es 'conocida'.
    Evita sobreescribir marcas válidas con categorías (p. ej., 'Papas', 'Leche').
    """
    guess = _guess_brand_from_name(name)
    if not guess:
        return current or ""

    cur_norm   = _strip_diacritics((current or "").lower())
    name_norm  = _strip_diacritics((name or "").lower())
    guess_norm = _strip_diacritics(guess.lower())

    # 1) si no hay marca o es genérica,se acepta la del nombre
    if (not current) or _is_generic_brand(current):
        return _normalize_brand(guess, html)

    # 2) si la inferida es 'conocida' y la actual NO lo es -> acepta la inferida
    if (guess_norm in _COMMON_BRANDS) and (cur_norm not in _COMMON_BRANDS):
        return _normalize_brand(guess, html)

    # 3) más estricto: si la actual no aparece en el nombre, la inferida sí aparece
    #    y además la inferida es 'conocida' -> acepta la inferida
    if (cur_norm not in name_norm) and (guess_norm in name_norm) and (guess_norm in _COMMON_BRANDS):
        return _normalize_brand(guess, html)

    # en cualquier otro caso, conserva la marca actual
    return current


def _site_brand_hint(html: str) -> str:
    """
    Intenta inferir la marca/retailer de la página (para marcas de tienda/granel).
    De momento, soporta Jumbo CL.
    """
    txt = (html or "")
    low = txt.lower()
    # JSON-LD Organization: "Jumbo"
    if re.search(r'"@type"\s*:\s*"Organization".{0,200}?"name"\s*:\s*"Jumbo"', txt, re.S):
        return "Jumbo"
    if "jumbo.cl" in low or "assets-jumbo" in low or "cencosud" in low:
        return "Jumbo"
    # se podrían añadir más retailers aquí (Santa Isabel, etc.)
    return ""

def _normalize_brand(brand: str, html: str = "") -> str:
    """
    Canoniza/expande marcas usando alias seguros y evitando mapear códigos cortos ambiguos.
    """
    b = (brand or "").strip()
    if not b:
        if html:
            txt = _strip_diacritics(html.lower())
            # solo alias "seguros" (frases claras)     
            for k, v in _BRAND_ALIASES.items():
                if len(k) >= 4 and re.search(rf"\b{k}\b", txt):
                    return v
        return b

    # quita "Marca: "
    b = re.sub(r'^(marca\s+pr[oó]pria|marca)\s*[:\-]\s*', '', b, flags=re.I).strip()
    b = re.sub(r'\s{2,}', ' ', b).strip()

    bn = _strip_diacritics(b.lower())

    # mapeo directo seguro (palabra/frase completa)
    if bn in _BRAND_ALIASES:
        return _BRAND_ALIASES[bn]

    # si muy corta y no es acrónimo válido entonces no adivinar
    if len(bn) <= 2 and b.upper() not in _VALID_TWO_LETTER_BRANDS:
        return ""

    # capitalización básica (respeta acrónimos)
    if b.isupper() and len(b) <= 6:
        return b
    return b.title()


#  Packs y pesos desde título (genérico) 
_RE_PACKS = re.compile(r'(\d+)\s*(?:unidades?|uds?)\b', re.I)
_RE_WEIGHT_ANY = re.compile(r'(\d+(?:[.,]\d+)?)\s*(?:fl\s*)?(g|kg|ml|l|lt|oz)\b', re.I)

def _parse_packs_weights_from_title(title_text: str):
    """
    Extrae (packs, weights[]) del título visible. 
    packs: int o None
    weights: lista de tuplas (float, unidad) e.g. [(136.0,'g'), (6.0,'oz')]
    """
    packs = None; weights = []
    if not title_text:
        return packs, weights
    m = _RE_PACKS.search(title_text)
    if m:
        packs = int(m.group(1))
    for w in _RE_WEIGHT_ANY.finditer(title_text):
        val = w.group(1).replace(',', '.')
        try:
            weights.append((float(val), w.group(2).lower().replace('lt','l')))
        except Exception:
            pass
    return packs, weights

def _extract_pricesmart_fields(raw: str) -> Dict[str, str]:
    """
    PriceSmart: nombre desde breadcrumb/H2/[prodname].
    Marca: primero H3 del bloque de título, luego tabla (Marca/Brand), luego fallback desde nombre.
    Cantidad/unidad: del título (packs/pesos).
    """
    out = {"nombre": "", "marca": "", "cantidad": "", "unidad": ""}
    if not _HAS_BS4:
        return out
    try:
        soup = BeautifulSoup(raw, "lxml")

        # 1) Nombre desde breadcrumb actual, o H2, o atributo [prodname]
        name = ""
        bc = soup.select_one("nav.breadcrumbs a.current")
        if bc and bc.get_text(strip=True):
            name = bc.get_text(" ", strip=True)
        if not name:
            h2 = soup.select_one("h2.sf-heading__title")
            if h2:
                name = h2.get_text(" ", strip=True)
        if not name:
            btn = soup.select_one("[prodname]")
            if btn and btn.has_attr("prodname"):
                name = (btn["prodname"] or "").strip()

        if name:
            out["nombre"] = name
            # cantidad/unidad desde el nombre
            packs, weights = _parse_packs_weights_from_title(name)
            if packs:
                out["cantidad"] = str(packs)
                out["unidad"] = "unidades"
            if (not out["unidad"]) and weights:
                # prioriza g/kg/ml/l sobre oz
                pref = next((w for w in weights if w[1] in ("g", "kg", "ml", "l")), weights[0])
                out["cantidad"] = out["cantidad"] or str(pref[0]).rstrip("0").rstrip(".")
                out["unidad"] = pref[1]

        # 2) MARCA: primero H3 visual del PDP
        if not out.get("marca"):
            h3 = soup.select_one("div.product-title h3.sf-heading__title")
            if h3:
                b = _clean_spaces(h3.get_text(" ", strip=True))
                if b:
                    out["marca"] = _normalize_brand(b, raw)

        # 3) Si no hubo H3, buscar en la tabla de especificaciones (Marca/Brand)
        if not out.get("marca"):
            for row in soup.select("table.sf-table tr"):
                th = row.select_one(".specification")
                td = row.select_one(".specification-data")
                if th and td:
                    th_txt = _clean_spaces(th.get_text(" ", strip=True)).lower()
                    if re.search(r'\bmarca\b|\bbrand\b', th_txt):
                        b = _clean_spaces(td.get_text(" ", strip=True))
                        if b:
                            out["marca"] = _normalize_brand(b, raw)
                            break

        # 4) Fallback: heurística desde el nombre (solo si aún falta marca)
        if (not out.get("marca")) and out.get("nombre"):
            brand = _guess_brand_from_name(out["nombre"])
            if not brand:
                brand = out["nombre"].split(" ")[0]
            out["marca"] = _normalize_brand(brand, raw)

        return out
    except Exception:
        return out
    

import json
import html

def _extract_superseis_fields(raw: str) -> Dict[str, str]:
    out: Dict[str, str] = {}

    # a) JSON-LD (si viene el name allí)
    m = re.search(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
                  raw, re.I | re.S)
    if m:
        json_txt = m.group(1).strip()
        try:
            data = json.loads(html.unescape(json_txt))
            # data puede ser dict o lista, buscamos el primer "name"
            def pick_name(obj):
                if isinstance(obj, dict):
                    if obj.get("name"): 
                        return obj["name"]
                    if "@graph" in obj and isinstance(obj["@graph"], list):
                        for n in obj["@graph"]:
                            if isinstance(n, dict) and n.get("name"):
                                return n["name"]
                if isinstance(obj, list):
                    for n in obj:
                        if isinstance(n, dict) and n.get("name"):
                            return n["name"]
                return None
            nm = pick_name(data)
            if nm:
                out["nombre"] = _norm_text(str(nm))
        except Exception:
            pass

    # b) H2 visible con clases de título de producto
    if not out.get("nombre"):
        m = re.search(
            r'<h[12][^>]*class="[^"]*(?:product-title(?:-mobile)?|d-none[^"]*d-md-block)[^"]*"[^>]*>(.*?)</h[12]>',
            raw, re.I | re.S)
        if m:
            out["nombre"] = html_text(m.group(1))

    # (Marca: normalmente viene en el nombre, dejamos al pipeline global inferirla)
    return {k: v for k, v in out.items() if v}



def _extract_alvi_fields(raw: str) -> Dict[str, str]:
    """
    Alvi (Next.js / VTEX).
    Lee name, brand, ean, format… y PRECIO desde __NEXT_DATA__.
    """
    out = {"nombre": "", "marca": "", "referencia": "", "cantidad": "", "unidad": "", "precio": ""}

    try:
        m = re.search(r'__NEXT_DATA__\"[^>]*>(.*?)</script>', raw, re.S)
        if m:
            data = json.loads(m.group(1))
            p = (data.get("props", {}).get("pageProps", {}).get("product") or {})

            # Datos básicos
            name  = (p.get("name") or p.get("nameComplete") or "").strip()
            brand = (p.get("brand") or "").strip()
            ean   = (p.get("ean")   or p.get("refId") or p.get("sku") or p.get("productId") or "").strip()

            if name:  out["nombre"]     = name
            if brand: out["marca"]      = _normalize_brand(brand, raw)
            if ean:   out["referencia"] = ean

            fmt = (p.get("format") or "").strip()
            m2 = re.search(r'(\d+(?:[.,]\d+)?)\s*(kg|g|ml|l|lt)\b', fmt, re.I)
            if m2:
                qty = m2.group(1).replace(",", ".")
                unit = m2.group(2).lower().replace("lt", "l")
                out["cantidad"] = qty.rstrip("0").rstrip(".")
                out["unidad"] = unit
            elif p.get("unitMultiplier") and p.get("measurementUnit"):
                um = p["unitMultiplier"]
                mu = str(p["measurementUnit"]).lower().replace("lt", "l")
                if mu in {"g","kg","ml","l","un"}:
                    out["cantidad"] = str(um).rstrip("0").rstrip(".")
                    out["unidad"] = mu

            # PRECIO (fuente fuerte)
            # Sellers[0] suele traer price/listPrice/ppum.
            sellers = p.get("sellers") or []
            if sellers:
                s0 = sellers[0]
                price      = s0.get("price")
                list_price = s0.get("listPrice")
                in_offer   = bool(s0.get("inOffer"))
                # priceSteps: tiers y precio promocional
                price_steps = p.get("priceSteps") or []

                # Regla: si hay oferta/tiers -> usar el precio regular (listPrice si existe)
                # si no, usar price.
                chosen = None
                if price_steps or in_offer:
                    chosen = list_price or price
                else:
                    chosen = price or list_price

                if chosen:
                    # Formatea como CLP con punto de miles
                    out["precio"] = f"${int(round(float(chosen))):,}".replace(",", ".")
    except Exception:
        pass

    # Fallbacks visuales por si faltó algo en JSON
    if _HAS_BS4:
        try:
            soup = BeautifulSoup(raw, "lxml")
            if not out["marca"]:
                b = soup.find(class_=lambda c: c and "ProductDetail_textBrand__" in c)
                if b:
                    out["marca"] = _normalize_brand(b.get_text(" ", strip=True), raw)
            if not out["nombre"]:
                ptitle = soup.find("p", class_=lambda c: c and "Text_text" in c and "lg" in c)
                if ptitle:
                    out["nombre"] = _clean_spaces(ptitle.get_text(" ", strip=True))
        except Exception:
            pass

    return out




def _extract_jumbo_cl_fields(raw: str) -> Dict[str, str]:
    out = {"nombre":"", "marca":"", "referencia":"", "precio":"", "cantidad":"", "unidad":""}
    if not _HAS_BS4:
        return out
    try:
        soup = BeautifulSoup(raw, "lxml")

        # Nombre
        h1 = soup.select_one("h1.product-name")
        if h1:
            out["nombre"] = _norm_ws(h1.get_text())
            # cantidad/unidad desde el NOMBRE (prioridad sobre PPUM)
            q, u = _qty_unit_from_name(out["nombre"])
            if q and u:
                out["cantidad"], out["unidad"] = q, u

        # Marca
        b = soup.select_one(".product-brand")
        if b:
            out["marca"] = _normalize_brand(_norm_ws(b.get_text()), raw)

        # Referencia
        code = soup.select_one(".product-code")
        if code:
            txt = _norm_ws(code.get_text())
            m = re.search(r"(?i)c[oó]digo\s*:\s*([A-Za-z0-9\-\.]+)", txt)
            if m:
                out["referencia"] = m.group(1)

        # Precio visible (principal)
        p = soup.select_one(".sticky-product-prices div.flex.items-baseline")
        if p:
            m = re.search(r'(?:US\$|MX\$|S/\.?|R\$|B/\.|₡|₲|Gs\.?|\$)\s*[0-9\.\,]+', p.get_text(" ", strip=True))
            if m:
                out["precio"] = _fmt_money_local(raw, m.group(0))

        # PPUM: SOLO si NO hubo cantidad/unidad desde el nombre
        if not out["cantidad"] and not out["unidad"]:
            ppum = soup.select_one(".ppum-price-container")
            if ppum:
                t = _norm_ws(ppum.get_text())
                m = re.search(r'(?:US\$|MX\$|S/\.?|R\$|B/\.|₡|₲|Gs\.?|\$)\s*[0-9\.\,]+\s*x\s*(kg|g|l|ml|un)\b', t, re.I)
                if m:
                    out["unidad"] = m.group(1).lower()
                    out["cantidad"] = "1"

    except Exception:
        pass
    return out



def _extract_olimpica_fields(raw: str) -> Dict[str, str]:
    """
    Olímpica (PDP): obtiene nombre, marca y referencia desde JSON-LD (Product).
    Si el nombre trae una medida (3 L, 500 ml, 2.5 Kg...), extrae cantidad/unidad.
    """
    out = {"nombre": "", "marca": "", "referencia": "", "cantidad": "", "unidad": ""}

    def _consider(prod):
        nonlocal out
        if not isinstance(prod, dict):
            return False
        t = prod.get("@type")
        if not t:
            return False
        if (isinstance(t, str) and t.lower() != "product") or (isinstance(t, list) and "Product" not in t and "product" not in [x.lower() for x in t if isinstance(x, str)]):
            return False

        name = (prod.get("name") or "").strip()
        if name:
            out["nombre"] = name
            c, u = _extract_quantity_unit(name)
            if c: out["cantidad"] = c
            if u: out["unidad"] = u

        brand = prod.get("brand")
        if isinstance(brand, dict):
            brand = brand.get("name") or ""
        if isinstance(brand, str) and brand.strip():
            out["marca"] = _normalize_brand(brand.strip(), raw)

        ref = (prod.get("sku") or prod.get("gtin13") or prod.get("gtin") or prod.get("productID") or "").strip()
        if ref:
            out["referencia"] = ref
        return True

    # Recorre todos los <script type="application/ld+json">
    try:
        for obj in _iter_ldjson_objects(raw):
            if isinstance(obj, dict) and "@graph" in obj and isinstance(obj["@graph"], list):
                for node in obj["@graph"]:
                    if _consider(node):
                        return out
            else:
                if _consider(obj):
                    return out
    except Exception:
        pass

    return out




def _extract_biggie_fields(raw: str) -> Dict[str, str]:
    out = {"nombre": "", "marca": "", "cantidad": "", "unidad": ""}
    try:
        if _HAS_BS4:
            soup = BeautifulSoup(raw, "lxml")

            # 1) Nombre correcto
            n = soup.select_one("div.v-card__title.titleItem span.link")
            if n:
                name = _clean_spaces(n.get_text(" ", strip=True))
                if name:
                    out["nombre"] = name

                    packs, weights = _parse_packs_weights_from_title(name)
                    if packs:
                        out["cantidad"] = str(packs); out["unidad"] = "unidades"
                    if (not out["unidad"]) and weights:
                        pref = next((w for w in weights if w[1] in ("g","kg","ml","l")), weights[0])
                        out["cantidad"] = out["cantidad"] or str(pref[0]).rstrip("0").rstrip(".")
                        out["unidad"]   = pref[1]

        # 2) Marca: PRIMERO desde __NUXT__
        m = re.search(r'brand\s*=\s*\{[^}]*name:"([^"]+)"', raw)
        if not m:
            m = re.search(r'"brand"\s*:\s*\{[^}]*"name"\s*:\s*"([^"]+)"', raw)
        if m:
            out["marca"] = _normalize_brand(_clean_spaces(m.group(1)), raw)

        # 3) Si aún no hay marca, adivina desde el nombre
        if (not out.get("marca")) and out.get("nombre"):
            brand_guess = _guess_brand_from_name(out["nombre"])
            if brand_guess:
                out["marca"] = _normalize_brand(brand_guess, raw)

        return out
    except Exception:
        return out




# Angular-style extractor (LaComer y similares) 
_UNITS_RE_ANG = re.compile(r'(?<!\w)(\d+[.,]?\d*)\s*(kg|g|l|lt|ml|oz|un|pieza|pza|unidad|pack|bolsa|botella)s?(?!\w)', re.I)

def _extract_angular_fields(raw: str) -> Dict[str, str]:
    """
    Extrae nombre, marca, cantidad, unidad y referencia para páginas Angular.
    No pisa tu lógica; solo devuelve lo que encuentre.
    """
    out = {"nombre": "", "marca": "", "cantidad": "", "unidad": "", "referencia": ""}

    if not _HAS_BS4:
        # Al menos intenta inputs directos
        out["nombre"] = _soup_text_first(raw, "#artDes") or ""
        out["marca"]  = _soup_text_first(raw, "#marDes") or ""
        out["referencia"] = _soup_text_first(raw, "#artEan") or _soup_text_first(raw, "#artean") or ""
        return out

    try:
        soup = BeautifulSoup(raw, "lxml")
        for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
            # no removemos: Angular usa comentarios como marcadores
            pass

        # Inputs ocultos (prioridad)
        out["nombre"] = _soup_text_first(raw, "#artDes") or out["nombre"]
        out["marca"]  = _soup_text_first(raw, "#marDes") or out["marca"]
        out["referencia"] = _soup_text_first(raw, "#artEan") or _soup_text_first(raw, "#artean") or out["referencia"]

        # Título fragmentado
        name_box = soup.select_one('span.txt-product-name[itemprop="name"]')
        if name_box:
            brand_node = name_box.find(attrs=lambda a: a and any("renderHtml(sac.marDes" in str(v) for v in a.values()))
            if brand_node and not out["marca"]:
                out["marca"] = brand_node.get_text(strip=True) or ""

            name_node = name_box.find(attrs=lambda a: a and any("renderHtml(sac.artDes" in str(v) for v in a.values()))
            name_text = name_node.get_text(" ", strip=True) if name_node else ""

            pres_num_node = name_box.find(attrs=lambda a: a and any("renderHtml(sac.artU" in str(v) for v in a.values()))
            pres_num = pres_num_node.get_text(strip=True) if pres_num_node else ""
            unit_text = ""
            if pres_num_node and pres_num_node.next_sibling:
                unit_text = getattr(pres_num_node.next_sibling, "strip", lambda: "")()

            full_title = " ".join(name_box.stripped_strings)
            if not name_text:
                name_text = full_title

            m = _UNITS_RE_ANG.search(full_title)
            if m:
                out["cantidad"], out["unidad"] = m.group(1).replace(",", "."), m.group(2).lower()
            elif pres_num and unit_text:
                out["cantidad"], out["unidad"] = pres_num.replace(",", "."), unit_text.lower()

            if not out["nombre"]:
                out["nombre"] = re.sub(r"\s{2,}", " ", (name_text or "")).strip()

        # Fallback visible
        if (not out["cantidad"] or not out["unidad"]):
            visible = _soup_text_first(raw, ".txt-product-name")
            if visible:
                c2, u2 = _extract_quantity_unit(visible)
                out["cantidad"] = out["cantidad"] or c2
                out["unidad"] = out["unidad"] or u2

        return out
    except Exception:
        return out

# Carrefour (VTEX PT-BR) extractor 
def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()

# cantidad/unidad desde el nombre del producto (e.g., "500 g", "1 kg", "250ml", "x12 un")
_QTY_UNIT_RE = re.compile(
    r'(?<![\w])(\d{1,4}(?:[.,]\d{1,3})?)\s*(kg|g|l|ml|un|uni|und|uds|lb|oz)\b',
    re.IGNORECASE
)

def _qty_unit_from_name(name: str):
    if not name:
        return None, None
    m = _QTY_UNIT_RE.search(name.replace("\xa0"," "))
    if not m:
        return None, None
    qty = m.group(1).replace(",", ".")
    unit = m.group(2).lower()
    # normaliza sinónimos de unidad
    unit = {"uni":"un", "und":"un", "uds":"un"}.get(unit, unit)
    return qty, unit



def _extract_carrefour_pt_fields(raw: str) -> Dict[str, str]:
    """
    Extrae campos de PDPs de mercado.carrefour.com.br (VTEX).
    No pisa nada: solo devuelve lo que encuentre.
    """
    out = {"nombre": "", "marca": "", "referencia": "", "descripcion": "", "ean": ""}

    if not _HAS_BS4:
        return out

    try:
        soup = BeautifulSoup(raw, "lxml")

        # Nombre principal
        h = soup.find(["h1", "h2"], attrs={"data-testid": "pdp-product-name"})
        if h:
            out["nombre"] = _norm_ws(h.get_text())

        # Línea con "Marca: ... - Código: ..."
        p = None
        for cand in soup.find_all("p"):
            txt = _norm_ws(cand.get_text(" ", strip=True))
            if re.search(r"\bMarca\s*:", txt, flags=re.I):
                p = cand
                meta_txt = txt
                break
        if p:
            m_brand = re.search(r"Marca\s*:\s*([^\-•|]+?)(?:\s*[-•|]\s*|$)", meta_txt, flags=re.I)
            if m_brand:
                out["marca"] = _norm_ws(m_brand.group(1))
            m_code = re.search(r"C[óo]digo\s*:\s*([0-9A-Za-z\-\.]+)", meta_txt, flags=re.I)
            if m_code:
                out["referencia"] = m_code.group(1)

        # Descripción (acordeón / sección)
        desc_box = soup.find(id=re.compile(r"product-description", re.I))
        if desc_box:
            desc_txt = " ".join([t for t in desc_box.stripped_strings])
            desc_txt = re.sub(r"^Descri[cç][aã]o do Produto\s*", "", desc_txt, flags=re.I)
            out["descripcion"] = _norm_ws(desc_txt)

        # Respaldo por JSON embebido
        for sc in soup.find_all("script"):
            txt = sc.string or sc.text or ""
            if not txt or ("productName" not in txt and "brand" not in txt and "RefId" not in txt):
                continue

            if not out["nombre"]:
                m = re.search(r'"productName"\s*:\s*"([^"]+)"', txt)
                if m:
                    out["nombre"] = _norm_ws(m.group(1))

            if not out["marca"]:
                m = re.search(r'"brand"\s*:\s*"([^"]+)"', txt)
                if m:
                    out["marca"] = _norm_ws(m.group(1))

            if not out["referencia"]:
                m = re.search(r'"RefId"\s*:\s*"([^"]+)"', txt) or re.search(r'"itemId"\s*:\s*"([^"]+)"', txt)
                if m:
                    out["referencia"] = _norm_ws(m.group(1))

            if not out["descripcion"]:
                m = re.search(r'"Description Features"\s*,\s*"([^"]+)"', txt)
                if not m:
                    m = re.search(r'"Descri[cç][aã]o"\s*,\s*"([^"]+)"', txt)
                if m:
                    out["descripcion"] = _norm_ws(m.group(1))

            if not out["ean"]:
                m = re.search(r'"ean"\s*:\s*"([^"]+)"', txt)
                if m:
                    out["ean"] = _norm_ws(m.group(1))

        return out
    except Exception:
        return out

#  Coto Digital (AR) extractor
def _extract_coto_ar_fields(raw: str) -> Dict[str, str]:
    """
    Extrae campos de PDP Coto Digital (AR):
      - Nombre: h2.title.text-dark
      - Marca: fila 'MARCA : ...' en table.tblData
      - Referencia: 'PLU: ... | EAN: ...' dentro de '.rating-wrap span' (prefiere EAN)
    """
    out = {"nombre": "", "marca": "", "referencia": ""}

    if not _HAS_BS4:
        return out

    try:
        soup = BeautifulSoup(raw, "lxml")

        # Nombre principal
        h2 = soup.select_one("h2.title.text-dark")
        if h2 and h2.get_text(strip=True):
            out["nombre"] = re.sub(r"\s+", " ", h2.get_text(strip=True))

        # Marca (tabla de características)
        for td in soup.select("table.tblData td"):
            t = re.sub(r"\s+", " ", td.get_text(" ", strip=True))
            m = re.search(r"(?i)\bmarca\b\s*:\s*([A-Z0-9ÁÉÍÓÚÜÑ/\-\.& ]+)", t)
            if m:
                out["marca"] = m.group(1).strip(" :")
                break

        # Referencia preferida: EAN, luego PLU
        span = soup.select_one(".rating-wrap span")
        if span:
            t = re.sub(r"\s+", " ", span.get_text(" ", strip=True))
            me = re.search(r"(?i)\bEAN\s*:\s*([0-9]{8,14})", t)
            mp = re.search(r"(?i)\bPLU\s*:\s*([0-9]{3,})", t)
            if me:
                out["referencia"] = me.group(1)
            elif mp:
                out["referencia"] = mp.group(1)

        return out
    except Exception:
        return out
    
def _extract_tiendasd1_fields(raw: str) -> Dict[str, str]:
    """
    Tiendas D1 (domicilios.tiendasd1.com): nombre y sku salen claros.
    - Nombre: <p class="prod__name">BANANO UNIDAD</p>
    - JSON-LD id="product-structured-data" con {"name":..., "sku":..., "brand":{"name": "."}}
    """
    out = {"nombre": "", "marca": "", "referencia": ""}

    if not _HAS_BS4:
        return out

    try:
        soup = BeautifulSoup(raw, "lxml")

        # 1) Nombre visible
        p = soup.select_one("p.prod__name")
        if p:
            out["nombre"] = re.sub(r"\s+", " ", p.get_text(" ", strip=True))

        # 2) JSON-LD con id estable
        sc = soup.find("script", {"id": "product-structured-data", "type": "application/ld+json"})
        if sc and (sc.string or sc.text):
            try:
                data = json.loads(sc.string or sc.text)
                if not out["nombre"]:
                    out["nombre"] = (data.get("name") or "").strip()
                # 'brand': {name: '.'} -> tratar como sin marca
                bname = ""
                br = data.get("brand")
                if isinstance(br, dict):
                    bname = (br.get("name") or "").strip()
                if bname and bname not in {".", "-", "NA", "N/A"}:
                    out["marca"] = bname
                # referencia/sku
                sku = (data.get("sku") or data.get("productID") or "").strip()
                if sku:
                    out["referencia"] = sku
            except Exception:
                pass

        # 3) Fallback de marca (evitar tomar "Descripción")
        if not out["marca"]:
            a = soup.select_one('a[href*="brands"]')
            bn = (a.get_text(strip=True) if a else "").strip()
            if bn and bn not in {".", "-", "Descripción"}:
                out["marca"] = bn

        return out
    except Exception:
        return out



def parse_fields(raw: str) -> Dict[str, str]:
    fields = {"nombre": "", "marca": "", "precio": "", "referencia": "", "cantidad": "", "unidad": "", "descripcion": ""}

    # 0) Intento específico Angular/LaComer (solo completa lo que halle)
    ang = _extract_angular_fields(raw)
    for k in ("nombre","marca","cantidad","unidad","referencia"):
        if ang.get(k):
            fields[k] = ang[k]

    # 0a) NUEVO: Coto Digital (AR) — completa solo lo que encuentre
    coto = _extract_coto_ar_fields(raw)
    for k in ("nombre","marca","referencia"):
        v = coto.get(k)
        if v and not fields.get(k):
            fields[k] = v


        # 0b) Alvi: completa campos y precio desde __NEXT_DATA__
    if _is_alvi(raw):
        alvi = _extract_alvi_fields(raw)
        # nombre/marca/ref: sobrescriben falsos positivos
        for k in ("nombre","marca","referencia"):
            if alvi.get(k):
                fields[k] = alvi[k]
        # cantidad/unidad: solo completan si faltan
        for k in ("cantidad","unidad"):
            if alvi.get(k) and not fields.get(k):
                fields[k] = alvi[k]
        # si ya vino precio formateado, úsalo y marca un flag para saltar extract_price
        if alvi.get("precio"):
            fields["_alvi_price"] = alvi["precio"]



        # 0x) Jumbo CL — completa campos y precio desde el DOM
  
    if _is_jumbo(raw):
        jmb = _extract_jumbo_cl_fields(raw)

        for k in ("nombre","marca","referencia"):
            if jmb.get(k):
                fields[k] = jmb[k]

        for k in ("cantidad","unidad"):
            if jmb.get(k) and not fields.get(k):
                fields[k] = jmb[k]

        if jmb.get("precio"):
            fields["_jumbo_price"] = jmb["precio"]

            # >>> si usamos el precio visible de producto, forzar qty/unit del NOMBRE (si existen)
            q, u = _qty_unit_from_name(fields.get("nombre",""))
            if q and u:
                fields["cantidad"], fields["unidad"] = q, u





        # 0c) Olímpica — pisar nombre/marca/ref y ajustar cantidad/unidad desde JSON-LD
    if _is_olimpica(raw):
        ol = _extract_olimpica_fields(raw)
        # nombre/marca/ref: SIEMPRE sobreescriben (evita quedarnos con "Azúcar ..." u otros)
        for k in ("nombre", "marca", "referencia"):
            if ol.get(k):
                fields[k] = ol[k]
        # cantidad/unidad: si vino del nombre correcto, PISA lo anterior
        if ol.get("cantidad"):
            fields["cantidad"] = ol["cantidad"]
        if ol.get("unidad"):
            fields["unidad"] = ol["unidad"]



    # 0b) Intento específico Carrefour PT-BR (solo completa lo que halle)
    carf = _extract_carrefour_pt_fields(raw)
    for k in ("nombre","marca","referencia","descripcion"):
        v = carf.get(k)
        if v and not fields.get(k):
            fields[k] = v
    if carf.get("ean"):
        fields.setdefault("ean", carf["ean"])

    # 0c) Tiendas D1 (prioritario para evitar tomar <h1> "Descripción")
    d1 = _extract_tiendasd1_fields(raw)
    for k in ("nombre","marca","referencia"):
        v = d1.get(k)
        if v and not fields.get(k):
            fields[k] = v

    # 0d) PriceSmart — completa solo lo que encuentre
    ps = _extract_pricesmart_fields(raw)
    for k in ("nombre","marca","cantidad","unidad"):
        v = ps.get(k)
        if v and not fields.get(k):
            fields[k] = v

    # 0e) Biggie — completa/ajusta lo que encuentre
    big = _extract_biggie_fields(raw)
    if big.get("nombre"):
        fields["nombre"] = big["nombre"]
    for k in ("marca","cantidad","unidad"):
        v = big.get(k)
        if v and not fields.get(k):
            fields[k] = v


     # 0f) SuperSeis — completa solo lo que encuentre
    ss = _extract_superseis_fields(raw)
    if ss.get("nombre"):
        # si el nombre existente es vacío o genérico (“Producto”), pisamos
        if (not fields["nombre"]) or _strip_diacritics(fields["nombre"].lower()) in {"producto"}:
            fields["nombre"] = ss["nombre"]
    if ss.get("marca") and not fields["marca"]:
        fields["marca"] = ss["marca"]


    # si la marca existente parece una categoría o producto (p.ej. "Spaghetti"),
    # y Biggie trajo una marca real, reemplázala:
    if big.get("marca") and fields.get("marca"):
        if re.search(r'\b(?:spag(?:he|e)t(?:ti|thi)|spaguetti|spagetthi|fideo|pasta|arroz|leche|az[uú]car|caf[eé]|galletas?|aceite|harina)\b', 
                    _strip_diacritics(fields["marca"].lower())):
            fields["marca"] = big["marca"]



    # 1) Nombre (prefiere <h1>) — si anteriores no lo llenaron
    if not fields["nombre"]:
        m = re.search(r"<h1[^>]*>(.*?)</h1>", raw, re.S | re.I)
        if m:
            fields["nombre"] = html_text(m.group(1))
        else:
            m = re.search(r'class="[^"]*breadcrumb[^"]*term[^"]*"[^>]*>.*?<span[^>]*>([^<]+)</span>', raw, re.S | re.I)
            if m:
                fields["nombre"] = m.group(1).strip()
    # fallback adicional: meta og:title / <title>
    if not fields["nombre"]:
        fields["nombre"] = _soup_text_first(raw, 'meta[property="og:title"]')
        if fields["nombre"]:
            fields["nombre"] = fields["nombre"].replace("content=", "").strip().strip('"')
    if not fields["nombre"]:
        t = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
        if t:
            fields["nombre"] = html_text(t.group(1))

    # 2) Marca — respeta si ya existe
    if not fields["marca"]:
        m = re.search(r'class="[^"]*productBrandName[^"]*">([^<]+)', raw, re.I)
        if m:
            fields["marca"] = m.group(1).strip()

    if not fields["marca"]:
        m = re.search(r'"brand"\s*:\s*"([^"]+)"', raw, re.I)
        if m:
            fields["marca"] = m.group(1).strip()

    if not fields["marca"]:
        # itemprop/meta de marca (GPA suele traer 'pa'/'ex' aquí)
        m = re.search(r'itemprop\s*=\s*"brand"[^>]*content\s*=\s*"([^"]+)"', raw, re.I)
        if m:
            fields["marca"] = m.group(1).strip()

    if not fields["marca"]:
        # pares tipo <dt>Marca</dt><dd>...</dd> o “Marca: …”
        m = re.search(r'>\s*Marca\s*<[^>]*>\s*<\/[^>]+>\s*<[^>]+>\s*([^<]{2,80})\s*<', raw, re.I | re.S)
        if not m:
            m = re.search(r'Marca\s*[:：]\s*([^<\n|•\-]{2,80})', raw, re.I)
        if m:
            fields["marca"] = m.group(1).strip()

    if not fields["marca"] and fields["nombre"]:
        guessed = _guess_brand_from_name(fields["nombre"])
        if guessed:
            fields["marca"] = guessed

    # normaliza/expande (sin atajos ambiguos)
    fields["marca"] = _normalize_brand(fields["marca"], raw)

    # corrección por marca de tienda (Jumbo) y marcas genéricas
    retailer = _site_brand_hint(raw)
    if retailer:
        # si quedó vacía, genérica o errónea (e.g., Extra Mercado en un sitio de Jumbo) → usa retailer
        if (not fields["marca"]) or _is_generic_brand(fields["marca"]) or _strip_diacritics(fields["marca"].lower()) in {"extra mercado", "extra"}:
            fields["marca"] = retailer

    # también si quedó algo como "Granel"/"Unidad"/"Descripción" (genéricas) → retailer
    if _is_generic_brand(fields["marca"]):
        fields["marca"] = retailer


    # Si el nombre revela una marca clara (p.ej. 'Mayagüez') y la extraída es ajena (p.ej. 'Rebajon'), prioriza la del nombre
    if fields.get("nombre"):
        fields["marca"] = _prefer_brand_from_name(fields.get("marca",""), fields["nombre"], raw)
    


    # Si tras normalizar sigue vacía o menor o igual a 2 chars, reintenta con la inferencia del nombre
    bn = _strip_diacritics((fields["marca"] or "").lower())
    if (not bn or len(bn) <= 2) and fields["nombre"]:
        guessed = _guess_brand_from_name(fields["nombre"])
        if guessed:
            fields["marca"] = _normalize_brand(guessed, raw)

    # 3) Referencia
    if not fields["referencia"]:
        fields["referencia"] = _extract_reference(raw)

    # 4) Precio
    if fields.get("_alvi_price"):
        fields["precio"] = fields["_alvi_price"]
    elif fields.get("_jumbo_price"):
        fields["precio"] = fields["_jumbo_price"]    
    else:
        fields["precio"] = extract_price(raw)

        # 4b) Si hay "precio por unidad" ($990 x kg, $990/kg), solo completar si faltan campos
    unit_hint = _extract_unit_from_price_context(raw)
    if unit_hint:
        if not fields.get("unidad"):
            fields["unidad"] = unit_hint
        if not fields.get("cantidad"):
            fields["cantidad"] = "1"



 # 5) Descripción
    if not _is_olimpica(raw):
        m = re.search(r'class="[^"]*(?:productDescriptionText|tabDescriptionValue)[^"]*"[^>]*>(.*?)</', raw, re.S | re.I)
        if m:
            fields["descripcion"] = html_text(m.group(1))[:300]
        if not fields["descripcion"]:
            d = _soup_text_first(raw, "p.deta_descripcion")
            if d:
                fields["descripcion"] = _norm_text(d)[:300]
    else:
        # Olímpica: sin descripción (evitar basura de CSS/JS)
        fields["descripcion"] = ""



    # 6) Cantidad/Unidad desde nombre
    if (not fields["cantidad"] or not fields["unidad"]) and fields["nombre"]:
        cantidad, unidad = _extract_quantity_unit(fields["nombre"])
        if cantidad and not fields["cantidad"]:
            fields["cantidad"] = cantidad
        if unidad and not fields["unidad"]:
            fields["unidad"] = unidad

    # si no hay cantidad/unidad y existe patrón “$XXX x kg|g|l|ml”, asumimos 1 unidad de esa medida
    if (not fields["cantidad"] or not fields["unidad"]):
        m = re.search(r'(?:\$|\b)\s*[\d\.\,]+\s*x\s*(kg|g|l|lt|ml|oz)\b', raw, re.I)
        if m:
            uni = m.group(1).lower()
            uni = {"lt": "l"}.get(uni, uni)
            if not fields["cantidad"]:
                fields["cantidad"] = "1"
            if not fields["unidad"]:
                fields["unidad"] = uni

    # Resolución packs vs. peso cuando el título trae ambos
    if fields.get("nombre"):
        packs, weights = _parse_packs_weights_from_title(fields["nombre"])
        if packs:
            fields["cantidad"] = str(packs)
            fields["unidad"] = "unidades"
        elif (not fields.get("unidad")) and weights:
            pref = next((w for w in weights if w[1] in ("g","kg","ml","l")), weights[0])
            fields["cantidad"] = fields.get("cantidad") or str(pref[0]).rstrip('0').rstrip('.')
            fields["unidad"] = pref[1]




    #  Fallback A: extraer de .txt-product-name (visible)
    if (not fields["cantidad"] or not fields["unidad"]):
        vis = _soup_text_first(raw, ".txt-product-name")
        if vis:
            c2, u2 = _extract_quantity_unit(vis)
            if c2 and not fields["cantidad"]:
                fields["cantidad"] = c2
            if u2 and not fields["unidad"]:
                fields["unidad"] = u2

    # Fallback B (acotado): buscar alrededor del <h1> para evitar “Productos similares” ---
    if (not fields["cantidad"] or not fields["unidad"]):
        h1 = re.search(r"<h1[^>]*>(.*?)</h1>", raw, re.I | re.S)
        slice_txt = raw
        if h1:
            i = h1.start()
            a = max(0, i - 1200); b = min(len(raw), i + 1600)
            slice_txt = raw[a:b]
        plain = html_text(slice_txt)
        c3, u3 = _extract_quantity_unit(plain)
        if c3 and not fields["cantidad"]:
            fields["cantidad"] = c3
        if u3 and not fields["unidad"]:
            fields["unidad"] = u3

    return fields

def build_hints(fields: Dict[str,str]) -> str:
    lines = []
    for k,label in [("nombre","Nombre"),("marca","Marca"),("precio","Precio"),
                    ("referencia","Referencia"),("cantidad","Cantidad"),("unidad","Unidad"),
                    ("descripcion","Descripcion")]:
        v = fields.get(k,"").strip()
        if v:
            if k == "descripcion" and len(v) > 160:
                v = v[:160] + "…"
            lines.append(f"- {label}: {v}")
    s = "\n".join(lines)
    return s[:400]

# Ajustes CUDA/atención 
os.environ.setdefault("PYTORCH_SDP_ATTENTION", "0")              # usa 'eager'
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

def _disable_sdp():
    try:
        from torch.nn.attention import sdpa_kernel
        sdpa_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
    except Exception:
        pass

# Carga del modelo 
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

# Tokens utils
def count_tokens(tok, s: str) -> int:
    return tok(s, return_tensors="pt", add_special_tokens=True)["input_ids"].shape[1]

def chunk_html_by_tokens(tok, html: str, max_prompt_tokens: int, hints: str) -> List[str]:
    prefix = PROMPT_TMPL.format(HTML="", HINTS=hints)
    prefix_toks = count_tokens(tok, prefix)
    max_html_tokens = max(96, max_prompt_tokens - prefix_toks - 16)

    if len(html) < 8000 and re.search(r"(currencyContainer|itemprop=\"price\"|@type\"\s*:\s*\"Offer\")", html, re.I):
        return [html]

    ids = tok(html, add_special_tokens=False)["input_ids"]
    chunks = []
    for i in range(0, len(ids), max_html_tokens):
        sub_ids = ids[i:i+max_html_tokens]
        chunk = tok.decode(sub_ids, skip_special_tokens=True)
        chunks.append(chunk)
    return chunks or [""]

# Selección y saneo de MD (anti-duplicados)
_RE_FENCE = re.compile(r"```(?:markdown)?\s*([\s\S]*?)```", re.IGNORECASE)
_RE_PROMPT_ECHO = re.compile(r"^Please provide.*?provided\.\s*$", re.IGNORECASE | re.MULTILINE)

def _split_md_candidates(md_raw: str) -> List[str]:
    txt = _RE_PROMPT_ECHO.sub("", md_raw).strip()
    blocks = _RE_FENCE.findall(txt)
    if blocks:
        return [b.strip() for b in blocks if b.strip()]
    return [txt] if txt else []

def _score_md(md: str) -> int:
    score = 0
    if md.lstrip().startswith("## "):
        score += 2
    for f in ["Marca", "Precio", "Referencia", "Cantidad", "Unidad", "Descripción"]:
        if re.search(rf"\*\*\s*{f}\s*:\s*\*\*", md, flags=re.I):
            score += 1
    repeats = len(re.findall(r"(?:^|\n)\s*(Nombre|Marca|Precio|Referencia|Cantidad|Unidad|Descripción)\s*:", md, flags=re.I))
    if repeats > 8:
        score -= (repeats - 8)
    return score

def _dedupe_lines(md: str) -> str:
    seen = set()
    out = []
    for ln in md.splitlines():
        key = ln.strip()
        if key and key in seen:
            continue
        seen.add(key)
        out.append(ln)
    s = "\n".join(out)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def _dedupe_title(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    if not s:
        return s
    toks = s.split(" ")
    if len(toks) % 2 == 0:
        mid = len(toks) // 2
        if toks[:mid] == toks[mid:]:
            return " ".join(toks[:mid])
    return s

def _canonicalize(md: str, fields: Dict[str, str]) -> str:
    def grab(label):
        m = re.search(rf"{label}\s*:\s*(.+)", md, flags=re.I)
        return (m.group(1).strip() if m else "")

    # Titulo: intenta usar header; si no, usa el nombre estructurado, luego lo que el LLM haya puesto
    header_name = ""
    m = re.search(r"^##\s+(.+)", md, flags=re.I | re.M)
    if m:
        header_name = _dedupe_title(m.group(1).strip())
    nombre = _dedupe_title(fields.get("nombre") or header_name or grab("Nombre") or "Producto")

    # Para los campos clave, siempre preferimos lo estructurado del extractor
    marca_struct   = (fields.get("marca") or "").strip()
    precio_struct  = (fields.get("precio") or "").strip()
    ref_struct     = (fields.get("referencia") or "").strip()
    cant_struct    = (fields.get("cantidad") or "").strip()
    unidad_struct  = (fields.get("unidad") or "").strip()

    marca  = marca_struct  or grab("Marca")       or "N/D"
    precio = precio_struct or grab("Precio")      or "N/D"
    ref    = ref_struct    or grab("Referencia")  or "N/D"
    cant   = cant_struct   or grab("Cantidad")    or "N/D"
    unidad = unidad_struct or grab("Unidad")      or "N/D"

    # Permite que el modelo aporte, pero acota longitud
    desc   = grab("Descripción") or grab("Descripcion") or fields.get("descripcion") or "N/D"
    if len(desc) > 300:
        desc = desc[:300].rstrip() + "…"

    canon = (
        f"## {nombre}\n\n"
        f"- **Marca:** {marca}\n"
        f"- **Precio:** {precio}\n"
        f"- **Referencia:** {ref}\n"
        f"- **Cantidad:** {cant}\n"
        f"- **Unidad:** {unidad}\n"
        f"- **Descripción:** {desc}\n"
    )
    return canon.strip()


def pick_best_md(md_parts: List[str], fields: Dict[str, str]) -> str:
    candidates = []
    for part in md_parts:
        sub = _split_md_candidates(part)
        candidates.extend(sub)
    if not candidates:
        return ""
    best = max(candidates, key=_score_md)
    best = sanitize_md(best)             
    best = extract_md(best) or best      
    best = _dedupe_lines(best)
    best = _canonicalize(best, fields)
    
    preview = best.splitlines()[0] if best else ""
    _log_price(f"[MD] candidatos_md={len(candidates)} elegido_len={len(best)} first_line='{preview[:80]}'")


    return best

# Post-proceso Markdown 
def extract_md(txt: str) -> str:
    # recorta eco típico
    txt = _RE_PROMPT_ECHO.sub("", txt).strip()

    start = txt.find("<md>"); end = txt.rfind("</md>")
    if start != -1 and end != -1 and end > start:
        return txt[start+4:end].strip()
    if start == -1 and end != -1:
        return txt[:end].strip()

    # fallback: si el modelo puso 'Markdown:' antes del bloque
    cut = txt.rfind("Markdown:")
    if cut != -1:
        txt = txt[cut + len("Markdown:"):]

    drop_keys = [
        "Conserva únicamente información del producto",
        "Elimina menús", "Usa Markdown", "Representa el precio",
        "No inventes información", "Devuelve la respuesta",
        "HTML:", "<html", "</html", "<head", "<body", "class=", "vtex-", "<svg", "</svg",
        "Please provide the Markdown content"
    ]
    lines = []
    for ln in txt.splitlines():
        if any(k in ln for k in drop_keys):
            continue
        lines.append(ln)
    return "\n".join(lines).strip()

def sanitize_md(md: str) -> str:
    md = re.sub(r"<[^>]+>", "", md)
    md = "\n".join(ln for ln in md.splitlines() if "vtex-" not in ln)
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()

def ensure_min_fields(md: str, fields: Dict[str,str]) -> str:
    # Detecta campo
    def has(label):
        pat = rf"(^|\n)\s*(?:- )?\*\*{label}:\*\*"
        return re.search(pat, md, re.I) is not None

    out = md

    # Titulo
    if not re.search(r"(^|\n)##\s+", out, re.I):
        name = fields.get("nombre","") or "Producto"
        name = _dedupe_title(name)
        out = f"## {name}\n\n" + out

    # Campos (solo si faltan)
    if not has("Marca") and fields.get("marca"):
        out += f"\n- **Marca:** {fields['marca']}"
    if (not has("Cantidad") or not has("Unidad")) and (fields.get("cantidad") or fields.get("unidad")):
        if not has("Cantidad"):
            out += f"\n- **Cantidad:** {fields.get('cantidad','N/D')}"
        if not has("Unidad"):
            out += f"\n- **Unidad:** {fields.get('unidad','N/D')}"
    if not has("Precio"):
        out += f"\n- **Precio:** {fields.get('precio','N/D')}"
    if not has("Referencia") and fields.get("referencia"):
        out += f"\n- **Referencia:** {fields['referencia']}"

    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out

# Stopping criteria para </md> 
class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_ids: List[int]): self.stop_ids = stop_ids
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        seq = input_ids[0].tolist()
        if len(seq) < len(self.stop_ids): return False
        return seq[-len(self.stop_ids):] == self.stop_ids

# Generación segura (con retry) 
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

        gen_kwargs = dict(
            max_new_tokens=mnt,
            repetition_penalty=1.0,
            do_sample=False,                     # determinista
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=stopping,
        )
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)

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

# Pipeline de archivo 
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
    # Selección de UN SOLO bloque + canonización
    md = pick_best_md(outputs, fields) or ""
    md = ensure_min_fields(md, fields)
    return md

def process_file(tok, model, in_path: Path, out_dir: Path) -> Optional[Path]:
    try:
        raw = in_path.read_text(encoding="utf-8", errors="ignore")
        raw_focus = focus_html(raw[:MAX_HTML_CHARS])
        cleaned = preclean_html(raw_focus)
        fields = parse_fields(raw)   # usa el HTML original para extraer señales (incluye Angular/Carrefour/Coto)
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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="archivo .html o carpeta")
    ap.add_argument("-o","--out", default="tests_md", help="carpeta de salida")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # CUDA/atención
    os.environ.setdefault("PYTORCH_SDP_ATTENTION", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
    # Carga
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
