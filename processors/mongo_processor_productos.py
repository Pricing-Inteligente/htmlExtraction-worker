import os
import sys
import json
import time
import argparse
import traceback
from typing import Any, Optional
from datetime import datetime

import torch

# Import mongo utilities
from mongo_utils import (
    get_mongo_client,
    find_document_by_id,
    extract_html_from_document,
    save_cleaned_document,
    save_error_document,
    check_existing_document,
    derive_clean_database,
    generate_clean_collection_name,
    to_object_id,
    to_str_id,
    now_iso
)

# Importa tu pipeline principal (no tocar)
from extractors.LimpiezaGPU import load_model, focus_html, preclean_html, parse_fields, html_to_md

# =================== Pipeline ===================

def process_html(tok, model, html_raw: str) -> dict:
    t0 = time.time()
    raw_focus = focus_html(html_raw)
    cleaned = preclean_html(raw_focus)
    fields = parse_fields(html_raw)
    md = html_to_md(tok, model, cleaned, fields)
    t1 = time.time()

    return {
        "body_cleaned_markdown": md,
        "clean_fields": fields,
        "clean_stats": {
            "started_at": now_iso(),
            "finished_at": now_iso(),
            "elapsed_sec": round(t1 - t0, 3),
            "len_html_raw": len(html_raw or ""),
            "len_cleaned": len(md or ""),
            "compression_ratio_chars": round((len(md or "") / max(1, len(html_raw or ""))), 4),
        }
    }

# =================== Core ===================

def clean_one_by_id(
    id_value: Any,
    collection: str,
    database: str,
    mongo_uri: str,
    body_field: str = "data.html_raw",
    clean_collection: str = "clean_docs",
    force: bool = False,
    verbose: bool = True
) -> dict:
    """
    Limpia un documento por _id. Todo viene de parámetros, no usa .env.
    
    Args:
        id_value: ID del documento
        collection: Nombre de la colección de origen
        database: Nombre de la base de datos de origen
        mongo_uri: URI de conexión a MongoDB
        body_field: Campo donde está el HTML (default: "data.html_raw")
        clean_collection: Nombre de la colección de destino (default: "clean_docs")
        force: Si True, reprocesa aunque ya exista
        verbose: Si True, imprime información de progreso
    """
    _id = to_object_id(id_value)
    
    # Derive clean database name
    clean_database = derive_clean_database(database)
    
    # Generar nombre de colección automáticamente (ignorar clean_collection pasado)
    clean_collection = generate_clean_collection_name("product", _id)
    
    # Get MongoDB client
    client = get_mongo_client(mongo_uri)
    
    # Find document
    doc, col_name = find_document_by_id(client, database, collection, _id)
    
    if not doc:
        return {
            "status": "not_found",
            "message": f"No se encontró el documento con _id={_id} en {database}.{collection}",
            "db": database,
            "collection": collection
        }
    
    # Use the collection name found (might be different from requested)
    if not col_name:
        col_name = collection
    
    src_id_str = to_str_id(_id)
    if verbose:
        print(f"[FOUND] _id={src_id_str} en colección de origen '{col_name}'")
    
    # Extract HTML
    html_raw = extract_html_from_document(doc, body_field)
    if not html_raw:
        return {
            "status": "skip",
            "message": f"Documento {_id} no tiene HTML en '{body_field}'",
            "source_collection": col_name
        }
    
    # Check if already exists
    existing = check_existing_document(client, clean_database, clean_collection, _id, col_name)
    if existing and not force:
        return {
            "status": "exists",
            "message": "Ya existía en destino. Usa force=True para re-procesar.",
            "source_collection": col_name,
            "dest_db": clean_database,
            "dest_collection": clean_collection,
            "dest_id": to_str_id(existing.get("_id"))
        }
    
    # Cargar modelo (una sola vez por proceso)
    global _CACHED_MODEL
    if "_CACHED_MODEL" not in globals() or _CACHED_MODEL is None:
        if verbose:
            print("[MODEL] Cargando modelo/tokenizer…")
        tok, model = load_model()
        _CACHED_MODEL = (tok, model)
    else:
        tok, model = _CACHED_MODEL
    
    # Ejecutar limpieza
    try:
        if verbose:
            print(f"[RUN] Limpieza para _id={src_id_str}")
        result = process_html(tok, model, html_raw)
        
        # Documento de salida
        out_doc = {
            "source_id": _id,
            "source_collection": col_name,
            "source_db": database,
            "created_at": now_iso(),
            "body_cleaned_markdown": result["body_cleaned_markdown"],
            "clean_fields": result["clean_fields"],
            "clean_stats": result["clean_stats"],
        }
        
        # Copiar metadatos que te interesa arrastrar
        for field in ["producto", "marca", "pais", "retail", "url", "fecha_scraping"]:
            if field in doc:
                out_doc[field] = doc[field]
        
        # Completar precio si es posible
        out_doc = completar_precio(out_doc)
        print("[API_COMPLETION]", out_doc.get('clean_fields', {}).get('precio'))
        
        # Save using mongo_utils
        from pymongo import ASCENDING
        from mongo_utils import ensure_index
        db = client[clean_database]
        dst_col = db[clean_collection]
        ensure_index(
            dst_col,
            [("source_id", ASCENDING), ("source_collection", ASCENDING)],
            "uniq_source_id_collection",
            unique=True
        )
        
        dst_col.update_one(
            {"source_id": _id, "source_collection": col_name},
            {"$set": out_doc},
            upsert=True
        )
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return {
            "status": "ok",
            "message": "Documento limpiado y guardado en colección de destino",
            "source_id": src_id_str,
            "source_collection": col_name,
            "dest_db": clean_database,
            "dest_collection": clean_collection
        }
    
    except Exception as e:
        err = traceback.format_exc()
        # Guardar registro de error
        save_error_document(
            client,
            clean_database,
            clean_collection,
            _id,
            col_name,
            database,
            e,
            err,
            doc_kind=None
        )
        
        return {
            "status": "fail",
            "message": str(e),
            "traceback": err,
            "source_collection": col_name,
            "dest_db": clean_database,
            "dest_collection": clean_collection
        }

# =================== CLI ===================

def parse_args():
    p = argparse.ArgumentParser(description="Limpia un documento por _id y guarda en una colección única de la BD destino.")
    p.add_argument("id", help="Valor de _id (24-hex de ObjectId o string)")
    p.add_argument("--collection", "-c", required=True, help="Nombre de la colección de ORIGEN")
    p.add_argument("--database", "-d", required=True, help="Nombre de la base de datos de ORIGEN")
    p.add_argument("--mongo-uri", default="mongodb://localhost:27017", help="URI de MongoDB")
    p.add_argument("--body-field", default="data.html_raw", help="Campo donde está el HTML")
    p.add_argument("--clean-collection", default="clean_docs", help="Colección de destino")
    p.add_argument("--force", "-f", action="store_true", help="Reprocesa aunque ya exista en destino.")
    return p.parse_args()

# =================== Función para importar ===================

def main(
    id_value: str,
    collection: str,
    database: str,
    mongo_uri: str = "mongodb://localhost:27017",
    body_field: str = "data.html_raw",
    clean_collection: str = None,  # Se ignora, se genera automáticamente
    force: bool = False,
    verbose: bool = True
) -> dict:
    """
    Función principal reutilizable desde otros módulos (ej. FastAPI).
    Nota: clean_collection se genera automáticamente con formato (fecha)_product_(id-3digitos)
    """
    print(f"[MAIN] Limpieza para id={id_value}, collection={collection}, database={database}", flush=True)
    return clean_one_by_id(
        id_value=id_value,
        collection=collection,
        database=database,
        mongo_uri=mongo_uri,
        body_field=body_field,
        clean_collection=clean_collection,  # Se ignora internamente
        force=force,
        verbose=verbose
    )

if __name__ == "__main__":   
    args = parse_args()
    res = clean_one_by_id(
        args.id,
        collection=args.collection,
        database=args.database,
        mongo_uri=args.mongo_uri,
        body_field=args.body_field,
        clean_collection=args.clean_collection,
        force=args.force,
        verbose=True
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    status = res.get("status")
    sys.exit(0 if status in ("ok", "exists", "skip") else 1)
    
    
# ========================================================
# =================== Mapeo de precios ===================
import requests

def completar_precio(producto: dict) -> dict:
    print ("Completando precio...")
    # Verifica si falta precio y el retail es Chedraui
    if not producto.get('clean_fields', {}).get('precio') and producto.get('retail', '').lower() == 'chedraui':
        referencia = producto.get('clean_fields', {}).get('referencia')
        if referencia:
            url = f'https://www.chedraui.com.mx/api/catalog_system/pub/products/search/?fq=productId:{referencia}'
            try:
                resp = requests.get(url, timeout=5)
                resp.raise_for_status()
                data = resp.json()
                if data and isinstance(data, list) and 'items' in data[0]:
                    items = data[0]['items']
                    if items and 'sellers' in items[0]:
                        sellers = items[0]['sellers']
                        # Busca el vendedor Chedraui
                        for seller in sellers:
                            if seller.get('sellerName', '').lower() == 'chedraui':
                                precio = seller.get('commertialOffer', {}).get('Price')
                                if precio is not None:
                                    producto['clean_fields']['precio'] = str(precio)
                                    break
            except Exception as e:
                print(f"No se pudo obtener el precio: {e}")
    return producto
