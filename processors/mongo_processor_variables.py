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
from extractors.LimpiezaGPU_var import load_model, focus_html, preclean_html, parse_fields, html_to_md

# =================== Pipeline ===================
from bs4 import BeautifulSoup
def extract_table_fields_fast(html_raw: str) -> dict:
    """
    Intenta extraer los campos de la segunda tabla con clase 'table-responsive'
    mapeando headers -> values de forma segura.
    Devuelve un diccionario vacío si no se encuentra nada.
    """
    soup = BeautifulSoup(html_raw, "html.parser")
    tables = soup.find_all("div", class_="table-responsive")
    if len(tables) < 2:
        return {}

    target_table = tables[1]

    # Leer headers de la tabla
    header_row = target_table.find("thead").find("tr")
    if not header_row:
        return {}
    headers = [th.get_text(strip=True) for th in header_row.find_all("th")]

    # Leer la primera fila de datos (después del thead)
    row = target_table.find("tr").find_next("tr")
    if not row:
        return {}
    values = [td.get_text(strip=True) for td in row.find_all("td")]

    # Mapear headers -> values (solo hasta la cantidad de headers)
    fields = {headers[i]: values[i] if i < len(values) else "" for i in range(len(headers))}

    # Eliminar keys vacías (como <th></th>)
    fields = {k: v for k, v in fields.items() if k}

    return fields


def process_html(tok, model, html_raw: str) -> dict:
    t0 = time.time()

    # ---------------- Fast extraction ----------------
    fields = extract_table_fields_fast(html_raw)
    if fields:
        # Si encontramos algo, nos saltamos todo el procesamiento pesado
        md = ""  # opcional: no generar markdown aquí
    else:
        # ---------------- Heavy cleaning ----------------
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
    clean_collection = generate_clean_collection_name("variable", _id)
    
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
        print(f"[Variables][FOUND] _id={src_id_str} en colección de origen '{col_name}'")
    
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
    global _CACHED_MODEL_VARS
    if "_CACHED_MODEL_VARS" not in globals() or _CACHED_MODEL_VARS is None:
        if verbose:
            print("[Variables][MODEL] Cargando modelo/tokenizer…")
        tok, model = load_model()
        _CACHED_MODEL_VARS = (tok, model)
    else:
        tok, model = _CACHED_MODEL_VARS
    
    # Ejecutar limpieza
    try:
        if verbose:
            print(f"[Variables][RUN] Limpieza para _id={src_id_str}")
        result = process_html(tok, model, html_raw)
        
        # Build output document with metadata
        out_doc = {
            "source_id": _id,
            "source_collection": col_name,
            "source_db": database,
            "created_at": now_iso(),
            "body_cleaned_markdown": result.get("body_cleaned_markdown"),
            "clean_fields": result.get("clean_fields", {}),
            "clean_stats": result.get("clean_stats", {}),
            "doc_kind": "variable",
        }
        
        # Copiar metadatos específicos de variables
        for field in ["pais", "fecha_scraping", "url", "variable"]:
            if field in doc:
                out_doc[field] = doc[field]
        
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
            doc_kind="variable"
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
    p = argparse.ArgumentParser(description="Limpia un documento por _id (variables) y guarda en una colección única de la BD destino.")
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
    Función principal reutilizable desde otros módulos (ej. Rabbit consumer).
    Nota: clean_collection se genera automáticamente con formato (fecha)_variable_(id-3digitos)
    """
    print(f"[Variables][MAIN] Limpieza para id={id_value}, collection={collection}, database={database}", flush=True)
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
