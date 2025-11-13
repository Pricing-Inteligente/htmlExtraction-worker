"""
MongoDB utilities for connection and document operations.
No environment variable dependencies - all config comes from parameters.
"""
import os
from typing import Optional, Tuple, Any, Dict
from datetime import datetime
from pymongo import MongoClient, ASCENDING
from bson import ObjectId


# Variables globales para almacenar los nombres de colección de la sesión
_COLLECTION_VARIABLE = None
_COLLECTION_PRODUCT = None
_SESSION_DATE = None

def initialize_session_collections():
    """
    Inicializa los nombres de colección al inicio del worker.
    Se generan una vez y se usan durante toda la sesión.
    """
    global _COLLECTION_VARIABLE, _COLLECTION_PRODUCT, _SESSION_DATE
    
    # Fecha actual en formato día_mes_año
    today = datetime.now()
    fecha_str = f"{today.day:02d}_{today.month:02d}_{today.year}"
    
    # Generar ID de sesión único de 3 dígitos basado en timestamp y PID
    import os
    import time
    session_hash = abs(hash(f"{time.time()}_{os.getpid()}")) % 1000
    id_3digits = f"{session_hash:03d}"
    
    # Generar nombres de colección
    _COLLECTION_VARIABLE = f"{fecha_str}_variable_{id_3digits}"
    _COLLECTION_PRODUCT = f"{fecha_str}_product_{id_3digits}"
    _SESSION_DATE = fecha_str
    
    print(f"📋 Colecciones de sesión inicializadas:")
    print(f"   Variables: {_COLLECTION_VARIABLE}")
    print(f"   Productos: {_COLLECTION_PRODUCT}")
    
    return _COLLECTION_VARIABLE, _COLLECTION_PRODUCT

def get_clean_collection_name(doc_type: str) -> str:
    """
    Obtiene el nombre de la colección de destino para el tipo de documento.
    Debe llamarse initialize_session_collections() primero.
    La fecha se mantiene fija desde el inicio del programa, no cambia aunque cambie el día.
    
    Args:
        doc_type: "product" o "variable"
    
    Returns:
        Nombre de colección predefinido para la sesión (con fecha de inicio del programa)
    """
    global _COLLECTION_VARIABLE, _COLLECTION_PRODUCT
    
    # Si no están inicializadas, inicializarlas ahora
    if _COLLECTION_VARIABLE is None or _COLLECTION_PRODUCT is None:
        initialize_session_collections()
    
    # NO verificar cambio de día - mantener la fecha de inicio del programa
    
    # Normalizar tipo
    doc_type = doc_type.lower()
    if doc_type in ["variable", "var", "variables"]:
        return _COLLECTION_VARIABLE
    elif doc_type in ["product", "producto", "productos"]:
        return _COLLECTION_PRODUCT
    else:
        # Default a variable
        return _COLLECTION_VARIABLE

def generate_clean_collection_name(doc_type: str, doc_id: Any = None) -> str:
    """
    Función de compatibilidad que usa get_clean_collection_name.
    """
    return get_clean_collection_name(doc_type)


def now_iso() -> str:
    """Returns current UTC time in ISO format."""
    return datetime.utcnow().isoformat() + "Z"


def to_object_id(id_str: Any):
    """Convierte a ObjectId si parece válido; si no, devuelve el string original."""
    try:
        if isinstance(id_str, ObjectId):
            return id_str
        if isinstance(id_str, str) and len(id_str) == 24:
            return ObjectId(id_str)
    except Exception:
        pass
    return id_str


def to_str_id(_id: Any) -> str:
    """Convierte un ID a string."""
    try:
        return str(_id)
    except Exception:
        return f"{_id!r}"


def get_nested(d: dict, dotted_path: str, default=None):
    """Obtiene d['a']['b']... a partir de 'a.b'. Si no existe, devuelve default."""
    cur = d
    for part in dotted_path.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def derive_clean_database(source_database: str) -> str:
    """
    Derives the clean database name from the source database name.
    Examples:
        raw_variables_playwright -> clean_variables_playwright
        raw_productos_playwright -> clean_productos_playwright
        raw_variables -> clean_variables
        raw_productos -> clean_productos
    """
    if source_database.startswith("raw_"):
        return source_database.replace("raw_", "clean_", 1)
    # If it doesn't start with raw_, just prepend clean_
    return f"clean_{source_database}"


def get_mongo_client(mongo_uri: str) -> MongoClient:
    """Creates and returns a MongoDB client."""
    return MongoClient(mongo_uri)


def find_document_by_id(
    client: MongoClient,
    database: str,
    collection: str,
    doc_id: Any
) -> Tuple[Optional[dict], Optional[str]]:
    """
    Finds a document by ID in the specified database and collection.
    
    Returns:
        Tuple of (document, collection_name) or (None, None) if not found.
    """
    db = client[database]
    _id = to_object_id(doc_id)
    
    # Try the specified collection first
    doc = db[collection].find_one({"_id": _id})
    if doc is not None:
        return doc, collection
    
    # If not found, search in all collections (fallback)
    for col_name in db.list_collection_names():
        if col_name == collection:
            continue  # Already tried
        doc = db[col_name].find_one({"_id": _id})
        if doc is not None:
            return doc, col_name
    
    return None, None


def extract_html_from_document(doc: dict, body_field: str = "data.html_raw") -> Optional[str]:
    """
    Extracts HTML content from a document using the specified body field path.
    
    Args:
        doc: MongoDB document
        body_field: Dot-notation path to the HTML field (e.g., "data.html_raw")
    
    Returns:
        HTML string or None if not found/invalid
    """
    html_raw = get_nested(doc, body_field, None)
    if isinstance(html_raw, str) and html_raw.strip():
        return html_raw
    return None


def ensure_index(collection, index_fields: list, index_name: str, unique: bool = True):
    """Ensures an index exists on the collection."""
    try:
        collection.create_index(
            index_fields,
            name=index_name,
            unique=unique
        )
    except Exception:
        pass  # Index might already exist


def save_cleaned_document(
    client: MongoClient,
    clean_database: str,
    clean_collection: str,
    source_id: Any,
    source_collection: str,
    source_database: str,
    cleaned_data: dict,
    doc_kind: str = None,
    metadata_fields: list = None
) -> dict:
    """
    Saves a cleaned document to the clean database.
    
    Args:
        client: MongoDB client
        clean_database: Destination database name
        clean_collection: Destination collection name
        source_id: Source document ID
        source_collection: Source collection name
        source_database: Source database name
        cleaned_data: Dictionary with cleaned data (body_cleaned_markdown, clean_fields, clean_stats)
        doc_kind: Optional document kind (e.g., "variable", "producto")
        metadata_fields: Optional list of field names to copy from source document
    
    Returns:
        Dictionary with save result
    """
    db = client[clean_database]
    dst_col = db[clean_collection]
    
    # Ensure index
    ensure_index(
        dst_col,
        [("source_id", ASCENDING), ("source_collection", ASCENDING)],
        "uniq_source_id_collection",
        unique=True
    )
    
    # Build output document
    out_doc = {
        "source_id": source_id,
        "source_collection": source_collection,
        "source_db": source_database,
        "created_at": now_iso(),
        "body_cleaned_markdown": cleaned_data.get("body_cleaned_markdown"),
        "clean_fields": cleaned_data.get("clean_fields", {}),
        "clean_stats": cleaned_data.get("clean_stats", {}),
    }
    
    if doc_kind:
        out_doc["doc_kind"] = doc_kind
    
    # Add metadata fields if provided
    if metadata_fields:
        # Note: This assumes the source document is available in cleaned_data
        # If not, the caller should pass metadata separately
        pass
    
    # Upsert
    dst_col.update_one(
        {"source_id": source_id, "source_collection": source_collection},
        {"$set": out_doc},
        upsert=True
    )
    
    return {
        "status": "ok",
        "dest_db": clean_database,
        "dest_collection": clean_collection
    }


def save_error_document(
    client: MongoClient,
    clean_database: str,
    clean_collection: str,
    source_id: Any,
    source_collection: str,
    source_database: str,
    error: Exception,
    traceback_str: str,
    doc_kind: str = None
):
    """Saves an error document when processing fails."""
    db = client[clean_database]
    dst_col = db[clean_collection]
    
    try:
        dst_col.update_one(
            {"source_id": source_id, "source_collection": source_collection},
            {"$set": {
                "source_db": source_database,
                "created_at": now_iso(),
                "clean_error": {"message": str(error), "traceback": traceback_str},
                "doc_kind": doc_kind,
            }},
            upsert=True
        )
    except Exception:
        pass  # Silently fail if we can't save error


def check_existing_document(
    client: MongoClient,
    clean_database: str,
    clean_collection: str,
    source_id: Any,
    source_collection: str
) -> Optional[dict]:
    """Checks if a cleaned document already exists."""
    db = client[clean_database]
    dst_col = db[clean_collection]
    return dst_col.find_one({"source_id": source_id, "source_collection": source_collection})

