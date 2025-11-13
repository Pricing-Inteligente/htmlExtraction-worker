#!/usr/bin/env python3
"""
Main entry point for the extraction service.
This is the file to run in Docker or directly.
"""
import sys
import os

# Add current directory to path to ensure imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rabbit_consumer import (
    update_heartbeat,
    consume_queue,
    callback_variables,
    callback_productos,
    HEARTBEAT_FILE
)
from mongo_utils import initialize_session_collections

if __name__ == "__main__":
    try:
        # Inicializar nombres de colección al inicio de la sesión
        print("=" * 60)
        print("🚀 INICIANDO WORKER")
        print("=" * 60)
        initialize_session_collections()
        
        # Inicializar heartbeat
        update_heartbeat()
        
        print("=" * 60)
        print("🚀 INICIANDO CONSUMER - Fase 1: Variables")
        print("=" * 60)
        _variables_finished = False
        consume_queue("variables_ids", callback_variables, stop_on_empty=True, empty_timeout=30)
        
        print("=" * 60)
        print("🚀 Fase 2: Productos")
        print("=" * 60)
        consume_queue("productos_ids", callback_productos, stop_on_empty=False)
        
        print("✅ Consumer terminó normalmente")
        
    except KeyboardInterrupt:
        print("\n👋 Consumer detenido por el usuario")
    finally:
        if os.path.exists(HEARTBEAT_FILE):
            try:
                os.remove(HEARTBEAT_FILE)
            except Exception:
                pass

