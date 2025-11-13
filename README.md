# Extraction Service

Servicio de extracción y limpieza de datos desde MongoDB usando RabbitMQ.

## Estructura del Proyecto

```
extraction/
├── main.py                    # Punto de entrada principal (para Docker)
├── rabbit_consumer.py         # Consumer de RabbitMQ
├── mongo_utils.py             # Utilidades para MongoDB
│
├── extractors/                # Extractores (NO MODIFICAR)
│   ├── __init__.py
│   ├── LimpiezaGPU_var.py    # Extractor de variables
│   └── LimpiezaGPU.py        # Extractor de productos
│
├── processors/                # Procesadores MongoDB
│   ├── __init__.py
│   ├── mongo_processor_variables.py  # Procesador para variables
│   └── mongo_processor_productos.py  # Procesador para productos
│
├── watchdog_consumer.sh      # Script watchdog
├── start_extraction.sh        # Script de inicio
└── Dockerfile                 # Dockerfile del servicio
```

## Uso

### Con Docker
```bash
docker build -t extraction-service .
docker run extraction-service
```

### Directamente
```bash
python main.py
```

### Con scripts
```bash
./start_extraction.sh start
```

## Formato de Mensaje RabbitMQ

```json
{
    "database": "raw_variables_playwright",
    "collection": "nombre_coleccion_variables",
    "_id": "507f1f77bcf86cd799439012",
    "mongo_uri": "mongodb://10.34.1.50:17048",  // opcional
    "body_field": "data.html_raw",               // opcional (default: "data.html_raw")
    "clean_collection": "clean_docs"             // opcional (default: "clean_docs")
}
```

## Notas

- Los archivos en `extractors/` NO deben ser modificados
- Todas las configuraciones vienen desde RabbitMQ (no usa .env)
- La base de datos de destino se deriva automáticamente: `raw_*` → `clean_*`

