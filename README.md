# Extraction Service

Servicio que consume mensajes de RabbitMQ, extrae documentos desde MongoDB y genera colecciones limpias listas para su posterior indexación.

## Visión general

1. `main.py` inicializa las colecciones de trabajo y lanza el `rabbit_consumer`.
2. El consumer procesa primero la cola `variables_ids` y, cuando termina, continúa con `productos_ids`.
3. Cada mensaje indica `database`, `collection`, `_id` y opcionalmente `mongo_uri` / `body_field`. El servicio no utiliza `.env`: todo llega en el payload.
4. Los procesadores en `processors/` delegan la limpieza a los extractores GPU (`extractors/`), generando documentos en las colecciones `clean_*`.
5. Se mantiene un heartbeat en `/tmp/rabbit_consumer_heartbeat.txt` para monitoreo básico.



## Ejecución

### Docker directo
```bash
docker build -t extraction-service .
docker run --rm extraction-service
```

### Docker Compose
`docker-compose.yml` levanta RabbitMQ, MongoDB y el worker con la red y credenciales ya configuradas:
```bash
docker-compose up --build
```

### Ejecución local (requiere RabbitMQ y Mongo activos)
```bash
python3 main.py
```

## Formato de mensaje RabbitMQ

```jsonc
{
  "_id": "507f1f77bcf86cd799439012",
  "database": "raw_variables_playwright",
  "collection": "nombre_coleccion_variables",
  "mongo_uri": "mongodb://10.34.1.50:17048", // opcional, default RabbitConsumer.MONGO_URI
  "body_field": "data.html_raw"              // opcional, default "data.html_raw"
}
```

Para productos se envían mensajes idénticos apuntando a la cola `productos_ids`. La colección limpia se deduce automáticamente (ej. `raw_variables_*` → `clean_variables_*`).

## Logs y monitoreo

- Heartbeat: `/tmp/rabbit_consumer_heartbeat.txt` (timestamp Unix).
- Logs estándar describen el progreso de cada ID y las excepciones.
- El watchdog (`watchdog.sh`) puede usarse como entrypoint para reiniciar el worker si deja de latir el heartbeat.

## Buenas prácticas

- No modificar los archivos dentro de `extractors/`; son pipelines GPU validados.
- Si necesitas limpiar colecciones manualmente, usa scripts auxiliares locales (ignorados por git).
- Mantén RabbitMQ y Mongo accesibles desde la misma red que el worker (valores por defecto: host `10.34.1.50`, puertos `17047/17048`).

