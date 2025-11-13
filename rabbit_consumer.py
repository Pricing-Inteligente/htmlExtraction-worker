"""
Pure RabbitMQ consumer - no environment variable dependencies.
All configuration comes from RabbitMQ messages.
"""
import pika
import time
import json
import os
from processors.mongo_processor_variables import main as main_variables
from processors.mongo_processor_productos import main as main_productos

# RabbitMQ connection configuration
RABBIT_HOST = "10.34.1.50"
RABBIT_PORT = 17047
RABBIT_USER = "admin"
RABBIT_PASS = "adminpassword"

# MongoDB connection configuration
MONGO_URI = "mongodb://10.34.1.50:17048"

# Configuración de heartbeat
HEARTBEAT_FILE = "/tmp/rabbit_consumer_heartbeat.txt"

# Flag global para controlar el paso a la siguiente cola
_variables_finished = False


def update_heartbeat():
    """Actualiza el archivo de heartbeat con el timestamp actual"""
    try:
        with open(HEARTBEAT_FILE, 'w') as f:
            f.write(str(int(time.time())))
    except Exception as e:
        # Silencioso - no queremos que errores de heartbeat afecten el procesamiento
        pass


def callback_variables(ch, method, properties, body):
    """Callback para procesar mensajes de variables desde RabbitMQ."""
    try:
        update_heartbeat()
        
        # Decodificar y loggear el body recibido para debug
        body_str = body.decode("utf-8")
        print(f"[DEBUG] Body recibido: {body_str[:200]}...")  # Primeros 200 chars
        
        # Intentar parsear JSON
        try:
            data = json.loads(body_str)
        except json.JSONDecodeError as e:
            # Si falla, intentar con ast.literal_eval (para JSON con comillas simples)
            import ast
            try:
                print(f"[WARN] JSON inválido, intentando con ast.literal_eval...")
                data = ast.literal_eval(body_str)
            except Exception as e2:
                print(f"[ERROR] Body recibido completo: {body_str}")
                print(f"[ERROR] No se pudo parsear como JSON ni como literal: {e}, {e2}")
                raise ValueError(f"Invalid JSON format: {e}")
        
        # Extract all required fields from payload
        doc_id = data.get("_id")
        collection = data.get("collection")
        database = data.get("database")
        
        # Optional fields with defaults
        mongo_uri = data.get("mongo_uri", MONGO_URI)
        body_field = data.get("body_field", "data.html_raw")
        # clean_collection se genera automáticamente, ignoramos el del payload
        
        if not doc_id or not collection or not database:
            raise ValueError(f"Missing required fields: _id={doc_id}, collection={collection}, database={database}")
        
        print(f"[Variables] Procesando id={doc_id}, collection={collection}, database={database}")
        result = main_variables(
            id_value=doc_id,
            collection=collection,
            database=database,
            mongo_uri=mongo_uri,
            body_field=body_field,
            force=True
        )
        print(f"✅ Variables limpieza completada: {result}")
        
        ch.basic_ack(delivery_tag=method.delivery_tag)
    except Exception as e:
        print(f"❌ Error procesando variable: {e}")
        import traceback
        traceback.print_exc()
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)


def callback_productos(ch, method, properties, body):
    """Callback para procesar mensajes de productos desde RabbitMQ."""
    try:
        update_heartbeat()
        
        # Decodificar y loggear el body recibido para debug
        body_str = body.decode("utf-8")
        print(f"[DEBUG] Body recibido: {body_str[:200]}...")  # Primeros 200 chars
        
        # Intentar parsear JSON
        try:
            data = json.loads(body_str)
        except json.JSONDecodeError as e:
            # Si falla, intentar con ast.literal_eval (para JSON con comillas simples)
            import ast
            try:
                print(f"[WARN] JSON inválido, intentando con ast.literal_eval...")
                data = ast.literal_eval(body_str)
            except Exception as e2:
                print(f"[ERROR] Body recibido completo: {body_str}")
                print(f"[ERROR] No se pudo parsear como JSON ni como literal: {e}, {e2}")
                raise ValueError(f"Invalid JSON format: {e}")
        
        # Extract all required fields from payload
        doc_id = data.get("_id")
        collection = data.get("collection")
        database = data.get("database")
        
        # Optional fields with defaults
        mongo_uri = data.get("mongo_uri", MONGO_URI)
        body_field = data.get("body_field", "data.html_raw")
        # clean_collection se genera automáticamente, ignoramos el del payload
        
        if not doc_id or not collection or not database:
            raise ValueError(f"Missing required fields: _id={doc_id}, collection={collection}, database={database}")
        
        print(f"[Productos] Procesando id={doc_id}, collection={collection}, database={database}")
        result = main_productos(
            id_value=doc_id,
            collection=collection,
            database=database,
            mongo_uri=mongo_uri,
            body_field=body_field,
            force=True
        )
        print(f"✅ Productos limpieza completada: {result}")
        
        ch.basic_ack(delivery_tag=method.delivery_tag)
    except Exception as e:
        print(f"❌ Error procesando producto: {e}")
        import traceback
        traceback.print_exc()
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)


def consume_queue(queue_name, callback, stop_on_empty=False, empty_timeout=30, max_retries=3):
    """
    Consume mensajes de una cola con reconexión automática.
    
    Args:
        queue_name: Nombre de la cola
        callback: Función callback para procesar mensajes
        stop_on_empty: Si True, detiene cuando la cola está vacía por empty_timeout segundos
        empty_timeout: Segundos sin mensajes antes de considerar la cola vacía
        max_retries: Número máximo de intentos de reconexión
    """
    global _variables_finished
    
    # Inicializar heartbeat
    update_heartbeat()
    
    retry_count = 0
    while retry_count < max_retries:
        try:
            credentials = pika.PlainCredentials(RABBIT_USER, RABBIT_PASS)
            connection = pika.BlockingConnection(
                pika.ConnectionParameters(
                    host=RABBIT_HOST,
                    port=RABBIT_PORT,
                    heartbeat=600,
                    credentials=credentials,
                    connection_attempts=3,
                    retry_delay=5
                )
            )
            channel = connection.channel()
            channel.queue_declare(queue=queue_name, durable=True)
            channel.basic_qos(prefetch_count=1)

            print(f"📥 Escuchando mensajes de la cola '{queue_name}'...")
            update_heartbeat()
            retry_count = 0
            
            if stop_on_empty:
                # Modo con timeout: consume hasta que no haya mensajes por empty_timeout segundos
                last_message_time = time.time()
                initial_time = time.time()
                
                def callback_with_timestamp(ch, method, properties, body):
                    nonlocal last_message_time
                    last_message_time = time.time()
                    update_heartbeat()
                    callback(ch, method, properties, body)
                
                channel.basic_consume(queue=queue_name, on_message_callback=callback_with_timestamp, auto_ack=False)
                
                try:
                    while True:
                        connection.process_data_events(time_limit=1)
                        update_heartbeat()
                        
                        elapsed = time.time() - last_message_time
                        if elapsed > empty_timeout:
                            method_frame, header_frame, body = channel.basic_get(queue=queue_name, auto_ack=False)
                            if method_frame is None:
                                total_time = time.time() - initial_time
                                print(f"⏸️  Cola '{queue_name}' vacía por {empty_timeout}s. Tiempo total: {total_time:.1f}s")
                                print(f"🔄 Pasando a siguiente cola...")
                                break
                            else:
                                class MockMethod:
                                    def __init__(self, delivery_tag):
                                        self.delivery_tag = delivery_tag
                                
                                mock_method = MockMethod(method_frame.delivery_tag)
                                try:
                                    callback(channel, mock_method, header_frame, body)
                                except Exception as e:
                                    print(f"❌ Error procesando mensaje: {e}")
                                    channel.basic_nack(delivery_tag=method_frame.delivery_tag, requeue=True)
                                last_message_time = time.time()
                except (pika.exceptions.ConnectionClosed, pika.exceptions.ChannelClosed, pika.exceptions.StreamLostError) as e:
                    print(f"⚠️  Conexión perdida: {e}. Intentando reconectar...")
                    retry_count += 1
                    if retry_count < max_retries:
                        time.sleep(5)
                        continue
                    else:
                        raise
                except KeyboardInterrupt:
                    print(f"\n⚠️  Interrupción recibida. Deteniendo consumo de '{queue_name}'...")
                    channel.stop_consuming()
                    break
            else:
                # Modo normal: consume indefinidamente
                channel.basic_consume(queue=queue_name, on_message_callback=callback, auto_ack=False)
                try:
                    while True:
                        connection.process_data_events(time_limit=5)
                        update_heartbeat()
                        
                except (pika.exceptions.ConnectionClosed, pika.exceptions.ChannelClosed, pika.exceptions.StreamLostError) as e:
                    print(f"⚠️  Conexión perdida: {e}. Intentando reconectar...")
                    retry_count += 1
                    if retry_count < max_retries:
                        time.sleep(5)
                        continue
                    else:
                        raise
                except KeyboardInterrupt:
                    print(f"\n⚠️  Interrupción recibida. Deteniendo consumo de '{queue_name}'...")
                    channel.stop_consuming()
                    break
            
            connection.close()
            break
            
        except (pika.exceptions.ConnectionClosed, pika.exceptions.ChannelClosed, pika.exceptions.StreamLostError) as e:
            print(f"⚠️  Error de conexión: {e}")
            retry_count += 1
            if retry_count < max_retries:
                wait_time = min(5 * retry_count, 30)
                print(f"🔄 Reintentando conexión en {wait_time}s... (intento {retry_count}/{max_retries})")
                time.sleep(wait_time)
            else:
                print(f"❌ No se pudo reconectar después de {max_retries} intentos")
                raise
        except Exception as e:
            print(f"❌ Error inesperado: {e}")
            retry_count += 1
            if retry_count < max_retries:
                time.sleep(5)
                continue
            else:
                raise
    
    if queue_name == "variables_ids":
        _variables_finished = True

