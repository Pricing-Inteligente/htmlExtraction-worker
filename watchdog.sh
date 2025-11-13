#!/bin/bash
# Simple watchdog - monitorea heartbeat y reinicia el proceso si falla

HEARTBEAT_FILE="/tmp/rabbit_consumer_heartbeat.txt"
HEARTBEAT_TIMEOUT=300  # 5 minutos sin heartbeat
CHECK_INTERVAL=30      # Verificar cada 30 segundos

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

check_heartbeat() {
    [ ! -f "$HEARTBEAT_FILE" ] && return 1
    local last=$(cat "$HEARTBEAT_FILE" 2>/dev/null)
    [ -z "$last" ] && return 1
    local elapsed=$(($(date +%s) - last))
    [ $elapsed -gt $HEARTBEAT_TIMEOUT ] && return 1
    return 0
}

start_process() {
    log "🚀 Iniciando proceso..."
    rm -f "$HEARTBEAT_FILE"
    python main.py &
    echo $! > /tmp/python_process.pid
    sleep 5
}

is_process_running() {
    [ ! -f "/tmp/python_process.pid" ] && return 1
    local pid=$(cat /tmp/python_process.pid 2>/dev/null)
    [ -z "$pid" ] && return 1
    kill -0 "$pid" 2>/dev/null || return 1
    return 0
}

stop_process() {
    [ -f "/tmp/python_process.pid" ] && {
        local pid=$(cat /tmp/python_process.pid 2>/dev/null)
        [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null && sleep 3
        [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
    }
    rm -f /tmp/python_process.pid "$HEARTBEAT_FILE"
}

trap 'log "👋 Deteniendo..."; stop_process; exit 0' SIGTERM SIGINT

start_process

while true; do
    sleep "$CHECK_INTERVAL"
    if ! is_process_running; then
        log "⚠️  Proceso caído, reiniciando..."
        start_process
    elif ! check_heartbeat; then
        log "⚠️  Heartbeat timeout, reiniciando..."
        stop_process
        start_process
    fi
done

