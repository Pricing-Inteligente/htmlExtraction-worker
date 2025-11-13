FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

# Instalar PyTorch (nightly CUDA 13) primero para evitar compilaciones
#RUN pip install --no-cache-dir --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130
# Si no necesitas CUDA, usa la siguiente línea en su lugar:
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Dar permisos de ejecución al watchdog
RUN chmod +x watchdog.sh

# Usar el watchdog como entrypoint
ENTRYPOINT ["./watchdog.sh"]
