# ==========================================
# STAGE 1: Builder - Instalar dependencias
# ==========================================
# Usamos una imagen base ligera de Python 3.12 (tu versión actual)
# python:3.12-slim es ~150MB vs python:3.12 que es ~1GB
FROM python:3.12-slim AS builder

# Metadatos del proyecto
LABEL maintainer="barri@example.com"
LABEL description="Proyecto Machine Learning Airbnb Seattle con Kedro"
LABEL version="1.0"

# Establecer variables de entorno para optimizar Python en contenedor
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Crear directorio de trabajo
WORKDIR /app

# ==========================================
# LAYER 1: Instalar dependencias del sistema
# ==========================================
# Instalar solo las dependencias necesarias para compilar paquetes Python
# git: Para DVC y control de versiones
# build-essential: Para compilar extensiones C de algunos paquetes
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# LAYER 2: Instalar dependencias de Python
# ==========================================
# Copiar solo requirements.txt primero para aprovechar el layer caching de Docker
# Si requirements.txt no cambia, Docker reutiliza esta capa
COPY requirements.txt .

# Actualizar pip y setuptools a las últimas versiones
RUN pip install --upgrade pip setuptools wheel

# Instalar todas las dependencias del proyecto
# --no-cache-dir: No guardar cache de pip (reduce tamaño de imagen)
RUN pip install --no-cache-dir -r requirements.txt


# ==========================================
# STAGE 2: Runtime - Imagen final optimizada
# ==========================================
FROM python:3.12-slim AS runtime

# Variables de entorno para producción
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    KEDRO_ENV=base

# Crear usuario no-root para seguridad (buena práctica)
RUN useradd -m -u 1000 kedro && \
    mkdir -p /app && \
    chown -R kedro:kedro /app

# Establecer directorio de trabajo
WORKDIR /app

# Copiar dependencias instaladas desde el stage builder
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# ==========================================
# LAYER 3: Copiar código del proyecto
# ==========================================
# Copiar configuración del proyecto primero
COPY --chown=kedro:kedro pyproject.toml .
COPY --chown=kedro:kedro README.md .

# Copiar directorios esenciales
COPY --chown=kedro:kedro conf/ conf/
COPY --chown=kedro:kedro src/ src/
COPY --chown=kedro:kedro data/ data/

# Copiar archivos de DVC y Airflow (si existen)
COPY --chown=kedro:kedro .dvc/ .dvc/
COPY --chown=kedro:kedro dags/ dags/
COPY --chown=kedro:kedro dvc.yaml .
COPY --chown=kedro:kedro .dvcignore .

# ==========================================
# LAYER 4: Instalar proyecto Kedro
# ==========================================
# Instalar el proyecto en modo editable para desarrollo
# Esto crea el entry point 'kedro' y registra el paquete
RUN pip install --no-cache-dir -e .

# Cambiar al usuario no-root
USER kedro

# ==========================================
# CONFIGURACIÓN DE PUERTOS
# ==========================================
# Puerto 4141: Kedro-Viz (visualización de pipelines)
# Puerto 8080: Airflow Webserver (si se usa en el contenedor)
EXPOSE 4141
EXPOSE 8080

# ==========================================
# HEALTHCHECK
# ==========================================
# Verificar que el contenedor está saludable cada 30 segundos
# Útil para orquestadores como Kubernetes o Docker Swarm
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import protectomachineev1; print('OK')" || exit 1

# ==========================================
# VOLÚMENES
# ==========================================
# Declarar volúmenes para datos persistentes
# Estos directorios pueden ser montados desde el host
VOLUME ["/app/data", "/app/logs"]

# ==========================================
# COMANDO POR DEFECTO
# ==========================================
# Ejecutar ambos pipelines: regresión y clasificación
# Esto se puede sobrescribir al ejecutar el contenedor
CMD ["kedro", "run", "--pipeline=all_classification"]

# ==========================================
# COMANDOS ALTERNATIVOS ÚTILES
# ==========================================
# Para ejecutar solo regresión:
# docker run <image> kedro run --pipeline=data_science

# Para ejecutar pipeline completo:
# docker run <image> kedro run --pipeline=full_pipeline

# Para iniciar Kedro-Viz:
# docker run -p 4141:4141 <image> kedro viz run --host=0.0.0.0 --port=4141 --no-browser

# Para ejecutar Jupyter Notebook:
# docker run -p 8888:8888 <image> kedro jupyter notebook --ip=0.0.0.0 --allow-root

# Para shell interactivo:
# docker run -it <image> bash

# Para ejecutar tests:
# docker run <image> pytest tests/
