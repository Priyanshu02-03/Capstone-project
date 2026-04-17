FROM python:3.12-slim

WORKDIR /app

# System deps: gcc, libpq, ODBC driver for Azure SQL (Debian 12 / Bookworm)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ curl apt-transport-https gnupg2 ca-certificates \
    libpq-dev unixodbc-dev \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc \
       | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
       > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql18 \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages first (cached layer — only rebuilds if requirements.txt changes)
COPY requirements.txt .
# Install CPU-only torch first to prevent sentence-transformers pulling 2GB CUDA packages
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY app/       app/
COPY data/      data/
COPY run.py     run.py
COPY frontend.py frontend.py

# FAISS index is persisted via a Docker volume — just create the folder
RUN mkdir -p faiss_store

EXPOSE 8000

ENV PYTHONUTF8=1

CMD ["python", "run.py"]
