FROM node:20-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NODE_ENV=production

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY python_ai/requirements.txt ./python_ai/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/python -m pip install -r python_ai/requirements.txt

COPY . .

RUN npm run build

ENV PATH="/opt/venv/bin:${PATH}" \
    HOST=0.0.0.0 \
    PYTHON_AI_URL=http://127.0.0.1:8000

EXPOSE 3000

CMD ["bash", "scripts/start-render.sh"]
