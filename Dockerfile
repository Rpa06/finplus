FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config/ config/
COPY jobs/ jobs/
COPY modelo/ modelo/
COPY app/ app/
COPY tests/ tests/

RUN mkdir -p artifacts/gold artifacts/serving

EXPOSE 8000

CMD ["python", "app/server.py"]
