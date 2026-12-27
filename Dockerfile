FROM python:3.12-slim-bookworm
ARG APP_UID=1000
ARG RUNTIME=cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 BOYAU_DATA=/data BOYAU_MODELS=/models BOYAU_HOST=0.0.0.0
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg util-linux libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid "$APP_UID" boyau \
    && install -d -o boyau -g boyau -m 0700 /data
WORKDIR /app
COPY pyproject.toml ./
COPY boyau/ boyau/
RUN pip install --no-cache-dir ".[server,${RUNTIME}]"
COPY web/ web/
USER boyau
EXPOSE 8300
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8300/health', timeout=3)"]
CMD ["python", "-m", "boyau.server"]
