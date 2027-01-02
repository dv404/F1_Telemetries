FROM ghcr.io/astral-sh/uv:0.12.9 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
COPY backend ./backend
COPY frontend ./frontend
COPY --chmod=u=rwX,go=rX data ./data
RUN uv sync --frozen --no-dev && mkdir /app/.runtime && chown 10001:10001 /app/.runtime
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=4s --start-period=15s CMD ["/app/.venv/bin/python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8765/health', timeout=3)"]
CMD ["/app/.venv/bin/f1-desk","serve","--container"]
