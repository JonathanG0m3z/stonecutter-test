FROM python:3.14-slim

# uv para instalar dependencias rápido
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Usuario no-root (requisito de Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /app

# Dependencias primero (capa cacheable)
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Resto del código
COPY --chown=user . .

EXPOSE 7860
CMD ["./start.sh"]
