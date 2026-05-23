
# Init project

```
# Install uv if you haven't (macOS/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Setup and install deps
uv sync
```

# Run API

```
uv run uvicorn api.app:app --host 127.0.0.1 --port 8765
```

See API docs <http://localhost:8765/docs>

# Docker (API + UI + Grafana + SQLite UI)

Запустить Docker Desktop, затем из корня репозитория:

```shell
docker compose up --build
```

| Сервис | URL |
|--------|-----|
| UI (админка контуров) | http://localhost:5173 |
| API / Swagger | http://localhost:8765/docs |
| Grafana | http://localhost:3000 |
| SQLite Web | http://localhost:8080 |

Mock-стрим (WebSocket для Grafana):

```
ws://host.docker.internal:8765/mock/ws/stream?seed=42
```

Локально без Docker: `uv run uvicorn ...` + `cd frontend && npm run dev` (см. `frontend/README.md`).

Run tests

```
uv run pytest -v --asyncio-mode=auto
```

Концептуальная [схема](schema.drawio.svg)