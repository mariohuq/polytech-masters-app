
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
| UI (админка контуров, Vite HMR) | http://localhost:5173 |
| API / Swagger | http://localhost:8765/docs |
| Grafana | http://localhost:3000 |
| SQLite Web | http://localhost:8080 |

Mock-стрим (WebSocket для Grafana):

```
ws://host.docker.internal:8765/api/ws/mock/sensors?seed=42&sensor_names=T1,P1&step_sigma=0.8&spike_prob=0.02&spike_scale=8&plateau_prob=0.01&plateau_len=20&sleep_ms=200
```

В Docker исходники `frontend/` смонтированы в контейнер `ui` — правки в React/TS подхватываются без пересборки образа.

Продакшен-сборка UI (nginx): `docker build -f Dockerfile.ui -t polytech-ui .`

Локально без Docker: `uv run uvicorn ...` + `cd frontend && npm run dev` (см. `frontend/README.md`).

Run tests

```
uv run pytest -v --asyncio-mode=auto
```

Концептуальная [схема](schema.drawio.svg)