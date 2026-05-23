
def grafana_dashboard_stub(title: str, alerts_ws_url: str) -> str:
    import json

    dashboard = {
        "title": f"Polytech — {title}",
        "uid": None,
        "panels": [
            {
                "type": "text",
                "title": "Alerts WebSocket",
                "gridPos": {"h": 4, "w": 24, "x": 0, "y": 0},
                "options": {
                    "content": f"Подключите WebSocket datasource к:\n\n`{alerts_ws_url}`\n\n(заглушка)",
                },
            }
        ],
        "schemaVersion": 39,
        "version": 1,
    }
    return json.dumps(dashboard, ensure_ascii=False, indent=2)
