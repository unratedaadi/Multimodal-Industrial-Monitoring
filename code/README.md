# Code workspace

Python 3.11 source, API, UI, scripts, tests, dependency lock, and configuration live here. The corresponding reports and local artifacts are under [`../research/`](../research/).

```sh
uv sync --locked --group rgb --group dev
uv run --locked --group dev pytest -q
npm --prefix frontend ci
npm --prefix frontend run build
```

Run commands from this folder. Dataset and model paths in benchmark commands start with `../research/`; see the repository [README](../README.md).
