# Local Docker design

Run EchoTrace with `docker compose up -d --build` on one computer. A multi-stage image builds React with Node 22, installs the Python package, and serves the compiled page and API from one Uvicorn process. Compose publishes port 8765 only on host loopback and bind-mounts `./data` at `/app/data` so the SQLite database, Skill files, and settings survive rebuilds. Build context excludes private data and local artifacts.

The app keeps its existing localhost browser and Origin checks. Container networking requires Uvicorn to listen on all container interfaces. QCE stays outside the container. Docker mode permits only `host.docker.internal` as an additional QCE hostname; the user must make QCE reachable on the host gateway if its loopback-only listener is inaccessible. This does not change local-file import or imply live QCE validation.

Alternative considered: separate front-end proxy and API containers. The existing FastAPI static serving makes that extra process unnecessary for this single-user setup. Another alternative, Linux host networking, is less portable to Docker Desktop.
