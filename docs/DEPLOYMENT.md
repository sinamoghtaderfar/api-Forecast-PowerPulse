# Deployment recommendation

Status: **recommendation only.** Nothing here is deployed, and the snippets below have not been
built or run (no container runtime was available when this was written). Build and test them in CI
before relying on them.

## Gaps found (both repositories)

| Area | Current state | Risk |
|---|---|---|
| Packaging | No Dockerfile, no Compose file; `python run.py` (one uvicorn process) | Environment drift; manual setup |
| Startup | Models train and calibrate at first start (~20 s) and write pickles to `app/models/` | Slow cold start; writable app directory; pickles must only come from this service |
| Health | `/health/live` and `/health/ready` exist (ready = 503 until all models load) | Not wired to any orchestrator yet |
| Edge | No reverse proxy, TLS, security headers or rate limiting; FastAPI `/docs` is public | Abuse of CPU-bound endpoints (`years_ahead` up to 50); missing browser hardening |
| CI | Lint, tests, build and `npm audit`; backend black/pylint/pytest; e2e added in the frontend | No image build, no Python dependency audit, actions pinned to tags not SHAs |
| CD | None | — |

## Architecture (minimal)

```
             HTTPS
Internet ──────────► web (nginx, unprivileged, :8080)
                      ├─ /                       → static frontend (dist/), SPA fallback to index.html
                      └─ /forecast/*, /history,  → api:8000  (internal network only)
                         /health*
                                                  api (FastAPI/uvicorn, non-root, read-only FS,
                                                       models pre-trained into the image)
```

* **One origin** for the app and the API: the frontend is built with `VITE_API_BASE_URL` empty, so
  no CORS is needed and `POWERPULSE_CORS_ORIGINS` can stay at its local default.
* **Two containers.** TLS is terminated in front of `web` (the hosting platform's load balancer, or
  Caddy/Traefik on a single VM). No database, queue or cache is needed: forecasts are deterministic
  and cached in memory per horizon.
* Only `web` publishes a port; `api` is reachable only on the Compose network.

## Backend image (sketch)

```dockerfile
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    POWERPULSE_HOST=0.0.0.0 POWERPULSE_PORT=8000 POWERPULSE_MODELS_DIR=/app/models
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY run.py .
# Train and calibrate at build time: the artifacts (pickles) then come from
# this image only, and containers start in seconds with a read-only FS.
RUN python -c "from app.main import load_models; load_models()" \
 && useradd --system --uid 10001 api
USER api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health/ready').status != 200)"
CMD ["python", "run.py"]
```

Notes: verify in CI that all four models load in the image (`/health/ready` returns 200; the
frontend e2e job already asserts this with `E2E_REQUIRE_ALL_MODELS=1`). If XGBoost cannot find an
OpenMP runtime on the slim image, install `libgomp1`; thanks to the lazy import the API would
otherwise start with XGBoost reported unavailable and readiness at 503, not crash.

## Frontend image and reverse proxy (sketch)

```dockerfile
FROM node:24-alpine AS build
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /src/dist /usr/share/nginx/html
```

```nginx
limit_req_zone $binary_remote_addr zone=api:10m rate=5r/s;

server {
  listen 8080;
  root /usr/share/nginx/html;
  server_tokens off;

  add_header Content-Security-Policy "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'" always;
  add_header X-Content-Type-Options nosniff always;
  add_header Referrer-Policy strict-origin-when-cross-origin always;
  add_header Permissions-Policy "camera=(), microphone=(), geolocation=()" always;

  # API paths only: "/forecast" itself is a frontend route.
  location ~ ^/(forecast/|history$|health) {
    limit_req zone=api burst=20 nodelay;
    proxy_pass http://api:8000;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_read_timeout 60s;
  }
  location /assets/ { add_header Cache-Control "public, max-age=31536000, immutable"; }
  location / { try_files $uri /index.html; }
}
```

`'unsafe-inline'` for styles is required by MUI/Emotion's runtime style injection; scripts stay
`'self'` only. Optionally block `/docs`, `/redoc` and `/openapi.json` at the proxy.

## Compose (sketch)

```yaml
services:
  api:
    build: ../api-Forecast-PowerPulse
    environment:
      POWERPULSE_LOG_LEVEL: info
    read_only: true
    tmpfs: [/tmp]
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    restart: unless-stopped
    # Health check comes from the image (HEALTHCHECK -> /health/ready).
  web:
    build: .
    ports: ["8080:8080"]
    depends_on:
      api: { condition: service_healthy }
    read_only: true
    tmpfs: [/tmp, /var/cache/nginx]
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    restart: unless-stopped
```

## Configuration

| Variable | Where | Production value |
|---|---|---|
| `POWERPULSE_HOST` / `POWERPULSE_PORT` | api | `0.0.0.0` / `8000` (container-internal) |
| `POWERPULSE_MODELS_DIR` | api | `/app/models` (baked into the image) |
| `POWERPULSE_CORS_ORIGINS` | api | not needed with one origin |
| `POWERPULSE_LOG_LEVEL` | api | `info` |
| `POWERPULSE_RELOAD` | api | never set in production |
| `VITE_API_BASE_URL` | web, build time | empty (same origin) |

No secrets are required.

## CI/CD

1. Keep the existing checks (they gate everything): frontend lint/test/build/`npm audit`, backend
   black/pylint/pytest, and the frontend end-to-end workflow against the real API.
2. Add: `pip-audit -r requirements.txt` to backend CI; `docker build` of both images on pull
   requests; optionally an image scan (e.g. Trivy) failing on high/critical findings.
3. On a version tag: build, tag with the git SHA and version, push to GHCR (`packages: write` only in
   that job).
4. Deploy through a GitHub *environment* with required reviewers (manual approval), then smoke-test
   `/health/ready` and `/history` after the rollout; roll back by redeploying the previous tag.
5. Pin third-party actions to commit SHAs and keep `persist-credentials: false` on checkouts.
