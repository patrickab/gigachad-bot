# Remote inference

- Point the backend at remote LLM/OCR services through environment variables.
- Use private SSH tunnels for remote inference without application changes.
- Keep Brave web-search calls server-side.
- Follow [deployment](deployment.md) for production identity and service setup.

## Configuration

| Variable | Default | Contract |
| --- | --- | --- |
| `MINERU_SERVER_URL` | unset | OCR endpoint. Unset parses locally, one MinerU process per PDF. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama inference endpoint |
| `BRAVE_API_KEY` | unset | Backend-only web-search credential in `~/.secrets` |
| `GIGACHAD_CORS_ORIGINS` | `*` in development | Exact allowed browser origins. Production rejects `*` and empty lists. |
| `GIGACHAD_BASE_DIR` | `~/Nextcloud/linux` | PDF/MinerU mirror root, expanded to `REMOTE_ROOT` by `src/config.py`. PostgreSQL remains authoritative for histories, uploads, and prompts. |

- Override `GIGACHAD_BASE_DIR` only for development, never production artifacts.
- Retain the shared default Documents mirror in production.

## MinerU OCR

### Start the server

- Use this checkout or an environment with the same MinerU version, client and server speak one protocol version:

```bash
uv run --locked --project src/heavy_jobs mineru-kit api-server --host 127.0.0.1 --port 8003
```

### Connect the client

```bash
ssh -N -L 8003:127.0.0.1:8003 your-server &
MINERU_SERVER_URL=http://127.0.0.1:8003 ./run.sh
```

| Concern | Contract |
| --- | --- |
| HTTP protocol | Upload PDF, poll task, download result ZIP |
| Access | MinerU has no authentication. Bind loopback, use SSH/private VPN, never public ingress. |
| Quality tier | The app asks for the tier in `src/lib/content/mineru.py`. A server started with a lower `--tier` refuses the parse. |

## Ollama

- Tunnel to the remote server's loopback listener, then launch the client:

```bash
ssh -N -L 11434:127.0.0.1:11434 your-server &
OLLAMA_BASE_URL=http://127.0.0.1:11434 ./run.sh
```

## Web build

- `npm run build` writes a static export to `src/frontend/out/`; see `.docs/deployment.md` section 3 for serving it.
