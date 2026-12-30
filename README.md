# AI Generation Studio

Generation Studio is a Python HTTPS control plane and browser panel for HiDream image and Kandinsky video jobs. The API/server version is 1.5. The visible Studio panel build is 1.3; these are separate version numbers.

## Source layout

- `app/server.py` — HTTPS server, authentication boundary, API routes and job coordination.
- `app/worker.py` — isolated model worker process.
- `app/attestation.py` — runtime/model attestation helpers.
- `app/index.html` — same-origin browser panel.
- `configs/kandinsky-lite-native.yaml` — Studio's Kandinsky runtime configuration template.
- `tests/test_api_v13_contract.py` — API and worker contract tests, including HTTP integration coverage.

## Configuration

Create a local `config.json` from `config.example.json`, set a real PBKDF2-SHA256 password hash, and point `tls_cert` and `tls_key` to locally provisioned TLS material. Keep `config.json`, private keys, databases, logs, uploads and model files outside Git.

The source trusts requests whose direct TCP peer is loopback, a private or link-local address, or in the Tailscale CGNAT range `100.64.0.0/10`. Public-source requests require the configured HTTP Basic credentials. This policy is applied before route dispatch; `/health` remains public. Do not put this service behind an untrusted forwarding proxy because forwarded client-IP headers are not used for authorization.

The server reads `STUDIO_ROOT` and `STUDIO_CONFIG` when set. By default, the service root is `/srv/ai/generation/studio_panel`, with `config.json` at that root.

## Tests

Run the Studio contract suite with:

```bash
python3 -m unittest -v tests/test_api_v13_contract.py
```

The suite uses temporary databases and HTTP test servers. It does not submit a model-generation job.

## Deployment boundary

This repository contains source only. Syncing it does not install dependencies, configure secrets or certificates, start or restart a service, load a model, or submit a GPU job.
