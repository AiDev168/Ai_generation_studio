# Historical snapshot provenance

Branch: `archive/backup-v1.2`

The `app/server.py`, `app/worker.py`, and `app/index.html` files are copied byte-for-byte from `/home/taha/backups/v1.2-20261217-122430/`.

SHA-256:
- `app/server.py`: `122acfafad46a6e62b06a4d7f5ef7a49bb303717ca475a482683e7c27f4d11bf`
- `app/worker.py`: `ce8b38daa2fb674f859b0f2d9077746a6331f2226197900d97f513239f66d6f1`
- `app/index.html`: `cde9aa401b17df1492a7a7017deb7e22b2083937542821cd313b03e74f0f5cf7`

This directory is named `v1.2` in the supplied backup. The embedded panel label says `v1.1`, and the HTTP handler identifies itself as `AIStudio/1.0`; those labels are preserved exactly. This branch is a three-file historical snapshot, not a fully verified whole-project release tree. Other repository files are inherited from the published baseline because the backup did not include them.
