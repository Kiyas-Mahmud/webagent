#!/usr/bin/env bash
# Read-only host inventory. Run in the intended browser-host terminal.
# Optional first argument: existing browser-environment Python executable.
set -u
uname -m
df -h / /var/lib/docker 2>/dev/null
free -h
id
docker version --format '{{.Server.Version}} {{.Server.Arch}}'
docker ps -a --format '{{.Names}} {{.Image}} {{.Status}}'
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}'
"${1:-python3}" - <<'PY'
import sys,importlib.metadata as m
print('Python:',sys.version.split()[0])
for package in ['browsergym-core','browsergym-webarena','gymnasium','libwebarena','playwright']:
    try: print(package,m.version(package))
    except m.PackageNotFoundError: print(package,'NOT INSTALLED')
PY
