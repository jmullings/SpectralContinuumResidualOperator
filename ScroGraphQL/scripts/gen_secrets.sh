#!/usr/bin/env bash
# Generates serverless.env.yml with a fresh API key and HS256 token secret.
# The output file is git-ignored; never commit it.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f serverless.env.yml && "${1:-}" != "--force" ]]; then
  echo "serverless.env.yml already exists; pass --force to overwrite" >&2
  exit 1
fi

python3 - <<'PY' > serverless.env.yml
import secrets
print("# Local-only secrets consumed by serverless.yml via ${file(./serverless.env.yml)}.")
print("# This file is git-ignored. Regenerate with: scripts/gen_secrets.sh --force")
print("SCRO_API_KEY: " + secrets.token_urlsafe(32))
print("SCRO_TOKEN_SECRET: " + secrets.token_urlsafe(48))
PY
chmod 600 serverless.env.yml
echo "wrote serverless.env.yml"
