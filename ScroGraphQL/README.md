# ScroGraphQL - SpectralContinuumResidualOperator on AWS Lambda

Deploys the SCRO GraphQL service to AWS Lambda behind an API Gateway REST API at
**https://scro.betaprecision.com**.

## Endpoints

| Method | Path          | Purpose                                                    |
|--------|---------------|------------------------------------------------------------|
| GET    | `/health`     | Liveness probe; reports domain, token TTL, and rate limits |
| POST   | `/auth/token` | Exchange an API key (or client id/secret) for a 1h token   |
| POST   | `/graphql`    | Strawberry GraphQL execution (Bearer token required)       |
| GET    | `/`           | Service descriptor                                         |

## Authentication

Every `/graphql` request must send `Authorization: Bearer <token>`. Tokens are
HS256, signed with `SCRO_TOKEN_SECRET`, and live exactly 3600 seconds
(`TOKEN_TTL_SECONDS`). Mint one with:

```bash
curl -s -X POST https://scro.betaprecision.com/auth/token \
  -H "Content-Type: application/json" -d '{"api_key":"YOUR_KEY"}'
```

## Rate limiting (two layers)

1. **API Gateway** - a token bucket shared by every Lambda container:
   `burstLimit: 100`, `rateLimit: 3.34` (~100 requests / 30s).
2. **Application** (`app.py` -> `SlidingWindowItemLimiter`) - a per-container
   30-second sliding window capping **100 items** per subject/IP. Items are
   counted after parsing the GraphQL document, so both batched HTTP arrays and
   aliased root operations count individually. A single POST stuffing 500
   aliases is rejected with `429` rather than bypassing the cap.

Exceeding either layer returns `429` with `Retry-After` and
`X-RateLimit-{Limit,Window,Remaining}` headers. Because layer 2 is in-memory,
counts are per-container; swap the deque for DynamoDB atomic counters if strict
cross-container accounting is ever required.

## Environment variables

| Variable                     | Default                      | Meaning                             |
|------------------------------|------------------------------|-------------------------------------|
| `SCRO_LIB`                   | `/var/task/libscro.so`       | Native SCRO library path            |
| `SCRO_DOMAIN`                | `https://scro.betaprecision.com` | Canonical domain (token `iss`)  |
| `SCRO_ALLOWED_ORIGINS`       | same as `SCRO_DOMAIN`        | Comma-separated CORS allowlist      |
| `SCRO_RATE_LIMIT_MAX_ITEMS`  | `100`                        | Items per window                    |
| `SCRO_RATE_LIMIT_WINDOW_SEC` | `30`                         | Window length in seconds            |
| `SCRO_API_KEY`               | SSM `/scro/api_key`          | Server API key                      |
| `SCRO_TOKEN_SECRET`          | SSM `/scro/token_secret`     | HS256 signing secret                |

## Native library

Lambda runs Linux **aarch64**, so the macOS `libscro.dylib` in the repo cannot be
loaded. Build the Linux artifact before deploying:

```bash
rustup target add aarch64-unknown-linux-gnu
brew install messense/macos-cross-toolchains/aarch64-unknown-linux-gnu
./build_libscro_linux.sh /path/to/scro.rs     # writes ./libscro.so
```

The Rust engine source is **not vendored here**, so the source path is required.
The script fails if the result is not a Linux aarch64 ELF, so a missing cross
target cannot go unnoticed.

`package.patterns` ships only that `.so` (plus `app.py`, `scro_harness.py`, and
the three `server/` modules) and excludes `docs/`, `tests/`,
`scro_validation/`, `baselines/`, and `*.dylib`.

`libscro.so` is **git-ignored**: it is a build artifact, and a copy produced on a
macOS workstation is a Mach-O binary that fails at cold start on Lambda. Run the
build script after cloning. The script refuses to leave a non-ELF file in place,
and `serverless package` warns if the artifact is missing.

## Local development

`app.py` puts whichever root owns `server/` on `sys.path`, so the same checkout
serves both the repo layout (`../server`) and the flattened Lambda bundle
(`./server`).

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:8000
# or under the Serverless WSGI emulator:
serverless wsgi serve
```

## Prerequisites

- [Python](https://www.python.org/) **3.13** matching `provider.runtime`. The
  `serverless-python-requirements` plugin invokes it to install the Linux aarch64
  wheels in `requirements.txt`. If `python3` on your `PATH` is not 3.13, pin the
  interpreter in `custom.pythonRequirements.pythonBin`, for example:

  ```yaml
  custom:
    pythonRequirements:
      pythonBin: /Users/you/.pyenv/versions/3.13.18/bin/python3.13
  ```

- [Node.js](https://nodejs.org/), for the Serverless Framework CLI and the
  `serverless-wsgi` plugin. See [Getting started](https://www.serverless.com/framework/docs/getting-started).
- An AWS account with credentials configured. See [AWS credentials](https://www.serverless.com/framework/docs/providers/aws/guide/credentials).
- A Serverless account, or a license key in `SERVERLESS_LICENSE_KEY`.

### Required AWS resources (create these before the first deploy)

| Resource | Detail |
| --- | --- |
| ACM certificate | `*.betaprecision.com` (SANs `*.betaprecision.com`, `betaprecision.com`), **ISSUED in `ap-southeast-1`** — valid to 2027-04-24. |
| Route 53 hosted zone | `betaprecision.com` = `Z04932321X2MORIYBPJKP` (public). |
| SSM parameter | `/scro/api_key` |
| SSM parameter | `/scro/token_secret` (>32 bytes) |

> **Region pin.** `provider.region` is `ap-southeast-1` on purpose. A wildcard
> certificate with the same name exists in `us-east-1` but is **EXPIRED**, and a
> `regional` endpoint resolves its certificate in the deploy region. Do not
> deploy to `us-east-1` without replacing that certificate first.

> **`libscro.so`.** `ScroGraphQL/` ships its own copy of `scro_harness.py`, the
> `server/` package and the native library. The committed `libscro.so` **must be
> a Linux aarch64 build**; a macOS `Mach-O` file will load-fail on Lambda. Build
> it with `./build_libscro_linux.sh` (see [Native library](#native-library)).

## Deploy

Install the plugin and deploy from this directory:

```bash
npm install
serverless deploy
```

`provider.region` is `ap-southeast-1`, so no `--region` is needed. Expect:

```text
Deploying "ScroGraphQL" to stage "dev" (ap-southeast-1)
✔ Service deployed to stack ScroGraphQL-dev
endpoints:
  ANY - https://<api-id>.execute-api.ap-southeast-1.amazonaws.com/dev/
  ANY - https://scro.betaprecision.com/
```

### Why `serverless package` shows no domain resources

Custom domains are an **imperative plugin hook** in Serverless v4, not
CloudFormation resources. The framework creates or attaches the
`AWS::ApiGateway::DomainName`, base-path mapping and Route 53 record during
`deploy` (in `before:deploy:deploy` / `after:deploy:deploy`). An empty domain
section in the packaged template is expected — the domain is not missing.

To provision the domain ahead of a deploy, run `serverless create_domain`. It is
idempotent: if `scro.betaprecision.com` already exists it is reused.

## Try it

**1. Liveness**

```bash
curl https://scro.betaprecision.com/health
```

```json
{"status":"ok","domain":"https://scro.betaprecision.com","auth_ttl_seconds":3600,
 "rate_limit":{"max_items":100,"window_seconds":30}}
```

**2. Mint a 1-hour Bearer token**

```bash
TOKEN=$(curl -s -X POST https://scro.betaprecision.com/auth/token \
  -H "Content-Type: application/json" \
  -d '{"api_key":"YOUR_KEY"}' | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
```

**3. Query GraphQL**

```bash
curl -s -X POST https://scro.betaprecision.com/graphql \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"{ abiInfo { abiVersion } }"}'
```

```json
{"data":{"abiInfo":{"abiVersion":1}}}
```

Unknown paths return status 404 with `{"error":"Not found!"}`.

## How it works

`serverless.yml` sends the root path and every other path to the `api` function, and points the `serverless-wsgi` plugin at the Flask application:

```yaml
custom:
  wsgi:
    app: app.app
    packRequirements: false
  pythonRequirements: {}

functions:
  api:
    handler: wsgi_handler.handler
    events:
      - http:
          path: /
          method: ANY
      - http:
          path: /{proxy+}
          method: ANY

plugins:
  - serverless-wsgi
```

[`serverless-wsgi`](https://github.com/logandk/serverless-wsgi) adds `wsgi_handler.handler`, which turns each Lambda event into a WSGI request for the application named in `custom.wsgi.app`. The Framework's built-in [Python requirements packaging](https://www.serverless.com/framework/docs/providers/aws/guide/python), turned on by `custom.pythonRequirements`, bundles the dependencies in `requirements.txt`. `packRequirements: false` leaves that work to the Framework instead of the plugin.

`app.py` is a Flask WSGI application that exposes the Strawberry schema from
`server/scro_graphql_server.py`:

| Route | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Service descriptor |
| `/health` | GET | Liveness probe |
| `/auth/token` | POST | Exchange `api_key` (or `client_id`/`client_secret`) for a 1-hour HS256 Bearer token |
| `/graphql` | POST | GraphQL endpoint; requires `Authorization: Bearer <token>` |

The `SlidingWindowItemLimiter` in `app.py` counts **GraphQL items**, not HTTP
requests: it parses each query and charges one unit per root operation alias,
summing across batched payloads, so a client cannot bypass the 100-item budget by
sending 500 aliases in a single POST. The API Gateway usage plan caps the whole
fleet; this limiter caps each container.

The API is public apart from the Bearer-token requirement on `/graphql`. Rotate
`SCRO_API_KEY` and `SCRO_TOKEN_SECRET` in SSM to invalidate issued tokens.

### Run it locally

`serverless-wsgi` can serve the application on your machine. Install `werkzeug` and the requirements first, preferably in a virtual environment:

```bash
pip install werkzeug
pip install -r requirements.txt
serverless wsgi serve
```

The plugin's [GitHub repository](https://github.com/logandk/serverless-wsgi) describes its other local commands.

## Cost

While deployed, Lambda bills each request and its compute time, and API Gateway
bills each request. Idle services incur no request charges, but the function's
logs stay in CloudWatch Logs, which bills for stored data. See
[Lambda pricing](https://aws.amazon.com/lambda/pricing/),
[API Gateway pricing](https://aws.amazon.com/api-gateway/pricing/) and
[CloudWatch pricing](https://aws.amazon.com/cloudwatch/pricing/).

## Cleanup

```bash
serverless remove
```

This removes the function, the API, the log group, the Route 53 record and the
custom domain. The ACM certificate and the SSM parameters are account-level
resources and are **not** deleted.
