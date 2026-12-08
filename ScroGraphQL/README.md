# ScroGraphQL

GraphQL API for **SpectralContinuumResidualOperator (SCRO)** — a numerical
relativity engine that evaluates discretised Einstein, ADM and matter field
equations on structured grids and returns their residuals.

- **Base URL:** `https://scro.betaprecision.com`
- **Transport:** HTTPS, GraphQL over `POST`
- **Auth:** HS256 Bearer token, 1 hour TTL
- **Response format:** JSON

This document is self-contained: it covers authentication, the request
contract, every query and mutation, the array encoding, error handling and
worked examples.

---

## Contents

1. [Quick start](#quick-start)
2. [Authentication](#authentication)
3. [Request contract](#request-contract)
4. [Rate limits & payload limits](#rate-limits--payload-limits)
5. [Array encoding](#array-encoding)
6. [Queries](#queries)
7. [Mutations: engine lifecycle](#mutations-engine-lifecycle)
8. [Mutations: operator calls](#mutations-operator-calls)
9. [Mutations: generic `callFlat`](#mutations-generic-callflat)
10. [Return types](#return-types)
11. [Error handling](#error-handling)
12. [Complete examples](#complete-examples)
13. [Operation reference](#operation-reference)

---

## Quick start

```bash
BASE=https://scro.betaprecision.com

# 1. Exchange your API key for a 1-hour token
TOKEN=$(curl -s -X POST "$BASE/auth/token" \
  -H 'Content-Type: application/json' \
  -d '{"api_key":"scro_live_..."}' \
  | jq -r .access_token)

# 2. Call the API
curl -s -X POST "$BASE/graphql" \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $TOKEN" \
  -d '{"query":"{ abiInfo { abiVersion expected } }"}'
# -> {"data":{"abiInfo":{"abiVersion":1,"expected":1}}}
```

`abiVersion == expected` confirms the server is running the native library the
API expects. If they differ, stop and contact support — numerical results are
not trustworthy across a mismatch.

---

## Authentication

`POST /auth/token` is the only unauthenticated endpoint. It accepts **either**
an API key or a client-credentials pair:

| Field          | Type   | Required            | Notes                                  |
|----------------|--------|---------------------|----------------------------------------|
| `api_key`      | String | yes                 | Primary credential                     |
| `client_id`    | String | only with `client_secret` | OAuth-style pair; **not enabled on this deployment** |
| `client_secret`| String | only with `client_id`     | Must be supplied with `client_id` |

The server *code* supports an OAuth-style `client_id`/`client_secret` pair, but
it is only active when the operator configures it. On
`scro.betaprecision.com` it is **not** enabled — use `api_key`. Every
rejection, whether the key is wrong or the pair is unknown, returns the same
`401 {"error":"invalid_client"}`; there is no signal distinguishing the cases.

```bash
curl -s -X POST "$BASE/auth/token" \
  -H 'Content-Type: application/json' \
  -d '{"api_key":"scro_live_..."}'
```

Response from `POST /auth/token` — note these keys are **snake_case**:

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9....",
  "token_type": "Bearer",
  "expires_in": 3600,
  "expires_at_utc": "2026-12-08T14:46:53Z",
  "issuer": "https://scro.betaprecision.com",
  "subject": "api_key_client"
}
```

Tokens are also mintable over GraphQL with:

```graphql
mutation {
  issueToken(apiKey: "your-api-key") {
    accessToken tokenType expiresIn expiresAtUtc issuer subject
  }
}
```

That returns the **same six values in camelCase**. Both routes validate
credentials identically; `/auth/token` is a convenience REST shim and is
rate-limited by the same bucket.

### Token rules

- Algorithm is pinned to **HS256**; `alg`, `typ`, `iss` and `exp` are all
  verified server-side. A token minted anywhere else is rejected.
- Lifetime is exactly **3600 s**. There is no refresh token — re-mint.
- Cache the token and reuse it. Minting on every request wastes your rate-limit
  budget and adds latency.

### Send the token

```
Authorization: Bearer <accessToken>
```

A **missing** header yields a GraphQL error inside a `200` response. A
**malformed, tampered or expired** header yields **HTTP 401** with
`WWW-Authenticate: Bearer error="invalid_token"`.

Credentials are read from process environment only. Never send them in a query
string, URL path, or log line.

---

## Request contract

All GraphQL traffic is `POST /graphql` with `Content-Type: application/json`.

**Single request:**

```json
{ "query": "query { abiInfo { abiVersion } }", "variables": { }, "operationName": "MyQuery" }
```

**Batch request** — a JSON array of up to **100** such objects:

```json
[
  { "query": "{ abiInfo { abiVersion } }" },
  { "query": "{ licenceStatus { expired } }" }
]
```

`variables` and `operationName` are both optional. Prefer `variables` over
string interpolation — it removes an entire class of escaping and injection
bugs when you are sending large numeric arrays.

### Other endpoints

| Method | Path          | Auth | Purpose                                          |
|--------|---------------|------|--------------------------------------------------|
| `GET`  | `/health`     | no   | Liveness; reports domain, TTL and rate limits     |
| `GET`  | `/`           | no   | Service descriptor                               |
| `POST` | `/auth/token` | no   | Mint a 1-hour token                              |
| `POST` | `/graphql`    | yes  | Query and mutation execution                     |

```bash
curl -s "$BASE/health"
# {"auth_ttl_seconds":3600,"domain":"https://scro.betaprecision.com",
#  "rate_limit":{"max_items":100,"window_seconds":30},"status":"ok"}
```

---

## Rate limits & payload limits

Two independent layers apply; whichever is hit first wins.

| Layer         | Limit                                                    |
|---------------|----------------------------------------------------------|
| API Gateway   | Burst 100, sustained ~100 requests / 30 s (shared fleet-wide) |
| Application   | **100 items per 30 s** per subject (per container)        |
| Payload size  | **8 MB** per HTTP request                                 |

An *item* is one root field. Aliases count individually, so a single POST
containing 500 aliased operations is rejected outright rather than slipping
past the cap.

Exceeding a limit returns **429** with:

```
Retry-After: <seconds>
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 0
```

`X-RateLimit-Limit` is the per-window item allowance and
`X-RateLimit-Remaining` the items left; both are emitted on every `/graphql`
response. The 30 s window length is reported by `/health` under
`rate_limit.window_seconds`.

A request body over 8 MB returns **413** with
`{"error":"payload_too_large", ...}`.

**Practical guidance**

- Batch deliberately. One request with 20 aliases costs 20 items but only one
  round trip.
- Back off on `429` using `Retry-After`; do not spin.
- Keep tensors small. A `512^3` float64 field is ~1 GiB and will be rejected
  for size long before it is computed. Do not exceed **4,000,000 elements**
  per array.

---

## Array encoding

Every field that represents a tensor accepts plain **nested JSON arrays**.
Shapes are inferred from nesting; scalars are `float64` by default.

```json
"GMunu": [[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]]
```

That is a rank-3 array of shape `[1,4,4]` — one `4x4` metric. Nesting order is
outermost-first, so `[t][i][j]`.

### Explicit encoding (optional)

For large arrays, or to override the dtype, pass an object instead:

```json
{
  "GMunu": {
    "dtype": "float64",
    "shape": [4, 4],
    "data": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  }
}
```

| Field       | Type            | Notes                                              |
|-------------|-----------------|----------------------------------------------------|
| `dtype`     | `"float64"` \| `"float32"` | Default `float64`. Other dtypes are rejected |
| `shape`     | `[int, ...]`    | Product must equal data length and be <= 4,000,000 |
| `data`      | nested array    | Row-major                                          |
| `data_b64`  | string          | Alternative to `data`; standard base64, strict     |

`data_b64` must decode to **exactly** `prod(shape) * itemsize` bytes. A
mismatch is rejected rather than silently reshaped.

### Per-axis spacing

`dx` is either a single float (isotropic) or an array of per-axis spacings:

```json
"dx": 0.1                      // same spacing on every axis
"dx": [0.02, 0.05, 0.05]       // dr, dtheta, dphi
```

Axis order always matches the tensor nesting order.

---

## Queries

### `abiInfo`

Native library identity and a checksum of its published symbols.

```graphql
query {
  abiInfo {
    abiVersion
    expected
    libraryPath
    symbols
  }
}
```

`abiVersion` must equal `expected`. Treat a mismatch as a hard failure.

### `licenceStatus`

```graphql
query { licenceStatus(today: "2026-12-08") { expired expiresUtc expiredMessage } }
```

| Field            | Type      | Notes                                       |
|------------------|-----------|---------------------------------------------|
| `expired`        | `Boolean!`| `true` blocks computation                   |
| `expiresUtc`     | `String!` | `YYYY-MM-DD`                                 |
| `expiredMessage` | `String!` | Human-readable text                         |

`today` is optional; omit it and the server uses its own clock. Useful for
pre-flight checks and for rendering licence state in a client UI.

### `operations`

The authoritative catalogue of `OP_` names accepted by `callFlat`.

```graphql
query {
  operations {
    name
    required
    optional
  }
}
```

`required` and `optional` list the parameter keys each operation reads. Call
this rather than hard-coding the list below — it is the live contract.

### `flatTemplate`

Returns every recognised parameter key with its default value. Use it to
discover exact key spellings (`g_munu`, `T_munu`, `dt_g`, ...) rather than
guessing.

```graphql
query { flatTemplate }
```

### `engineGridSpacing`

Resolve the effective spacing an engine would use for a given `dx`.

```graphql
query { engineGridSpacing(scheme: "StandardGridICRO", dx: 0.1) }
# -> 0.1
```

`scheme` and `dx` are required; `engineId` is optional and, when supplied,
takes precedence over `scheme`.

### `compareLatentStates`

Compare two operator latent states returned as `latentOperatorToken` by any
`ResidualRecordType`.

```graphql
query {
  compareLatentStates(
    tokenA: "latent_...",
    tokenB: "latent_...",
    engineId: "eng_..."
  ) {
    buresDistance
    uhlmannFidelity
    raw
  }
}
```

`buresDistance` is `0` for identical states; `uhlmannFidelity` is `1`.
Both tokens must come from the **same** `engineId`.

### `runSelfCheck`

Health-check an engine and get diagnostics in one call.

```graphql
query {
  runSelfCheck(scheme: "StandardGridICRO", dx: 0.1)
}
```

`scheme` and `dx` are required; `verbose` is optional (default `false`) and
adds per-check detail.

The return type is the `JSON` scalar, so **do not** add a subfield selection —
`runSelfCheck { ok }` is a validation error. Request the field bare and read
the object from the response:

```json
{
  "data": {
    "runSelfCheck": {
      "ok": true,
      "warnings_count": 0,
      "fd4_max_error": 3.09e-06,
      "max_trace_error": 0.0,
      "scheme": "StandardGridSCRO"
    }
  }
}
```

The keys above are the stable core; other diagnostics (`warnings`,
`registered_states`, `min_eigenvalue`, `max_self_bures_distance`, …) appear
alongside them.

Note that `scheme` in the reply echoes the engine's canonical internal name,
which may differ from the alias you requested — `StandardGridICRO` is
reported back as `StandardGridSCRO`.

---

## Mutations: engine lifecycle

Engines hold the grid, scheme and any registered latent states. Create one,
reuse it across calls, destroy it when finished.

### `createEngine`

```graphql
mutation {
  createEngine(
    scheme: "StandardGridICRO",
    dx: 0.1,
    targetDim: 9,
    registryMax: 64,
    emitSelfCheckWarnings: false
  ) {
    engineId
    scheme
    dx
  }
}
```

| Argument                | Type       | Required | Bounds / default            |
|-------------------------|------------|----------|-----------------------------|
| `scheme`                | `String!`  | yes      | See [schemes](#schemes)     |
| `dx`                    | `Float!`   | yes      | Grid spacing, `> 0`         |
| `targetDim`             | `Int!`     | yes      | `1 .. 64`                   |
| `registryMax`           | `Int!`     | yes      | `1 .. 4096`                 |
| `emitSelfCheckWarnings` | `Boolean!` | yes      | `false` recommended         |
| `engineId`              | `String`   | no       | Supply to name it yourself  |

All four of `scheme`, `dx`, `targetDim`, `registryMax` are required — there are
no server-side defaults. Omitting `engineId` returns a generated
`eng_<hex>` identifier.

**Engines are pooled per container.** The service keeps at most 32 alive and
evicts the oldest when that ceiling is reached. An evicted engine is destroyed
— a later call using its `engineId` fails. Reuse engines across a short
workload, then `destroyEngine`.

### `cloneEngine`

```graphql
mutation { cloneEngine(engineId: "eng_...") { engineId scheme dx } }
```

Copies configuration and registered latent states. Returns a **new** id.

### `destroyEngine`

```graphql
mutation { destroyEngine(engineId: "eng_...") }
# -> true
```

Idempotent. Always destroy engines you created — it frees pool capacity for
other callers.

---

## Mutations: operator calls

Each operator has a typed mutation. Arguments are **flat** — there is no
`input:` object wrapper.

```graphql
mutation {
  op11Curvature4dResidual(
    scheme: "StandardGridICRO",
    gMunu: $g,
    dx: 0.1,
    boundary: "periodic",
    method: "direct"
  ) {
    operatorId
    status
    maxAbsResidual
  }
}
```

### Metric layout for 4D operators

`op11Curvature4dResidual` takes a rank-5 metric whose **metric axes come
first**:

```
gMunu[a][b][x][y][z]      shape (4, 4, nx, ny, nz)
```

The trailing form `(nx, ny, nz, 4, 4)` is **rejected**:

```
OP_11 expects g_munu with shape (4, 4) + grid, got (6, 6, 6, 4, 4)
```

Build it with `np.broadcast_to` — note the metric indices are placed on the
*leading* axes, so `np.diag(...)` goes in as `[:, :, None, None, None]`:

```python
import numpy as np

n = 6
eta = np.diag([-1.0, 1.0, 1.0, 1.0])
g = np.broadcast_to(eta[:, :, None, None, None], (4, 4, n, n, n)).copy()
# g.shape == (4, 4, 6, 6, 6)  -> send g.tolist() as gMunu
```

> `np.tile(eta, (n, n, n, 1, 1))` is **wrong**: `tile` repeats the leading
> axes and yields a rank-7 array that the operator will not accept.

`op11` requires at least 5 grid points per axis when `boundary` is
`one_sided`.

### Scheme argument

Every operator mutation takes `scheme: String!`. If you also pass `engineId`,
the engine's scheme and spacing override `dx`/`scheme`. Passing `engineId` is
strongly preferred when you are issuing more than one call — it avoids
re-allocating grid state each time.

### `op01EinsteinField` .. `op11Curvature4dResidual`

| Mutation | Arguments (all typed `JSON!` unless noted) |
|---|---|
| `op01EinsteinField` | `GMunu`, `TMunu` |
| `op02TraceReversedRicci` | `RAlphabeta`, `TAlphabeta`, `gAlphabeta`, `TTrace` |
| `op03AdmHamiltonianConstraint` | `R3`, `KTrace`, `KContract`, `rhoAdm` |
| `op04AdmMomentumConstraint` | `divKI`, `gradKI`, `jAdmI` |
| `op05AdmKinematicEvolution` | `dtGammaIj`, `lieBetaGammaIj`, `alpha`, `KIj` |
| `op06AdmExtrinsicEvolution` | `dtKIj`, `lieBetaKIj`, `DCovIjAlpha`, `alpha`, `RIj`, `KSqIj`, `KTrace`, `KIj`, `SIj`, `gammaIj`, `STrace`, `rhoAdm` |
| `op07StressEnergyConservation` | `covDivTNu` |
| `op08Z4AuxiliaryConstraint` | `Z4Vector` |
| `op09MatterEulerLagrange` | `boxPhi`, `VPrimePhi` |
| `op10BoundaryLocalizedResidual` | `compactGate`, `innerResidual` |
| `op11Curvature4dResidual` | `gMunu`, `TMunu`*, `dx`*, `dtG`*, `dttG`*, `boundary`*(String), `method`*(String) |
| `op14CoupledAdmBlockUnion` | `resKinematicSym`, `resExtrinsicSym` |

`*` = optional. For `op11`, `boundary` is `periodic` or `one_sided`, and
`method` is `direct` or `chain_rule`. Omitting `TMunu` means vacuum.

### Field-evaluation helpers

These take fields directly and skip the operator-registry layer.

| Mutation | Arguments |
|---|---|
| `evaluateHamiltonianFromFields` | `gamma`, `K`, `rhoAdm`*, `dx`*, `engineId`*, `scheme!` |
| `evaluateMomentumFromFields` | `gamma`, `K`, `jAdm`*, `dx`*, `engineId`*, `scheme!` |
| `evaluateAdmSystemFromFields` | `gamma`, `K`, `alpha`, `rhoAdm`*, `dx`*, `engineId`*, `scheme!` |

There is no field-level Einstein-tensor helper. To evaluate `G_munu - 8π T_munu`
directly from a metric, use `op11Curvature4dResidual`.

```graphql
mutation {
  evaluateHamiltonianFromFields(
    scheme: "StandardGridICRO",
    gamma: [[[1,0,0],[0,1,0],[0,0,1]]],
    K: [[[0,0,0],[0,0,0],[0,0,0]]],
    dx: 0.1
  )
}
```

### `diffTool`

Spectral / finite-difference differentiation and comparison of two fields.

```graphql
mutation {
  diffTool(
    op: "compute_spatial_derivative",
    scheme: "StandardGridICRO",
    axis: 0,
    dx: 0.1,
    f: [[1.0, 2.0], [3.0, 4.0]]
  ) {
    op
    scheme
    dtype
    shape
    array
  }
}
```

| Argument        | Type      | Required | Notes                              |
|-----------------|-----------|----------|------------------------------------|
| `op`            | `String!` | yes      | Derivative/comparison op name      |
| `scheme`        | `String!` | yes      |                                    |
| `f`             | `JSON`    | no       | Primary field                      |
| `axis`          | `Int`     | no       | Axis to differentiate along        |
| `gamma`, `T`, `alpha` | `JSON` | no    | Additional fields for some ops     |
| `dx`            | `Float`   | no       | Spacing                            |
| `engineId`      | `String`  | no       | Overrides `scheme`/`dx`            |
| `arrayEncoding` | `String!` | no       | `"list"` (default) or `"b64"`      |

`shape` is returned as a list of integers; `array` holds the result in the
encoding you requested.

**`arrayEncoding` semantics.** Only `"b64"` changes the wire format — it
returns `{shape, dtype, data_b64}`. **Any other value falls back to nested
JSON**, so both `"list"` (the schema default) and `"json"` are accepted and
produce identical output. Passing `"json"` is safe and self-documenting; it is
not a distinct mode. Omit the argument entirely to get the `"list"` default.

---

## Mutations: generic `callFlat`

`callFlat` reaches the **60-operation** native flat API directly. Use it when
an operation has no typed mutation, or when you are scripting against the
registry.

```graphql
mutation {
  callFlat(
    op: "abi_version",
    engineId: "eng_...",
    scheme: "StandardGridICRO",
    arrayEncoding: "json"
  ) {
    ok
    op
    scheme
    engineId
    record { operatorId status maxAbsResidual }
    data
  }
}
```

| Argument        | Type      | Required | Notes                                    |
|-----------------|-----------|----------|------------------------------------------|
| `op`            | `String!` | yes      | Must be in the `operations` list          |
| `params`        | `JSON`    | no       | Operation arguments (see `flatTemplate`)  |
| `engineId`      | `String`  | no       |                                          |
| `scheme`        | `String`  | no       |                                          |
| `dx`            | `JSON`    | no       | Float or per-axis array                  |
| `arrayEncoding` | `String!` | no       | `"list"` (default) or `"b64"` (any other value ⇒ nested JSON) |

`record` is populated for `OP_` operators; `data` carries everything else
(ABI info, engine metadata, operation listings).

### Protected operations

The following are **rejected** on the public API and will not appear in
`operations`:

`main`, `run_self_test`, `build_validation_certificate`,
`verify_validation_certificate`, `discover_validation_suites`,
`run_blackbox_audit`

The parameters `harness_path`, `out_path`, `cert_path` and `engine` are
stripped from `params` before dispatch if supplied.

### Schemes

| Canonical scheme | Alias | Description |
|---|---|---|
| `StandardGridSCRO` | `StandardGridICRO` | Finite differences, 4th order — the default |
| `HighOrderFD6SCRO` | `HighOrderFD6ICRO` | Finite differences, 6th order |
| `FourierSpectralSCRO` | `FourierSpectralICRO` | Fourier spectral; periodic grids only |

Only the three canonical names are accepted; anything else fails with
`Unknown scheme '<x>'; expected one of ['FourierSpectralSCRO',
'HighOrderFD6SCRO', 'StandardGridSCRO']`. The `ICRO` aliases are accepted as
input for compatibility and are reported back in their canonical `SCRO` form.

---

## Return types

### `ResidualRecordType`

Returned by every `OP_` mutation and by `callFlat.record`.

| Field                 | Type       | Meaning                                                   |
|-----------------------|------------|-----------------------------------------------------------|
| `operatorId`          | `String!`  | e.g. `OP_11_CURVATURE_4D_RESIDUAL`                        |
| `sector`              | `String!`  | Physical sector (`geometry`, `adm`, `matter`, ...)        |
| `expression`          | `String!`  | Symbolic form that was discretised                        |
| `meanAbsResidual`     | `Float!`   | Mean absolute residual                                    |
| `rmsResidual`         | `Float!`   | Root-mean-square residual                                 |
| `maxAbsResidual`      | `Float!`   | Largest absolute residual — the usual convergence metric  |
| `units`               | `String!`  | Physical units of the residual                            |
| `status`              | `String!`  | See status values below                                   |
| `latentEntropyNats`   | `Float!`   | Entropy of the latent state, in nats                      |
| `latentHsNorm`        | `Float!`   | Hilbert–Schmidt norm of the latent operator               |
| `latentOperatorToken` | `String!`  | Opaque handle; feed to `compareLatentStates`              |
| `metadata`            | `JSON!`    | Free-form diagnostics (grid, stencil, timing)             |

Every field except the object itself is non-null, so a selection of all twelve
always succeeds after a successful computation.

**Status values:** `PASS` (the residual is exactly zero, e.g. flat Minkowski
vacuum), `EVALUATED_ON_BACKGROUND` (a non-zero residual was computed),
`NOT_EVALUATED` (inputs insufficient), `SKIPPED` (preconditions unmet).

A residual near zero means the supplied fields *solve* the equation to the
accuracy of the scheme — it is a solve-quality measure, not a per-call error.

### `FlatCallResult`

| Field      | Type                 | Meaning                              |
|------------|----------------------|--------------------------------------|
| `ok`       | `Boolean!`           | `false` means the native call failed |
| `op`       | `String!`            | Operation that ran                   |
| `scheme`   | `String`             | Scheme used                          |
| `engineId` | `String`             | Engine used, if any                  |
| `record`   | `ResidualRecordType` | Populated for `OP_` operations       |
| `data`     | `JSON`               | Everything else                      |

### `DiffArrayResult`

`op`, `scheme`, `shape: [Int!]!`, `dtype: String!`, `array: JSON!`.

### `EngineInfo`

`engineId: String`, `scheme: String!`, `dx: Float!`.

---

## Error handling

| HTTP | `error`             | Cause                                              | Action                        |
|------|---------------------|----------------------------------------------------|-------------------------------|
| 400  | `invalid_request`   | Body is not an object with `query`, or a non-empty list | Fix the payload          |
| 401  | `invalid_client`    | Bad API key / client credentials                   | Check credentials             |
| 401  | `invalid_token`     | Bearer missing, malformed, tampered or expired     | Re-mint the token             |
| 413  | `payload_too_large` | Body exceeds 8 MB                                  | Split the request             |
| 429  | `rate_limited`      | Item or request budget exhausted                   | Back off by `Retry-After`     |
| 500  | `internal_error`    | Server fault                                       | Retry once, then report       |

GraphQL-level failures — bad arguments, blocked operations, unsupported dtypes
— arrive as **HTTP 200** with an `errors` array and a `null` `data` field.
Check both.

```json
{ "data": { "op11Curvature4dResidual": null },
  "errors": [{ "message": "Unsupported tensor dtype 'object'; allowed: ['float32', 'float64']" }] }
```

### Common failures

| Symptom | Cause | Fix |
|---|---|---|
| `Unknown op 'X'; expected one of [...]` | Operation name is not in the allowlist (e.g. `OP_01` is not a valid op id; lower-case names like `abi_version` are) | Use a name from `operations`, or the dedicated `opNN` mutation |
| `Tensor exceeds max 4000000 elements` / `Invalid or oversized tensor shape` | Array too large | Reduce grid resolution |
| `Base64 byte length N != expected M` | `shape` does not match `data_b64` | Recompute `prod(shape) * itemsize` |
| `target_dim must be in [1, 64]` | Out of bounds | Clamp your input |
| `Operation 'run_self_test' is disabled on the public API` | Admin op | Use a supported op |
| `Token expired` | TTL elapsed | Re-mint |

---

## Complete examples

### curl — full lifecycle

```bash
BASE=https://scro.betaprecision.com

TOKEN=$(curl -s -X POST "$BASE/auth/token" \
  -H 'Content-Type: application/json' \
  -d '{"api_key":"scro_live_..."}' | jq -r .access_token)

ENGINE=$(curl -s -X POST "$BASE/graphql" \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $TOKEN" \
  -d '{"query":"mutation { createEngine(scheme:\"StandardGridICRO\", dx:0.1, targetDim:9, registryMax:64, emitSelfCheckWarnings:false) { engineId } }"}' \
  | jq -r .data.createEngine.engineId)

curl -s -X POST "$BASE/graphql" \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $TOKEN" \
  -d "{\"query\":\"query { runSelfCheck(engineId:\\\"$ENGINE\\\", scheme:\\\"StandardGridICRO\\\", dx:0.1) }\"}" | jq .

curl -s -X POST "$BASE/graphql" \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $TOKEN" \
  -d "{\"query\":\"mutation { destroyEngine(engineId:\\\"$ENGINE\\\") }\"}"
```

### Python (requests)

```python
import numpy as np
import requests

BASE = "https://scro.betaprecision.com"

def token(api_key: str) -> str:
    r = requests.post(f"{BASE}/auth/token", json={"api_key": api_key}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]   # REST shim returns snake_case

def gql(tok: str, query: str, variables: dict | None = None) -> dict:
    r = requests.post(
        f"{BASE}/graphql",
        json={"query": query, "variables": variables or {}},
        headers={"Authorization": f"Bearer {tok}"},
        timeout=120,
    )
    if r.status_code == 401:
        raise RuntimeError("token rejected; re-mint")
    r.raise_for_status()
    body = r.json()
    if body.get("errors"):
        raise RuntimeError(body["errors"][0]["message"])
    return body["data"]


tok = token("scro_live_...")

eng = gql(tok, """
  mutation($s: String!, $dx: Float!) {
    createEngine(scheme: $s, dx: $dx, targetDim: 9,
                 registryMax: 64, emitSelfCheckWarnings: false) { engineId }
  }
""", {"s": "StandardGridICRO", "dx": 0.1})["createEngine"]["engineId"]

try:
    # Metric axes FIRST: shape (4, 4, n, n, n)
    n = 6
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    g = np.broadcast_to(eta[:, :, None, None, None], (4, 4, n, n, n)).copy()

    rec = gql(tok, """
      mutation($g: JSON!, $e: String!) {
        op11Curvature4dResidual(scheme: "StandardGridICRO",
                                gMunu: $g, dx: 0.1,
                                boundary: "periodic", method: "direct",
                                engineId: $e) {
          operatorId status maxAbsResidual rmsResidual
        }
      }
    """, {"g": g.tolist(), "e": eng})["op11Curvature4dResidual"]

    print(rec["operatorId"], rec["status"], rec["maxAbsResidual"])
finally:
    gql(tok, 'mutation($e: String!) { destroyEngine(engineId: $e) }', {"e": eng})
```

A flat Minkowski metric is a vacuum solution, so `op11` returns
`maxAbsResidual` at the round-off floor for this input — a good first
sanity check that your encoding and grid are correct.

### Python — batching

```python
queries = [
    {"query": "{ abiInfo { abiVersion expected } }"},
    {"query": "{ licenceStatus { expired expiresUtc } }"},
]
r = requests.post(f"{BASE}/graphql", json=queries,
                  headers={"Authorization": f"Bearer {tok}"}, timeout=60)
for item in r.json():          # one result per input item, in order
    print(item.get("data") or item["errors"])
```

### JavaScript

```javascript
const BASE = "https://scro.betaprecision.com";

const { access_token } = await (
  await fetch(`${BASE}/auth/token`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ api_key: process.env.SCRO_API_KEY }),
  })
).json();   // REST shim returns snake_case

const gql = async (query, variables = {}) => {
  const res = await fetch(`${BASE}/graphql`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${access_token}`,
    },
    body: JSON.stringify({ query, variables }),
  });
  const body = await res.json();
  if (body.errors) throw new Error(body.errors[0].message);
  return body.data;
};

console.log(await gql("{ abiInfo { abiVersion expected } }"));
```

---

## Operation reference

`callFlat` accepts the names below. Fetch `operations { name required optional }`
for the live list and exact parameter keys.

**Introspection & engine control**

`abi_version`, `find_library`, `list_operations`, `published_symbols`,
`create_engine`, `destroy_engine`, `run_self_check`

**Operators**

`swi_op_01_einstein_field`, `swi_op_02_trace_reversed_ricci`,
`swi_op_03_adm_hamiltonian_constraint`, `swi_op_04_adm_momentum_constraint`,
`swi_op_05_adm_kinematic_evolution`, `swi_op_06_adm_extrinsic_evolution`,
`swi_op_07_stress_energy_conservation`, `swi_op_08_z4_auxiliary_constraint`,
`swi_op_09_matter_euler_lagrange`, `swi_op_10_boundary_localized_residual`,
`swi_op_11_curvature_4d_residual`, `swi_op_coupled_adm_block_union`

**Field evaluation**

`evaluate_hamiltonian_from_fields`, `evaluate_momentum_from_fields`,
`evaluate_adm_system_from_fields`, `evaluate_einstein_4d_from_metric`,
and the per-sector `evaluate_*` variants returned by `operations`.

**Differencing**

`compute_spatial_derivative`, `compute_second_derivative`,
`christoffel_symbols`, `ricci_tensor`, `covariant_divergence_mixed`,
`lapse_hessian`, plus the 4D forms `christoffel_4d`, `riemann_4d`,
`ricci_tensor_4d`, `curvature_4d`, and `einstein_tensor`.

Latent-state comparison is a **query**, not an operation: `compareLatentStates`.

---

## Support

- Credentials are issued and rotated by your SCRO administrator.
- Report the `request_id` from any `5xx` response.
- The API is versioned by `abiInfo.abiVersion`. Breaking changes to
  argument shapes ship with a new ABI version, never silently.
