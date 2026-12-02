# Claude on Vertex AI (`anthropic-vertex`)

`anthropic-vertex` routes Anthropic Claude models through Google Cloud Vertex AI (`publishers/anthropic/models/*`). It is registered in `src/adapters/registry.ts` with `contractParent: "anthropic"`, so it inherits the `anthropic` wire and `codex-owned` mutation contracts while remaining isolated from first-party `api.anthropic.com` OAuth pools, billing recovery, Fast Mode, and hosted advisor tools.

## Adapter and endpoint contract

`src/adapters/anthropic-vertex-endpoint.ts` resolves project (`provider.project`, then `ANTHROPIC_VERTEX_PROJECT_ID`, `GOOGLE_CLOUD_PROJECT`, `GCLOUD_PROJECT`) and location (`provider.location`, then `CLOUD_ML_REGION`, `GOOGLE_CLOUD_LOCATION`). It rejects `project: "auto"`, validates location labels through `googleVertexLocationConfigError`, validates model IDs through `vertexModelPathError`, and builds Vertex inference URLs using `vertexHostForLocation` (`global`, `us`/`eu` multi-region `.rep.`, and regional hosts) with `:streamRawPredict` for streaming and `:rawPredict` for non-streaming turns.

`src/adapters/anthropic-vertex.ts` wraps `createAnthropicAdapter` to translate requests and parse Anthropic SSE/JSON responses while rewriting the outbound JSON body (removing `model` and `speed`, setting `anthropic_version: "vertex-2023-10-16"`), stripping disallowed headers and non-allowlisted `anthropic-beta` values, and binding GCP OAuth2 Bearer tokens from `src/lib/gcp-adc.ts` via `bindVertexRequestAuthority`.

## Shared Vertex origin, predicates, and discovery

`src/providers/vertex-origin.ts` owns the HTTPS Google Cloud Vertex origin allowlist (`aiplatform.googleapis.com`, `aiplatform.(us|eu).rep.googleapis.com`, and `<location>-aiplatform.googleapis.com`) shared by inference, discovery, and config validation. `src/providers/vertex-provider.ts` exposes `isAnthropicVertexProvider`, `isGoogleVertexProvider`, `isVertexAdcProvider`, and `vertexPublisherForProvider`.

`src/providers/google-vertex-model-discovery.ts` discovers `publishers/anthropic/models` with GCP ADC Bearer authentication and `x-goog-user-project`, never selecting `GOOGLE_CLOUD_API_KEY` or literal API keys. `src/config/provider-validation.ts` (`anthropicVertexProviderConfigError` and `credentialPinnedProviderConfigError`) enforces destination pinning, auth-mode restrictions, location validation, and credential-shape rules at both config load and management write boundaries.
