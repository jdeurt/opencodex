import type { IncomingMeta, ProviderAdapter } from "./base";
import { createAnthropicAdapter } from "./anthropic";
import type { AdapterCacheRetention } from "./registry";
import type { OcxParsedRequest, OcxProviderConfig } from "../types";
import {
  bindVertexRequestAuthority,
  GCP_CREDENTIAL_MARKER_PREFIX,
  gcpCredentialMarkerAccount,
  getVertexAccessTokenWithAuthority,
} from "../lib/gcp-adc";
import { redactSecretString } from "../lib/redact";
import { isProviderApiKeyPaused, ProviderApiKeyPausedError } from "../providers/api-key-pause";
import {
  ANTHROPIC_VERTEX_VERSION,
  anthropicVertexInferenceUrl,
  isAllowedVertexOrigin,
  selectAnthropicVertexEndpoint,
} from "./anthropic-vertex-endpoint";

export {
  ANTHROPIC_VERTEX_VERSION,
  anthropicVertexInferenceUrl,
  isAllowedVertexOrigin,
  selectAnthropicVertexEndpoint,
} from "./anthropic-vertex-endpoint";

export const ANTHROPIC_VERTEX_RESERVED_HEADERS = new Set([
  "authorization",
  "x-api-key",
  "anthropic-version",
  "host",
]);

/**
 * Closed allowlist of `anthropic-beta` values accepted by Claude on Vertex AI.
 * First-party Anthropic betas (OAuth, Claude Code, Fast Mode, Advisor, etc.) are rejected
 * with 400 by Vertex and are stripped before dispatch.
 */
const ANTHROPIC_VERTEX_ALLOWED_BETAS = new Map<string, string>([
  ["interleaved-thinking-2025-05-14", "interleaved-thinking-2025-05-14"],
  ["context-1m-2025-08-07", "context-1m-2025-08-07"],
]);

const STRIPPED_HEADERS = new Set([
  "authorization",
  "x-api-key",
  "anthropic-version",
  "anthropic-beta",
  "x-claude-code-session-id",
  "x-client-request-id",
  "host",
]);

function isPlaceholderOrBlankKey(value: string | undefined): boolean {
  if (!value) return true;
  const trimmed = value.trim();
  return !trimmed || trimmed === "N/A" || trimmed.startsWith("<");
}

function resolveAnthropicVertexMarkerAccount(apiKey: string | undefined): string | undefined {
  if (isPlaceholderOrBlankKey(apiKey)) return undefined;
  if (apiKey!.startsWith(GCP_CREDENTIAL_MARKER_PREFIX)) {
    return gcpCredentialMarkerAccount(apiKey);
  }
  throw new Error(
    "Claude on Vertex AI requires Google Cloud Application Default Credentials or a pasted GCP Service Account JSON (not an API key).",
  );
}

function filterVertexAnthropicBetas(rawValues: string[], thinkingActive: boolean): string[] {
  const allowed: string[] = [];
  for (const raw of rawValues) {
    for (const part of raw.split(",")) {
      const token = part.trim().toLowerCase();
      if (!token) continue;
      const canonical = ANTHROPIC_VERTEX_ALLOWED_BETAS.get(token);
      if (!canonical) continue;
      if (canonical === "interleaved-thinking-2025-05-14" && !thinkingActive) continue;
      if (!allowed.includes(canonical)) allowed.push(canonical);
    }
  }
  return allowed;
}

function extractVertexErrorDetail(parsed: unknown): string {
  const candidate = Array.isArray(parsed) ? parsed[0] : parsed;
  if (!candidate || typeof candidate !== "object") return "";
  const record = candidate as Record<string, unknown>;
  const err = record.error;
  if (err && typeof err === "object" && !Array.isArray(err)) {
    const errRec = err as Record<string, unknown>;
    const status = typeof errRec.status === "string" ? errRec.status.trim() : "";
    const type = typeof errRec.type === "string" ? errRec.type.trim() : "";
    const message = typeof errRec.message === "string" ? errRec.message.trim() : "";
    const code = status || type;
    if (code && message) return `${code}: ${message}`;
    if (message) return message;
    if (code) return code;
  }
  if (typeof record.message === "string" && record.message.trim()) {
    return record.message.trim();
  }
  return "";
}

function vertexStatusHint(status: number): string {
  if (status === 401 || status === 403) {
    return "Check Google Cloud ADC / Service Account credentials and Vertex AI IAM permissions (roles/aiplatform.user).";
  }
  if (status === 404) {
    return "Check that the Claude model is enabled in Vertex AI Model Garden and available in the configured location.";
  }
  if (status === 429) {
    return "Vertex AI quota or rate limit exceeded; retry shortly or check your GCP project quota.";
  }
  return "";
}

export function formatAnthropicVertexErrorBody(
  status: number,
  _headers: Headers,
  payloadText: string,
): string {
  let detail = "";
  try {
    detail = extractVertexErrorDetail(JSON.parse(payloadText));
  } catch {
    detail = "";
  }
  const hint = vertexStatusHint(status);
  const combined = detail && hint
    ? `${detail} (${hint})`
    : detail || hint;
  return combined ? redactSecretString(combined).slice(0, 400) : "";
}

export function createAnthropicVertexAdapter(
  provider: OcxProviderConfig,
  cacheRetention?: AdapterCacheRetention,
): ProviderAdapter {
  // Delegate wire translation and SSE/JSON response parsing to the Anthropic adapter while
  // isolating Vertex from first-party api.anthropic.com features (OAuth, Fast Mode, Advisor).
  const baseAdapter = createAnthropicAdapter({
    ...provider,
    authMode: "key",
    apiKey: "__anthropic_vertex_placeholder__",
    apiKeyTransport: undefined,
    baseUrl: "https://aiplatform.googleapis.com",
    fastWire: undefined,
    modelSupportsServiceTier: undefined,
    supportsServiceTier: false,
    forwardAdvisorTool: false,
  }, cacheRetention);

  return {
    ...baseAdapter,
    name: "anthropic-vertex",

    formatErrorBody(status: number, headers: Headers, payloadText: string): string {
      return formatAnthropicVertexErrorBody(status, headers, payloadText)
        || baseAdapter.formatErrorBody?.(status, headers, payloadText)
        || "";
    },

    async buildRequest(parsed: OcxParsedRequest, incoming: IncomingMeta) {
      if (isProviderApiKeyPaused(provider)) throw new ProviderApiKeyPausedError();
      if (provider.authMode === "forward") {
        throw new Error("Claude on Vertex AI does not support forward authentication");
      }
      if (provider.authMode === "oauth") {
        throw new Error("Claude on Vertex AI does not support OAuth authentication");
      }
      if (provider.baseUrl?.trim() && !isAllowedVertexOrigin(provider.baseUrl)) {
        throw new Error(
          "Claude on Vertex AI baseUrl must target a Google Cloud Vertex AI endpoint (aiplatform.googleapis.com).",
        );
      }
      if (provider.headers) {
        for (const key of Object.keys(provider.headers)) {
          if (ANTHROPIC_VERTEX_RESERVED_HEADERS.has(key.toLowerCase())) {
            throw new Error(
              `Reserved header "${key}" cannot be overridden in anthropic-vertex provider configuration`,
            );
          }
        }
      }

      // Validate credential shape, endpoint, and model path before minting any GCP token.
      const markerAccount = resolveAnthropicVertexMarkerAccount(provider.apiKey);
      const endpoint = selectAnthropicVertexEndpoint(provider);
      const url = anthropicVertexInferenceUrl(endpoint, parsed.modelId, Boolean(parsed.stream));

      const req = await baseAdapter.buildRequest(parsed, incoming);

      const body = JSON.parse(req.body) as Record<string, unknown>;
      delete body.model;
      delete body.speed;
      body.anthropic_version = ANTHROPIC_VERTEX_VERSION;
      const thinkingActive = body.thinking !== undefined && body.thinking !== null;

      const headers: Record<string, string> = {};
      const betaValues: string[] = [];
      for (const [key, value] of Object.entries(req.headers)) {
        const lower = key.toLowerCase();
        if (lower === "anthropic-beta") {
          betaValues.push(value);
          continue;
        }
        if (STRIPPED_HEADERS.has(lower)) continue;
        headers[key] = value;
      }
      if (provider.headers) {
        for (const [key, value] of Object.entries(provider.headers)) {
          const lower = key.toLowerCase();
          if (lower === "anthropic-beta" && typeof value === "string") {
            betaValues.push(value);
            continue;
          }
          if (!STRIPPED_HEADERS.has(lower) && typeof value === "string") {
            headers[key] = value;
          }
        }
      }

      const filteredBetas = filterVertexAnthropicBetas(betaValues, thinkingActive);
      if (filteredBetas.length > 0) {
        headers["anthropic-beta"] = filteredBetas.join(",");
      }
      headers["Content-Type"] = "application/json";
      headers["Accept"] = parsed.stream ? "text/event-stream" : "application/json";

      const beforeCredentialSend = () => {
        incoming?.beforePhysicalSend?.();
      };
      const adcAuthority = await getVertexAccessTokenWithAuthority({
        markerAccount,
        signal: incoming?.abortSignal,
        beforeSend: beforeCredentialSend,
      });
      headers["Authorization"] = `Bearer ${adcAuthority.token}`;

      // Update the returned request object in place so request-keyed WeakMap metadata
      // (such as Anthropic opaque-blob rejection payloads) stays attached.
      req.url = url;
      req.headers = headers;
      req.body = JSON.stringify(body);
      bindVertexRequestAuthority(req, url, headers["Authorization"], {
        source: adcAuthority.source,
        generation: adcAuthority.generation,
        markerAccount: adcAuthority.markerAccount,
      });
      return req;
    },
  };
}
