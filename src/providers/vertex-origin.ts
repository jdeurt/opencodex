import { googleVertexLocationConfigError } from "./google-vertex-location";

const VERTEX_GLOBAL_HOST = "aiplatform.googleapis.com";
const VERTEX_MULTI_REGION_HOSTS = new Set([
  "aiplatform.us.rep.googleapis.com",
  "aiplatform.eu.rep.googleapis.com",
]);

/**
 * Validate a URL against the Google Cloud Vertex AI inference and discovery origins:
 * global (`aiplatform.googleapis.com`), multi-region (`aiplatform.(us|eu).rep.googleapis.com`),
 * and regional (`<location>-aiplatform.googleapis.com`).
 *
 * Rejects non-HTTPS schemes, embedded credentials, non-default ports, and fragments so a
 * configured baseUrl or follow-up URL can never exfiltrate GCP credentials off Google's authority.
 */
export function vertexAllowedOrigin(value: string): string | undefined {
  try {
    const url = new URL(value);
    if (url.protocol !== "https:" || url.username || url.password || url.port || url.hash) {
      return undefined;
    }
    if (url.hostname === VERTEX_GLOBAL_HOST || VERTEX_MULTI_REGION_HOSTS.has(url.hostname)) {
      return url.origin;
    }
    const suffix = `-${VERTEX_GLOBAL_HOST}`;
    if (
      url.hostname.endsWith(suffix)
      && googleVertexLocationConfigError(url.hostname.slice(0, -suffix.length)) === null
    ) {
      return url.origin;
    }
  } catch {
    // Invalid URLs are never admitted as Vertex authorities.
  }
  return undefined;
}

export function isAllowedVertexOrigin(value: string): boolean {
  return vertexAllowedOrigin(value) !== undefined;
}

/** Pure leaf check for Claude on Vertex AI without importing the provider registry. */
export function isAnthropicVertexAdapter(adapterName: string | undefined): boolean {
  return adapterName === "anthropic-vertex";
}

/**
 * Whether an adapter speaks Claude's Anthropic Messages wire contract (direct Anthropic or Claude
 * on Vertex AI), excluding third-party gateways with unrelated model catalogs like `dsh-account`.
 */
export function isAnthropicWireAdapter(adapterName: string | undefined): boolean {
  return adapterName === "anthropic" || adapterName === "anthropic-vertex";
}
