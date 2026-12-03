import { afterAll, afterEach, beforeAll, describe, expect, test } from "bun:test";
import { Buffer } from "node:buffer";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { __resetVertexTokenCache } from "../../src/lib/gcp-adc";
import {
  buildVertexProviderModelsRequest,
  collectVertexPublisherModelPages,
  extractAnthropicVertexModelItems,
  extractGoogleNativeModelItems,
  resolveVertexDiscoveryAuth,
  selectVertexDiscoveryCredential,
  vertexDiscoveryAuthIsCurrent,
} from "../../src/providers/google-vertex-model-discovery";
import { staticCatalogConnectionTest } from "../../src/server/management/static-catalog-probe";
import type { OcxProviderConfig } from "../../src/types";
import { removeTreeWithRetry } from "../helpers/remove-tree";

const OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token";
const ENV_KEYS = [
  "GOOGLE_APPLICATION_CREDENTIALS",
  "GOOGLE_CLOUD_API_KEY",
  "ANTHROPIC_VERTEX_PROJECT_ID",
  "GOOGLE_CLOUD_PROJECT",
  "GCLOUD_PROJECT",
  "CLOUDSDK_CONFIG",
];

let tmp: string;
let saPath: string;
const realFetch = globalThis.fetch;
const savedEnv: Record<string, string | undefined> = {};

function anthropicVertex(extra: Partial<OcxProviderConfig> = {}): OcxProviderConfig {
  return {
    adapter: "anthropic-vertex",
    baseUrl: "https://aiplatform.googleapis.com",
    authMode: "key",
    project: "vertex-claude-proj",
    location: "us",
    ...extra,
  };
}

beforeAll(async () => {
  tmp = mkdtempSync(join(tmpdir(), "ocx-anthropic-vertex-disc-"));
  const kp = await globalThis.crypto.subtle.generateKey(
    { name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" },
    true,
    ["sign", "verify"],
  );
  const pkcs8 = await globalThis.crypto.subtle.exportKey("pkcs8", kp.privateKey);
  const pem = `-----BEGIN PRIVATE KEY-----\n${Buffer.from(pkcs8).toString("base64").match(/.{1,64}/g)!.join("\n")}\n-----END PRIVATE KEY-----\n`;
  saPath = join(tmp, "sa.json");
  writeFileSync(
    saPath,
    JSON.stringify({ type: "service_account", client_email: "disc@example.test", private_key: pem, private_key_id: "k1" }),
  );
  for (const key of ENV_KEYS) savedEnv[key] = process.env[key];
});

afterEach(() => {
  globalThis.fetch = realFetch;
  __resetVertexTokenCache();
  for (const key of ENV_KEYS) {
    if (savedEnv[key] === undefined) delete process.env[key];
    else process.env[key] = savedEnv[key];
  }
});

afterAll(() => removeTreeWithRetry(tmp));

describe("anthropic-vertex model discovery", () => {
  test("builds /v1beta1/publishers/anthropic/models request with Bearer token and x-goog-user-project", () => {
    process.env.ANTHROPIC_VERTEX_PROJECT_ID = "env-claude-proj";
    process.env.GOOGLE_CLOUD_API_KEY = "ignored-express-key";

    const req = buildVertexProviderModelsRequest(
      "anthropic-vertex",
      anthropicVertex({ project: undefined }),
      "ya29.disc-token",
    );
    expect(req).toBeDefined();
    expect(req!.url).toBe("https://aiplatform.googleapis.com/v1beta1/publishers/anthropic/models?pageSize=300");
    expect(req!.headers["Authorization"]).toBe("Bearer ya29.disc-token");
    expect(req!.headers["x-goog-user-project"]).toBe("env-claude-proj");
    expect(req!.headers["x-goog-api-key"]).toBeUndefined();
  });

  test("never selects GOOGLE_CLOUD_API_KEY and fails closed on literal API keys", () => {
    process.env.GOOGLE_CLOUD_API_KEY = "AIza-should-not-be-picked";
    expect(selectVertexDiscoveryCredential(anthropicVertex())).toEqual({ kind: "adc" });
    expect(selectVertexDiscoveryCredential(anthropicVertex({ apiKey: "gcp-sa:my-sa" }))).toEqual({
      kind: "adc",
      marker: "gcp-sa:my-sa",
    });
    expect(selectVertexDiscoveryCredential(anthropicVertex({ apiKey: "sk-ant-literal" }))).toEqual({
      kind: "api-key",
      key: undefined,
    });
  });

  test("extracts claude-* models from publisherModels[] and paginates nextPageToken", async () => {
    const firstUrl = "https://aiplatform.googleapis.com/v1beta1/publishers/anthropic/models?pageSize=300";
    const listing = await collectVertexPublisherModelPages(
      firstUrl,
      {
        publisherModels: [
          { name: "publishers/anthropic/models/claude-sonnet-4-6" },
          { name: "publishers/anthropic/models/non-claude-helper" },
        ],
        nextPageToken: "page-2",
      },
      { maxModels: 50, maxResponseBytes: 1_000_000 },
      async url => {
        expect(url).toContain("pageToken=page-2");
        return Response.json({
          publisherModels: [
            { name: "publishers/anthropic/models/claude-haiku-4-5@20251001" },
            { name: "publishers/anthropic/models/claude-opus-4-6" },
          ],
        });
      },
    );
    expect(listing.ok).toBe(true);
    if (!listing.ok) return;

    const extracted = extractGoogleNativeModelItems("anthropic-vertex", anthropicVertex(), listing.value, 50);
    expect(extracted?.ok).toBe(true);
    if (!extracted || !extracted.ok) return;
    expect(extracted.items.map(item => item.id)).toEqual([
      "claude-sonnet-4-6",
      "claude-haiku-4-5@20251001",
      "claude-opus-4-6",
    ]);
    const sonnet = extracted.items.find(item => item.id === "claude-sonnet-4-6");
    expect(sonnet?.owned_by).toBe("anthropic");
    expect(sonnet?.context_length).toBeGreaterThanOrEqual(200_000);
    expect(sonnet?.input_modalities).toContain("image");
    expect(sonnet?.reasoning_efforts?.length).toBeGreaterThan(0);

    // Direct helper also ignores duplicates and non-Claude IDs.
    const direct = extractAnthropicVertexModelItems(
      {
        publisherModels: [
          { name: "publishers/anthropic/models/claude-sonnet-4-6" },
          { name: "publishers/anthropic/models/claude-sonnet-4-6" },
          { name: "publishers/anthropic/models/other-model" },
        ],
      },
      10,
    );
    expect(direct.ok).toBe(true);
    if (direct.ok) expect(direct.items.map(i => i.id)).toEqual(["claude-sonnet-4-6"]);
  });

  test("verifies ADC exchange via staticCatalogConnectionTest and send-time discovery guard", async () => {
    process.env.GOOGLE_APPLICATION_CREDENTIALS = saPath;
    process.env.CLOUDSDK_CONFIG = join(tmp, "no-gcloud");
    let tokenCalls = 0;
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : (input as Request).url;
      if (url === OAUTH_TOKEN_URL) {
        tokenCalls++;
        return Response.json({ access_token: "ya29.probe-token", expires_in: 3600, token_type: "Bearer" });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    }) as typeof fetch;

    const prov = anthropicVertex({ liveModels: false });
    const probe = await staticCatalogConnectionTest("anthropic-vertex", prov);
    expect(probe.applicable).toBeUndefined();
    expect("ok" in probe && probe.ok).toBe(true);
    expect(tokenCalls).toBe(1);

    const auth = await resolveVertexDiscoveryAuth(prov);
    expect(auth?.kind).toBe("adc");
    expect(auth?.token).toBe("ya29.probe-token");
    const req = buildVertexProviderModelsRequest("anthropic-vertex", prov, auth!.token)!;
    expect(vertexDiscoveryAuthIsCurrent(prov, auth!, req.headers, req.url)).toBe(true);
    expect(vertexDiscoveryAuthIsCurrent(prov, auth!, req.headers, "https://evil.example/v1beta1/publishers/anthropic/models")).toBe(false);
  });
});
