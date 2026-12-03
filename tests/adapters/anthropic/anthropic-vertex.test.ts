import { afterAll, afterEach, beforeAll, describe, expect, test } from "bun:test";
import { Buffer } from "node:buffer";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  ANTHROPIC_VERTEX_VERSION,
  createAnthropicVertexAdapter,
  formatAnthropicVertexErrorBody,
} from "../../../src/adapters/anthropic-vertex";
import { __resetVertexTokenCache, vertexRequestAuthorityIsCurrent } from "../../../src/lib/gcp-adc";
import { setProviderKeychainEntryFactoryForTests } from "../../../src/providers/key-store";
import { parseRequest } from "../../../src/responses/parser";
import type { OcxProviderConfig } from "../../../src/types";
import { createTestTranslatorBudget } from "../../helpers/translator-budget";
import { removeTreeWithRetry } from "../../helpers/remove-tree";

const OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token";
const ENV_KEYS = [
  "GOOGLE_APPLICATION_CREDENTIALS",
  "GOOGLE_CLOUD_API_KEY",
  "ANTHROPIC_VERTEX_PROJECT_ID",
  "GOOGLE_CLOUD_PROJECT",
  "GCLOUD_PROJECT",
  "CLOUD_ML_REGION",
  "GOOGLE_CLOUD_LOCATION",
  "CLOUDSDK_CONFIG",
];

let tmp: string;
let saPath: string;
let saPathAlt: string;
let saJson: string;
const realFetch = globalThis.fetch;
const savedEnv: Record<string, string | undefined> = {};

function makeProvider(extra: Partial<OcxProviderConfig> = {}): OcxProviderConfig {
  return {
    adapter: "anthropic-vertex",
    baseUrl: "https://aiplatform.googleapis.com",
    authMode: "key",
    project: "demo-gcp-project",
    location: "us-east5",
    ...extra,
  };
}

function makeIncoming() {
  return {
    headers: new Headers(),
    translatorBudget: createTestTranslatorBudget(),
  };
}

beforeAll(async () => {
  tmp = mkdtempSync(join(tmpdir(), "ocx-anthropic-vertex-"));
  const mkSa = async (email: string) => {
    const kp = await globalThis.crypto.subtle.generateKey(
      { name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" },
      true,
      ["sign", "verify"],
    );
    const pkcs8 = await globalThis.crypto.subtle.exportKey("pkcs8", kp.privateKey);
    const pem = `-----BEGIN PRIVATE KEY-----\n${Buffer.from(pkcs8).toString("base64").match(/.{1,64}/g)!.join("\n")}\n-----END PRIVATE KEY-----\n`;
    return JSON.stringify({ type: "service_account", client_email: email, private_key: pem, private_key_id: "k1" });
  };
  saJson = await mkSa("claude-vertex@example.test");
  saPath = join(tmp, "sa.json");
  saPathAlt = join(tmp, "sa-alt.json");
  writeFileSync(saPath, saJson);
  writeFileSync(saPathAlt, await mkSa("claude-vertex-alt@example.test"));
  for (const key of ENV_KEYS) savedEnv[key] = process.env[key];
});

afterEach(() => {
  globalThis.fetch = realFetch;
  __resetVertexTokenCache();
  setProviderKeychainEntryFactoryForTests(null);
  for (const key of ENV_KEYS) {
    if (savedEnv[key] === undefined) delete process.env[key];
    else process.env[key] = savedEnv[key];
  }
});

afterAll(() => removeTreeWithRetry(tmp));

function stubOAuthToken(token = "ya29.test-vertex-bearer-token"): void {
  process.env.GOOGLE_APPLICATION_CREDENTIALS = saPath;
  process.env.CLOUDSDK_CONFIG = join(tmp, "no-gcloud");
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : (input as Request).url;
    if (url === OAUTH_TOKEN_URL) {
      return Response.json({ access_token: token, expires_in: 3600, token_type: "Bearer" });
    }
    throw new Error(`Unexpected fetch URL: ${url}`);
  }) as typeof fetch;
}

describe("createAnthropicVertexAdapter buildRequest", () => {
  test("rewrites body for Vertex, strips disallowed headers/betas, and binds ADC authority", async () => {
    stubOAuthToken("ya29.host-adc-token");
    process.env.GOOGLE_CLOUD_API_KEY = "should-never-be-used";

    const adapter = createAnthropicVertexAdapter(
      makeProvider({
        headers: {
          "x-custom-trace": "trace-123",
          "anthropic-beta": "oauth-2025-04-20, fast-mode-2026-02-01, context-1m-2025-08-07, interleaved-thinking-2025-05-14",
        },
      }),
    );
    const parsed = parseRequest({
      model: "claude-sonnet-4-6",
      stream: true,
      instructions: "You are a concise assistant.",
      input: [{ role: "user", content: "Explain Vertex AI." }],
      reasoning: { effort: "medium" },
      tools: [
        {
          type: "function",
          name: "lookup_doc",
          description: "Look up documentation",
          parameters: { type: "object", properties: { q: { type: "string" } }, required: ["q"] },
        },
      ],
    });

    const req = await adapter.buildRequest(parsed, makeIncoming());
    expect(req.url).toBe(
      "https://us-east5-aiplatform.googleapis.com/v1/projects/demo-gcp-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict",
    );
    expect(req.method).toBe("POST");

    const body = JSON.parse(req.body) as Record<string, unknown>;
    expect(body.model).toBeUndefined();
    expect(body.speed).toBeUndefined();
    expect(body.anthropic_version).toBe(ANTHROPIC_VERTEX_VERSION);
    expect(body.stream).toBe(true);
    expect(Array.isArray(body.messages)).toBe(true);
    expect(body.system).toBeDefined();
    expect(Array.isArray(body.tools)).toBe(true);

    const headerLower = new Map(Object.entries(req.headers).map(([k, v]) => [k.toLowerCase(), v]));
    expect(headerLower.get("authorization")).toBe("Bearer ya29.host-adc-token");
    expect(headerLower.get("x-api-key")).toBeUndefined();
    expect(headerLower.get("anthropic-version")).toBeUndefined();
    expect(headerLower.get("x-claude-code-session-id")).toBeUndefined();
    expect(headerLower.get("x-client-request-id")).toBeUndefined();
    expect(headerLower.get("x-custom-trace")).toBe("trace-123");
    expect(headerLower.get("accept")).toBe("text/event-stream");
    expect(headerLower.get("content-type")).toBe("application/json");
    const beta = headerLower.get("anthropic-beta") ?? "";
    expect(beta).toContain("context-1m-2025-08-07");
    expect(beta).not.toContain("oauth-2025-04-20");
    expect(beta).not.toContain("fast-mode-2026-02-01");

    const sentHeaders = new Headers(req.headers);
    expect(vertexRequestAuthorityIsCurrent(req, req.url, sentHeaders)).toBe(true);
    expect(vertexRequestAuthorityIsCurrent(req, "https://evil.example/v1", sentHeaders)).toBe(false);

    // Changing the local ADC credential source invalidates the bound request before dispatch.
    process.env.GOOGLE_APPLICATION_CREDENTIALS = saPathAlt;
    expect(vertexRequestAuthorityIsCurrent(req, req.url, sentHeaders)).toBe(false);
  });

  test("authenticates with a stored gcp-sa:<account> keychain marker", async () => {
    stubOAuthToken("ya29.marker-sa-token");
    delete process.env.GOOGLE_APPLICATION_CREDENTIALS;
    setProviderKeychainEntryFactoryForTests((_service, account) => ({
      getPassword: () => (account === "vertex-claude-acct" ? saJson : null),
      setPassword: () => {},
      deletePassword: () => true,
    }));

    const adapter = createAnthropicVertexAdapter(
      makeProvider({ apiKey: "gcp-sa:vertex-claude-acct", location: "global" }),
    );
    const parsed = parseRequest({
      model: "claude-haiku-4-5@20251001",
      stream: false,
      input: [{ role: "user", content: "Ping" }],
    });

    const req = await adapter.buildRequest(parsed, makeIncoming());
    expect(req.url).toBe(
      "https://aiplatform.googleapis.com/v1/projects/demo-gcp-project/locations/global/publishers/anthropic/models/claude-haiku-4-5@20251001:rawPredict",
    );
    expect(req.headers["Authorization"]).toBe("Bearer ya29.marker-sa-token");
    expect(req.headers["Accept"]).toBe("application/json");
  });

  test("fails closed on reserved headers, literal API keys, unreadable markers, and invalid authMode/baseUrl", async () => {
    stubOAuthToken();
    const parsed = parseRequest({
      model: "claude-sonnet-4-6",
      stream: false,
      input: [{ role: "user", content: "Hello" }],
    });

    await expect(
      createAnthropicVertexAdapter(makeProvider({ headers: { Authorization: "Bearer spoof" } })).buildRequest(
        parsed,
        makeIncoming(),
      ),
    ).rejects.toThrow(/Reserved header/i);

    await expect(
      createAnthropicVertexAdapter(makeProvider({ apiKey: "sk-ant-literal-key" })).buildRequest(parsed, makeIncoming()),
    ).rejects.toThrow(/Application Default Credentials|Service Account/i);

    setProviderKeychainEntryFactoryForTests(() => ({
      getPassword: () => null,
      setPassword: () => {},
      deletePassword: () => true,
    }));
    await expect(
      createAnthropicVertexAdapter(makeProvider({ apiKey: "gcp-sa:missing-acct" })).buildRequest(
        parsed,
        makeIncoming(),
      ),
    ).rejects.toThrow(/credential could not be read/i);

    await expect(
      createAnthropicVertexAdapter(makeProvider({ authMode: "forward" })).buildRequest(parsed, makeIncoming()),
    ).rejects.toThrow(/forward/i);

    await expect(
      createAnthropicVertexAdapter(makeProvider({ authMode: "oauth" })).buildRequest(parsed, makeIncoming()),
    ).rejects.toThrow(/OAuth/i);

    await expect(
      createAnthropicVertexAdapter(makeProvider({ baseUrl: "https://evil.example" })).buildRequest(
        parsed,
        makeIncoming(),
      ),
    ).rejects.toThrow(/Vertex AI endpoint/i);
  });
});

describe("createAnthropicVertexAdapter response parsing and error formatting", () => {
  test("parses standard Anthropic SSE stream including thinking, text, tool_use, and usage", async () => {
    const adapter = createAnthropicVertexAdapter(makeProvider());
    const sse = [
      'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-6","content":[],"stop_reason":null,"usage":{"input_tokens":120,"cache_read_input_tokens":40,"output_tokens":1}}}\n\n',
      'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n',
      'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Step 1"}}\n\n',
      'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
      'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n',
      'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello from Vertex"}}\n\n',
      'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n',
      'event: content_block_start\ndata: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"lookup_doc","input":{}}}\n\n',
      `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 2, delta: { type: "input_json_delta", partial_json: '{"q":"vertex"}' } })}\n\n`,
      'event: content_block_stop\ndata: {"type":"content_block_stop","index":2}\n\n',
      'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":25}}\n\n',
      'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ].join("");

    const response = new Response(sse, { headers: { "Content-Type": "text/event-stream" } });
    const events = [];
    for await (const ev of adapter.parseStream(response, createTestTranslatorBudget())) {
      events.push(ev);
    }

    expect(events.some(e => e.type === "thinking_delta" && e.thinking === "Step 1")).toBe(true);
    expect(events.some(e => e.type === "text_delta" && e.text === "Hello from Vertex")).toBe(true);
    expect(events.some(e => e.type === "tool_call_start" && e.id === "toolu_1" && e.name === "lookup_doc")).toBe(true);
    expect(events.some(e => e.type === "tool_call_delta" && e.arguments === '{"q":"vertex"}')).toBe(true);
    expect(events.some(e => e.type === "tool_call_end")).toBe(true);
    const done = events.find(e => e.type === "done");
    expect(done).toBeDefined();
    expect(done?.type === "done" && done.stopReason).toBe("tool_use");
  });

  test("parses non-streaming rawPredict JSON response", async () => {
    const adapter = createAnthropicVertexAdapter(makeProvider());
    const response = Response.json({
      id: "msg_raw_1",
      type: "message",
      role: "assistant",
      model: "claude-sonnet-4-6",
      content: [{ type: "text", text: "Raw predict ok" }],
      stop_reason: "end_turn",
      usage: { input_tokens: 15, output_tokens: 6 },
    });
    const events = await adapter.parseResponse!(response, createTestTranslatorBudget());
    expect(events.some(e => e.type === "text_delta" && e.text === "Raw predict ok")).toBe(true);
    expect(events.some(e => e.type === "done" && e.stopReason === "end_turn")).toBe(true);
  });

  test("formats Vertex GCP error envelopes cleanly and redacts embedded secrets", () => {
    const fakeSecret = ["ya29", "test_secret_value_1234567890"].join(".");
    const err403 = formatAnthropicVertexErrorBody(
      403,
      new Headers(),
      JSON.stringify({
        error: {
          code: 403,
          status: "PERMISSION_DENIED",
          message: `Permission denied for ${"Bearer"} ${fakeSecret}`,
        },
      }),
    );
    expect(err403).toContain("PERMISSION_DENIED");
    expect(err403).toContain("roles/aiplatform.user");
    expect(err403).not.toContain("test_secret_value_1234567890");

    const err404 = formatAnthropicVertexErrorBody(
      404,
      new Headers(),
      JSON.stringify({ error: { code: 404, status: "NOT_FOUND", message: "Publisher Model not found" } }),
    );
    expect(err404).toContain("Model Garden");

    const err429 = formatAnthropicVertexErrorBody(
      429,
      new Headers(),
      JSON.stringify({ error: { code: 429, status: "RESOURCE_EXHAUSTED", message: "Quota exceeded" } }),
    );
    expect(err429).toContain("quota");
  });
});
