import { afterEach, describe, expect, test } from "bun:test";
import { createRegisteredAdapter, effectiveAdapterContract } from "../../src/adapters/registry";
import { providerApiKeySelectionIsCurrent } from "../../src/providers/api-key-selection";
import { routedProviderConfig } from "../../src/providers/routed-config";
import { providerManagementConfigError, safeConfigDTO } from "../../src/server/auth-cors";
import type { OcxConfig, OcxProviderConfig } from "../../src/types";
import { buildProviderPayload } from "../../gui/src/provider-payload";
import { isVertexProvider, usesUnverifiedVertexCredentials } from "../../gui/src/provider-workspace/catalog";

const ENV_KEYS = [
  "ANTHROPIC_VERTEX_PROJECT_ID",
  "GOOGLE_CLOUD_PROJECT",
  "GCLOUD_PROJECT",
  "CLOUD_ML_REGION",
  "GOOGLE_CLOUD_LOCATION",
  "GOOGLE_CLOUD_API_KEY",
];
const savedEnv: Record<string, string | undefined> = Object.fromEntries(ENV_KEYS.map(k => [k, process.env[k]]));

afterEach(() => {
  for (const key of ENV_KEYS) {
    if (savedEnv[key] === undefined) delete process.env[key];
    else process.env[key] = savedEnv[key];
  }
});

function validAnthropicVertex(extra: Partial<OcxProviderConfig> = {}): OcxProviderConfig {
  return {
    adapter: "anthropic-vertex",
    baseUrl: "https://aiplatform.googleapis.com",
    authMode: "key",
    project: "my-gcp-project",
    location: "us",
    ...extra,
  };
}

describe("anthropic-vertex adapter registry contract", () => {
  test("inherits anthropic wire and codex-owned mutation contracts", () => {
    expect(effectiveAdapterContract("anthropic-vertex")).toEqual({
      wire: "anthropic",
      mutation: "codex-owned",
    });
    const adapter = createRegisteredAdapter(validAnthropicVertex());
    expect(adapter.name).toBe("anthropic-vertex");
  });
});

describe("anthropic-vertex management and schema validation", () => {
  test("accepts ambient ADC and gcp-sa markers on allowed Vertex origins", () => {
    expect(providerManagementConfigError("anthropic-vertex", validAnthropicVertex())).toBeNull();
    expect(
      providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ apiKey: "gcp-sa:claude-sa" })),
    ).toBeNull();
    expect(
      providerManagementConfigError(
        "custom-claude-vertex",
        validAnthropicVertex({ baseUrl: "https://aiplatform.us.rep.googleapis.com", location: "us-east5" }),
      ),
    ).toBeNull();
  });

  test("rejects forward/oauth authMode, project auto, bad location, non-Vertex baseUrl, apiKeyTransport, and literal API keys", () => {
    expect(providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ authMode: "forward" }))).toMatch(
      /forward/i,
    );
    expect(providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ authMode: "oauth" }))).toMatch(
      /oauth/i,
    );
    expect(providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ project: "auto" }))).toMatch(
      /auto/i,
    );
    expect(
      providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ location: "us/east5" })),
    ).toMatch(/location/i);
    expect(
      providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ baseUrl: "https://evil.example" })),
    ).toMatch(/Vertex AI endpoint/i);
    expect(
      providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ apiKeyTransport: "bearer" })),
    ).toMatch(/apiKeyTransport/i);
    expect(
      providerManagementConfigError("anthropic-vertex", validAnthropicVertex({ apiKey: "sk-ant-api-key" })),
    ).toMatch(/apiKey/i);
  });
});

describe("anthropic-vertex routing snapshots, selection checks, DTO, and GUI helpers", () => {
  test("snapshots project/location from env and invalidates selection when project or location changes", () => {
    process.env.ANTHROPIC_VERTEX_PROJECT_ID = "snap-proj";
    process.env.CLOUD_ML_REGION = "us-east5";
    process.env.GOOGLE_CLOUD_API_KEY = "irrelevant-express-key";

    const row = validAnthropicVertex({ project: undefined, location: undefined });
    const config: OcxConfig = { defaultProvider: "anthropic-vertex", providers: { "anthropic-vertex": row } };
    const routed = routedProviderConfig("anthropic-vertex", row);

    expect(routed.project).toBe("snap-proj");
    expect(routed.location).toBe("us-east5");
    expect(providerApiKeySelectionIsCurrent(config, "anthropic-vertex", routed)).toBe(true);

    // Changing GOOGLE_CLOUD_API_KEY must not invalidate an anthropic-vertex selection.
    process.env.GOOGLE_CLOUD_API_KEY = "changed-express-key";
    expect(providerApiKeySelectionIsCurrent(config, "anthropic-vertex", routed)).toBe(true);

    // Changing project or location invalidates the selection before dispatch.
    process.env.CLOUD_ML_REGION = "global";
    expect(providerApiKeySelectionIsCurrent(config, "anthropic-vertex", routed)).toBe(false);
    process.env.CLOUD_ML_REGION = "us-east5";
    process.env.ANTHROPIC_VERTEX_PROJECT_ID = "other-proj";
    expect(providerApiKeySelectionIsCurrent(config, "anthropic-vertex", routed)).toBe(false);
  });

  test("safeConfigDTO exposes vertexCredentialKind and vertexCredentialVerified", () => {
    const config: OcxConfig = {
      defaultProvider: "anthropic-vertex",
      providers: {
        "anthropic-vertex": validAnthropicVertex(),
        "anthropic-vertex-sa": validAnthropicVertex({ apiKey: "gcp-sa:sa-account" }),
      },
    };
    const dto = safeConfigDTO(config) as {
      providers: Record<string, { vertexCredentialKind?: string; vertexCredentialVerified?: boolean }>;
    };
    expect(dto.providers["anthropic-vertex"]?.vertexCredentialKind).toBe("ambient");
    expect(dto.providers["anthropic-vertex"]?.vertexCredentialVerified).toBe(false);
    expect(dto.providers["anthropic-vertex-sa"]?.vertexCredentialKind).toBe("marker");
    expect(dto.providers["anthropic-vertex-sa"]?.vertexCredentialVerified).toBe(false);
  });

  test("GUI Vertex predicates and payload builder handle anthropic-vertex without setting liveModels false or apiKey", () => {
    const item = {
      name: "anthropic-vertex",
      adapter: "anthropic-vertex",
      baseUrl: "https://aiplatform.googleapis.com",
      authMode: "key",
      hasApiKey: false,
      vertexCredentialKind: "ambient" as const,
      vertexCredentialVerified: false,
    };
    expect(isVertexProvider(item)).toBe(true);
    expect(usesUnverifiedVertexCredentials(item)).toBe(true);
    expect(usesUnverifiedVertexCredentials({ ...item, vertexCredentialVerified: true })).toBe(false);

    const payload = buildProviderPayload({
      name: "anthropic-vertex",
      adapter: "anthropic-vertex",
      baseUrl: "https://aiplatform.googleapis.com",
      authMode: "key",
      apiKey: "should-not-be-sent",
      defaultModel: "claude-sonnet-5",
      project: "my-gcp-project",
      location: "us",
    });
    expect(payload.project).toBe("my-gcp-project");
    expect(payload.location).toBe("us");
    expect(payload.apiKey).toBeUndefined();
    expect(payload.googleMode).toBeUndefined();
    expect(payload.liveModels).toBeUndefined();
  });
});
