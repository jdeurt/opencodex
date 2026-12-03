import { describe, expect, test } from "bun:test";
import {
  ANTHROPIC_VERTEX_VERSION,
  anthropicVertexInferenceUrl,
  isAllowedVertexOrigin,
  selectAnthropicVertexEndpoint,
} from "../../../src/adapters/anthropic-vertex-endpoint";

describe("selectAnthropicVertexEndpoint", () => {
  test("resolves project and location precedence across config and env", () => {
    const env = {
      ANTHROPIC_VERTEX_PROJECT_ID: "env-anthropic-proj",
      GOOGLE_CLOUD_PROJECT: "env-gcp-proj",
      GCLOUD_PROJECT: "env-gcloud-proj",
      CLOUD_ML_REGION: "us-east5",
      GOOGLE_CLOUD_LOCATION: "global",
    } as NodeJS.ProcessEnv;

    expect(selectAnthropicVertexEndpoint({ project: "cfg-proj", location: "us" }, env)).toEqual({
      project: "cfg-proj",
      location: "us",
    });
    expect(selectAnthropicVertexEndpoint({}, env)).toEqual({
      project: "env-anthropic-proj",
      location: "us-east5",
    });
    expect(
      selectAnthropicVertexEndpoint({}, { GOOGLE_CLOUD_PROJECT: "gcp-only", GOOGLE_CLOUD_LOCATION: "eu" }),
    ).toEqual({ project: "gcp-only", location: "eu" });
    expect(
      selectAnthropicVertexEndpoint({}, { GCLOUD_PROJECT: "gcloud-only", CLOUD_ML_REGION: "global" }),
    ).toEqual({ project: "gcloud-only", location: "global" });
  });

  test("rejects missing project, missing location, project auto, and invalid locations", () => {
    expect(() => selectAnthropicVertexEndpoint({ location: "us" }, {})).toThrow(/project ID/i);
    expect(() => selectAnthropicVertexEndpoint({ project: "my-proj" }, {})).toThrow(/location/i);
    expect(() => selectAnthropicVertexEndpoint({ project: "auto", location: "us" }, {})).toThrow(/auto/i);
    expect(() => selectAnthropicVertexEndpoint({ project: "AUTO", location: "us" }, {})).toThrow(/auto/i);
    expect(() =>
      selectAnthropicVertexEndpoint({}, { ANTHROPIC_VERTEX_PROJECT_ID: "auto", CLOUD_ML_REGION: "us" }),
    ).toThrow(/auto/i);
    expect(() => selectAnthropicVertexEndpoint({ project: "my-proj", location: "us-east5.evil.test" }, {})).toThrow(
      /location/i,
    );
    expect(() => selectAnthropicVertexEndpoint({ project: "my-proj", location: "us/east5" }, {})).toThrow(/location/i);
  });
});

describe("anthropicVertexInferenceUrl", () => {
  test("maps global, multi-region, and regional hosts with rawPredict vs streamRawPredict", () => {
    expect(ANTHROPIC_VERTEX_VERSION).toBe("vertex-2023-10-16");
    expect(anthropicVertexInferenceUrl({ project: "my-proj", location: "global" }, "claude-sonnet-4-6", false)).toBe(
      "https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/publishers/anthropic/models/claude-sonnet-4-6:rawPredict",
    );
    expect(anthropicVertexInferenceUrl({ project: "my-proj", location: "us" }, "claude-sonnet-4-6", true)).toBe(
      "https://aiplatform.us.rep.googleapis.com/v1/projects/my-proj/locations/us/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict",
    );
    expect(anthropicVertexInferenceUrl({ project: "my-proj", location: "eu" }, "claude-opus-4-6", false)).toBe(
      "https://aiplatform.eu.rep.googleapis.com/v1/projects/my-proj/locations/eu/publishers/anthropic/models/claude-opus-4-6:rawPredict",
    );
    expect(
      anthropicVertexInferenceUrl({ project: "my-proj", location: "us-east5" }, "claude-haiku-4-5@20251001", true),
    ).toBe(
      "https://us-east5-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-east5/publishers/anthropic/models/claude-haiku-4-5@20251001:streamRawPredict",
    );
  });

  test("rejects path traversal and query injection in model IDs", () => {
    const endpoint = { project: "my-proj", location: "us" };
    for (const badModel of ["../other", "claude/foo", "claude?x=1", "claude#frag", "claude%2fbad", ""]) {
      expect(() => anthropicVertexInferenceUrl(endpoint, badModel, false)).toThrow(/model id/i);
    }
  });
});

describe("isAllowedVertexOrigin", () => {
  test("accepts Google Vertex origins and rejects non-Vertex or malformed origins", () => {
    expect(isAllowedVertexOrigin("https://aiplatform.googleapis.com")).toBe(true);
    expect(isAllowedVertexOrigin("https://aiplatform.us.rep.googleapis.com")).toBe(true);
    expect(isAllowedVertexOrigin("https://aiplatform.eu.rep.googleapis.com")).toBe(true);
    expect(isAllowedVertexOrigin("https://us-east5-aiplatform.googleapis.com")).toBe(true);

    expect(isAllowedVertexOrigin("http://aiplatform.googleapis.com")).toBe(false);
    expect(isAllowedVertexOrigin("https://aiplatform.googleapis.com:8443")).toBe(false);
    expect(isAllowedVertexOrigin(["https://u", ":p@", "aiplatform.googleapis.com"].join(""))).toBe(false);
    expect(isAllowedVertexOrigin("https://evil.example")).toBe(false);
    expect(isAllowedVertexOrigin("https://aiplatform.googleapis.com.evil.example")).toBe(false);
  });
});
