import { googleVertexLocationConfigError } from "../providers/google-vertex-location";
import { isAllowedVertexOrigin, vertexAllowedOrigin } from "../providers/vertex-origin";
import { vertexHostForLocation, vertexModelPathError } from "./google-vertex-endpoint";
import { VERTEX_PROJECT_AUTO } from "./google-vertex-key-project";

export { isAllowedVertexOrigin, vertexAllowedOrigin };

/** Required body `anthropic_version` field for Vertex AI `rawPredict` / `streamRawPredict`. */
export const ANTHROPIC_VERTEX_VERSION = "vertex-2023-10-16";

export interface AnthropicVertexEndpoint {
  project: string;
  location: string;
}

type AnthropicVertexEndpointConfig = {
  project?: string;
  location?: string;
};

/**
 * Resolve and validate the GCP project and Vertex AI location for Claude on Vertex AI.
 *
 * Vertex AI Express Mode (`project: "auto"` + API key) does not support third-party partner
 * publishers such as Anthropic, so a concrete project ID and valid Vertex location are always
 * required before any credential is minted.
 */
export function selectAnthropicVertexEndpoint(
  provider: AnthropicVertexEndpointConfig,
  env: NodeJS.ProcessEnv = process.env,
): AnthropicVertexEndpoint {
  const configuredProject = provider.project?.trim() || undefined;
  if (configuredProject?.toLowerCase() === VERTEX_PROJECT_AUTO) {
    throw new Error(
      'Claude on Vertex AI does not support project "auto"; set provider.project to a Google Cloud project ID.',
    );
  }
  const project = configuredProject
    || env.ANTHROPIC_VERTEX_PROJECT_ID?.trim()
    || env.GOOGLE_CLOUD_PROJECT?.trim()
    || env.GCLOUD_PROJECT?.trim()
    || undefined;
  if (!project) {
    throw new Error(
      "Claude on Vertex AI requires a Google Cloud project ID (provider.project, ANTHROPIC_VERTEX_PROJECT_ID, GOOGLE_CLOUD_PROJECT, or GCLOUD_PROJECT).",
    );
  }
  if (project.toLowerCase() === VERTEX_PROJECT_AUTO) {
    throw new Error(
      'Claude on Vertex AI does not support project "auto"; set a concrete Google Cloud project ID.',
    );
  }

  const location = provider.location?.trim()
    || env.CLOUD_ML_REGION?.trim()
    || env.GOOGLE_CLOUD_LOCATION?.trim()
    || undefined;
  if (!location) {
    throw new Error(
      "Claude on Vertex AI requires a Vertex AI location (provider.location, CLOUD_ML_REGION, or GOOGLE_CLOUD_LOCATION).",
    );
  }
  const locationError = googleVertexLocationConfigError(location);
  if (locationError) throw new Error(locationError);

  return { project, location };
}

/**
 * Build the Vertex AI Anthropic inference URL after validating model ID, project, and location.
 */
export function anthropicVertexInferenceUrl(
  endpoint: AnthropicVertexEndpoint,
  modelId: string,
  stream: boolean,
): string {
  const modelError = vertexModelPathError(modelId);
  if (modelError) throw new Error(modelError);
  const project = endpoint.project.trim();
  if (!project || project.toLowerCase() === VERTEX_PROJECT_AUTO) {
    throw new Error("Claude on Vertex AI requires a concrete Google Cloud project ID.");
  }
  const locationError = googleVertexLocationConfigError(endpoint.location);
  if (locationError) throw new Error(locationError);
  const host = vertexHostForLocation(endpoint.location);
  const method = stream ? "streamRawPredict" : "rawPredict";
  return `https://${host}/v1/projects/${encodeURIComponent(project)}/locations/${endpoint.location}/publishers/anthropic/models/${modelId}:${method}`;
}
