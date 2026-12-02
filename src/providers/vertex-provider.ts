import type { OcxProviderConfig } from "../types";
import { effectiveGoogleMode } from "./registry";
import { isAnthropicVertexAdapter, isAnthropicWireAdapter } from "./vertex-origin";

export { isAnthropicVertexAdapter, isAnthropicWireAdapter, isAllowedVertexOrigin, vertexAllowedOrigin } from "./vertex-origin";

export type VertexPublisher = "google" | "anthropic";

export function isAnthropicVertexProvider(
  provider: Pick<OcxProviderConfig, "adapter"> | undefined,
): boolean {
  return isAnthropicVertexAdapter(provider?.adapter);
}

export function isGoogleVertexProvider(
  providerName: string,
  provider: Pick<OcxProviderConfig, "adapter" | "googleMode">,
): boolean {
  return provider.adapter === "google" && effectiveGoogleMode(providerName, provider) === "vertex";
}

/** Whether a provider row uses Google Cloud Vertex AI ADC / service-account credentials. */
export function isVertexAdcProvider(
  providerName: string,
  provider: Pick<OcxProviderConfig, "adapter" | "googleMode">,
): boolean {
  return isAnthropicVertexProvider(provider) || isGoogleVertexProvider(providerName, provider);
}

/** Vertex Model Garden publisher segment for a Vertex provider row, or undefined for non-Vertex rows. */
export function vertexPublisherForProvider(
  providerName: string,
  provider: Pick<OcxProviderConfig, "adapter" | "googleMode">,
): VertexPublisher | undefined {
  if (isAnthropicVertexProvider(provider)) return "anthropic";
  if (isGoogleVertexProvider(providerName, provider)) return "google";
  return undefined;
}
