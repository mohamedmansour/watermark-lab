import { WebUIElement, observable } from "@microsoft/webui-framework";

interface TokenAnalysis {
  index: number;
  text: string;
  token_id: number;
  analyzed: boolean;
  is_green: boolean;
  detail: string;
}

interface DetectResponse {
  detected: boolean;
  z_score: number;
  p_value: number;
  confidence: number;
  observed_green_ratio: number;
  expected_green_ratio: number;
  analyzed_tokens: number;
  green_tokens: number;
  threshold: number;
  key_fingerprint: string;
  tokens: TokenAnalysis[];
}

export class DetectPage extends WebUIElement {
  @observable isLoading = false;
  @observable hasResult = false;
  @observable detected = false;
  @observable errorMessage = "";
  @observable verdictLabel = "Awaiting analysis";
  @observable confidenceLabel = "N/A";
  @observable zScore = 0;
  @observable zScoreLabel = "N/A";
  @observable thresholdLabel = "4.00";
  @observable observedPercent = 0;
  @observable observedRatioLabel = "N/A";
  @observable expectedRatioLabel = "25.0%";
  @observable analyzedTokenLabel = "N/A";
  @observable greenTokenLabel = "N/A";
  @observable pValueLabel = "N/A";
  @observable keyFingerprint = "N/A";
  @observable tokens: TokenAnalysis[] = [];

  textInput!: HTMLTextAreaElement;
  keyInput!: HTMLInputElement;

  loadExample(): void {
    this.textInput.value =
      "The quiet infrastructure of trust is rarely visible, yet it shapes every decision made above it.";
  }

  reset(): void {
    this.textInput.value = "";
    this.hasResult = false;
    this.errorMessage = "";
    this.tokens = [];
    this.verdictLabel = "Awaiting analysis";
  }

  async detect(): Promise<void> {
    const text = this.textInput.value;
    const secretKey = this.keyInput.value.trim();
    if (!text.trim() || !secretKey) {
      this.errorMessage = "Text and the matching secret key are required.";
      return;
    }

    this.isLoading = true;
    this.errorMessage = "";
    try {
      const response = await fetch("/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, secret_key: secretKey }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? "Detection failed.");
      const result = payload as DetectResponse;
      this.detected = result.detected;
      this.verdictLabel = result.detected ? "Watermark detected" : "Not detected";
      this.confidenceLabel = `${(result.confidence * 100).toFixed(2)}%`;
      this.zScore = result.z_score;
      this.zScoreLabel = result.z_score.toFixed(2);
      this.thresholdLabel = result.threshold.toFixed(2);
      this.observedPercent = result.observed_green_ratio * 100;
      this.observedRatioLabel = `${this.observedPercent.toFixed(1)}%`;
      this.expectedRatioLabel = `${(result.expected_green_ratio * 100).toFixed(1)}%`;
      this.analyzedTokenLabel = String(result.analyzed_tokens);
      this.greenTokenLabel = String(result.green_tokens);
      this.pValueLabel =
        result.p_value < 0.0001 ? result.p_value.toExponential(2) : result.p_value.toFixed(4);
      this.keyFingerprint = result.key_fingerprint;
      this.tokens = result.tokens;
      this.hasResult = true;
    } catch (error) {
      this.errorMessage =
        error instanceof Error ? error.message : "Detection failed.";
    } finally {
      this.isLoading = false;
    }
  }
}

DetectPage.define("detect-page");
