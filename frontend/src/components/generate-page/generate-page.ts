import { WebUIElement, observable } from "@microsoft/webui-framework";

interface GenerateResponse {
  text: string;
  model: string;
  generated_tokens: number;
  green_fraction: number;
  logit_bias: number;
}

export class GeneratePage extends WebUIElement {
  @observable isLoading = false;
  @observable hasOutput = false;
  @observable generatedText = "";
  @observable errorMessage = "";
  @observable temperature = 0.8;
  @observable maxTokens = 96;
  @observable keyToggleLabel = "Show";
  @observable copyLabel = "Copy";
  @observable modelName = "distilgpt2";
  @observable greenFractionLabel = "25%";
  @observable logitBiasLabel = "+2.0";
  @observable generatedTokenLabel = "N/A";

  promptInput!: HTMLTextAreaElement;
  secretInput!: HTMLInputElement;

  loadExample(): void {
    this.promptInput.value =
      "In a near future where every digital artifact carries a traceable origin,";
  }

  reset(): void {
    this.promptInput.value = "";
    this.generatedText = "";
    this.errorMessage = "";
    this.hasOutput = false;
    this.generatedTokenLabel = "N/A";
  }

  generateKey(): void {
    const bytes = crypto.getRandomValues(new Uint8Array(18));
    this.secretInput.value = Array.from(bytes, (value) =>
      value.toString(16).padStart(2, "0"),
    ).join("");
  }

  toggleKeyVisibility(): void {
    const showing = this.secretInput.type === "text";
    this.secretInput.type = showing ? "password" : "text";
    this.keyToggleLabel = showing ? "Show" : "Hide";
  }

  onTemperature(event: Event): void {
    this.temperature = Number((event.target as HTMLInputElement).value);
  }

  onMaxTokens(event: Event): void {
    this.maxTokens = Number((event.target as HTMLInputElement).value);
  }

  async generate(): Promise<void> {
    const prompt = this.promptInput.value.trim();
    const secretKey = this.secretInput.value.trim();
    if (!prompt || !secretKey) {
      this.errorMessage = "A prompt and secret key are required.";
      return;
    }

    this.isLoading = true;
    this.errorMessage = "";
    try {
      const response = await fetch("/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          secret_key: secretKey,
          max_tokens: this.maxTokens,
          temperature: this.temperature,
          top_p: 0.95,
        }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? "Generation failed.");
      const result = payload as GenerateResponse;
      this.generatedText = result.text;
      this.modelName = result.model;
      this.greenFractionLabel = `${Math.round(result.green_fraction * 100)}%`;
      this.logitBiasLabel = `+${result.logit_bias.toFixed(1)}`;
      this.generatedTokenLabel = String(result.generated_tokens);
      this.hasOutput = true;
    } catch (error) {
      this.errorMessage =
        error instanceof Error ? error.message : "Generation failed.";
    } finally {
      this.isLoading = false;
    }
  }

  async copyOutput(): Promise<void> {
    if (!this.generatedText) return;
    try {
      await navigator.clipboard.writeText(this.generatedText);
      this.copyLabel = "Copied";
      window.setTimeout(() => {
        this.copyLabel = "Copy";
      }, 1400);
    } catch {
      this.copyLabel = "Blocked";
      this.errorMessage =
        "Clipboard access was denied by the browser. Select and copy the text manually.";
    }
  }
}

GeneratePage.define("generate-page");
