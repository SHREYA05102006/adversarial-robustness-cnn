import type { AttackId, ConcreteDefenseId, DefenseModeId, ModelId } from '../data/experimentData';

export const BACKEND_BASE_URL = 'http://127.0.0.1:8000';

export interface HealthResponse {
  status: 'ok' | 'degraded';
  device: string;
  cuda_available: boolean;
  loaded_models: string[];
  load_errors: Record<string, string>;
}

export interface PredictResponse {
  model: ModelId;
  device: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface PredictionResult {
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface FgsmAttackResponse {
  model: ModelId;
  device: string;
  attack: 'FGSM';
  epsilon: number;
  label_used: string;
  label_source: 'ground_truth' | 'pseudo_label';
  clean_prediction: PredictionResult;
  adversarial_prediction: PredictionResult;
  adversarial_image_base64: string;
}

export interface PgdAttackResponse {
  model: ModelId;
  device: string;
  attack: 'PGD';
  epsilon: number;
  alpha: number;
  steps: number;
  random_start: boolean;
  max_linf_delta: number;
  label_used: string;
  label_source: 'ground_truth' | 'pseudo_label';
  clean_prediction: PredictionResult;
  adversarial_prediction: PredictionResult;
  adversarial_image_base64: string;
}

export async function checkBackendHealth(): Promise<HealthResponse> {
  let response: Response;
  try {
    response = await fetch(`${BACKEND_BASE_URL}/health`);
  } catch {
    throw new Error(
      `Cannot reach FastAPI backend at ${BACKEND_BASE_URL}. Ensure uvicorn is running.`
    );
  }

  if (!response.ok) {
    throw new Error(`Health check failed with HTTP ${response.status}`);
  }

  return response.json() as Promise<HealthResponse>;
}

export async function predictCleanImage(
  modelName: ModelId,
  imageBlob: Blob,
  filename = 'input.png'
): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append('model_name', modelName);
  formData.append('file', imageBlob, filename);

  let response: Response;
  try {
    response = await fetch(`${BACKEND_BASE_URL}/api/predict`, {
      method: 'POST',
      body: formData,
    });
  } catch {
    throw new Error(
      `Backend unavailable at ${BACKEND_BASE_URL}. Start the FastAPI server to run live PyTorch inference.`
    );
  }

  if (!response.ok) {
    let detail = `Prediction failed (HTTP ${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // Ignore JSON parse errors on non-JSON error responses
    }
    throw new Error(detail);
  }

  return response.json() as Promise<PredictResponse>;
}

export async function runFgsmAttack(
  modelName: ModelId,
  imageBlob: Blob,
  trueLabel?: string,
  filename = 'input.png'
): Promise<FgsmAttackResponse> {
  const formData = new FormData();
  formData.append('model_name', modelName);
  formData.append('file', imageBlob, filename);
  if (trueLabel) {
    formData.append('true_label', trueLabel);
  }

  let response: Response;
  try {
    response = await fetch(`${BACKEND_BASE_URL}/api/attack/fgsm`, {
      method: 'POST',
      body: formData,
    });
  } catch {
    throw new Error(
      `Backend unavailable at ${BACKEND_BASE_URL}. Start the FastAPI server to run live PyTorch FGSM.`
    );
  }

  if (!response.ok) {
    let detail = `FGSM attack failed (HTTP ${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // Ignore JSON parse errors
    }
    throw new Error(detail);
  }

  return response.json() as Promise<FgsmAttackResponse>;
}

export async function runPgdAttack(
  modelName: ModelId,
  imageBlob: Blob,
  trueLabel?: string,
  filename = 'input.png'
): Promise<PgdAttackResponse> {
  const formData = new FormData();
  formData.append('model_name', modelName);
  formData.append('file', imageBlob, filename);
  if (trueLabel) {
    formData.append('true_label', trueLabel);
  }

  let response: Response;
  try {
    response = await fetch(`${BACKEND_BASE_URL}/api/attack/pgd`, {
      method: 'POST',
      body: formData,
    });
  } catch {
    throw new Error(
      `Backend unavailable at ${BACKEND_BASE_URL}. Start the FastAPI server to run live PyTorch PGD-10.`
    );
  }

  if (!response.ok) {
    let detail = `PGD-10 attack failed (HTTP ${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // Ignore JSON parse errors
    }
    throw new Error(detail);
  }

  return response.json() as Promise<PgdAttackResponse>;
}

export interface PipelineRunResponse {
  model: ModelId;
  device: string;
  attack: AttackId;
  requested_defense: DefenseModeId;
  resolved_defense: ConcreteDefenseId | 'None';
  defense_latency_ms: number;
  label_used: string;
  label_source: 'ground_truth' | 'pseudo_label';
  clean_prediction: PredictionResult;
  adversarial_prediction: PredictionResult | null;
  defended_prediction: PredictionResult;
  adversarial_image_base64: string | null;
  defended_image_base64: string;
}

export async function runDefensePipeline(
  modelName: ModelId,
  imageBlob: Blob,
  attack: AttackId,
  defense: DefenseModeId,
  trueLabel?: string,
  filename = 'input.png'
): Promise<PipelineRunResponse> {
  const formData = new FormData();
  formData.append('model_name', modelName);
  formData.append('file', imageBlob, filename);
  formData.append('attack', attack);
  formData.append('defense', defense);
  if (trueLabel) {
    formData.append('true_label', trueLabel);
  }

  let response: Response;
  try {
    response = await fetch(`${BACKEND_BASE_URL}/api/pipeline/run`, {
      method: 'POST',
      body: formData,
    });
  } catch {
    throw new Error(
      `Backend unavailable at ${BACKEND_BASE_URL}. Start the FastAPI server to run the live PyTorch pipeline.`
    );
  }

  if (!response.ok) {
    let detail = `Pipeline failed (HTTP ${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // Ignore JSON parse errors
    }
    throw new Error(detail);
  }

  return response.json() as Promise<PipelineRunResponse>;
}
