import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://localhost:8000",
  timeout: 30000,
});

/**
 * Classify an injury image (MobileNetV2 model via FastAPI).
 * @param {File} file the selected image file
 * @returns {Promise<{injury_type: string, confidence: number,
 *                    top_predictions: {injury_type: string, confidence: number}[]}>}
 */
export async function classifyInjury(file) {
  const formData = new FormData();
  formData.append("file", file);

  const { data } = await api.post("/api/classify-injury", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  // { injury_type, confidence, top_predictions } — AI-assisted hint, NOT a diagnosis
  return data;
}

/**
 * Local-dev mechanism: poll cases received in mock notification mode
 * (used by the hospital dashboard when Firebase is not configured).
 */
export async function fetchMockCases() {
  const { data } = await api.get("/api/mock-cases");
  return data.cases;
}
