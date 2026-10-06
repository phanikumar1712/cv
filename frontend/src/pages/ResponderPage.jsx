import { useState } from "react";
import ImageUploader from "../components/ImageUploader";
import PredictionResult from "../components/PredictionResult";
import Toast from "../components/Toast";

const STEPS = ["Upload & Analyze", "Verify Result"];

/**
 * Responder flow: upload an injury image, then review the AI-assisted
 * classification.
 *
 * Classification only — there is no send/pre-brief step and no submission to
 * the hospital from this page. The backend still exposes POST /api/prebrief and
 * GET /api/mock-cases; they are simply not called here.
 */
export default function ResponderPage() {
  const [step, setStep] = useState(1);
  const [prediction, setPrediction] = useState(null);
  const [toast, setToast] = useState(null);

  function handleAnalyzed({ injury_type, confidence, previewUrl, top_predictions }) {
    setPrediction({
      injury_type,
      confidence,
      previewUrl,
      topPredictions: top_predictions || [],
    });
    setStep(2);
  }

  function reset() {
    setStep(1);
    setPrediction(null);
    setToast(null);
  }

  return (
    <main className="mx-auto max-w-3xl px-4 py-8">
      <h1 className="text-2xl font-bold">Responder</h1>

      {/* progress indicator */}
      <ol className="mt-4 flex flex-wrap gap-2 text-xs">
        {STEPS.map((label, i) => {
          const n = i + 1;
          const active = n === step;
          const done = n < step;
          return (
            <li
              key={label}
              aria-current={active ? "step" : undefined}
              className={`rounded-full px-3 py-1 font-medium transition ${
                active
                  ? "bg-sky-600 text-white"
                  : done
                    ? "bg-emerald-100 text-emerald-700"
                  : "bg-slate-200 text-slate-500"
              }`}
            >
              {n}. {label}
            </li>
          );
        })}
      </ol>

      <div className="mt-6 space-y-6">
        {step === 1 && (
          <ImageUploader
            onAnalyzed={handleAnalyzed}
            onError={(message) => setToast({ variant: "error", message })}
          />
        )}

        {step === 2 && prediction && (
          <PredictionResult
            result={prediction}
            previewUrl={prediction.previewUrl}
            topPredictions={prediction.topPredictions}
            onBack={reset}
          />
        )}
      </div>

      <Toast toast={toast} onDismiss={() => setToast(null)} />
    </main>
  );
}