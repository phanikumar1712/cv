import PredictionBreakdown from "./PredictionBreakdown";

/**
 * Step 2 (final): show the classification result.
 * Language note: "Detected injury (AI-assisted)" — never "AI diagnosis".
 */
export default function PredictionResult({
  result,
  previewUrl,
  topPredictions = [],
  onBack,
}) {
  const confidencePct = Math.round(result.confidence * 100);
  const lowConfidence = confidencePct < 50;

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-lg font-semibold">Classification Result</h2>
        <span className="rounded-full bg-sky-50 px-2.5 py-0.5 text-xs font-medium text-sky-700">
          AI-assisted
        </span>
      </div>

      <div className="mt-4 flex flex-col gap-4 sm:flex-row sm:items-center">
        {previewUrl && (
          <img
            src={previewUrl}
            alt="Analyzed injury"
            className="h-32 w-32 shrink-0 rounded-lg border border-slate-200 object-cover"
          />
        )}
        <div className="min-w-0">
          <p className="text-sm text-slate-500">Detected Injury</p>
          <p className="text-2xl font-semibold capitalize text-slate-900">
            {result.injury_type}
          </p>
          <div className="mt-2 flex items-center gap-3">
            <div className="h-2 w-40 overflow-hidden rounded-full bg-slate-200">
              <div
                className="h-full rounded-full bg-sky-500"
                style={{ width: `${confidencePct}%` }}
              />
            </div>
            <span className="text-sm font-medium text-slate-700">
              Confidence: {confidencePct}%
            </span>
          </div>
        </div>
      </div>

      {lowConfidence && (
        <p className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
          Low confidence — this image may not match any class well. Consider re-uploading a
          clearer, well-lit image.
        </p>
      )}

      <PredictionBreakdown predictions={topPredictions} />

      <p className="mt-4 text-xs text-slate-400">
        Model confidence is not medical severity. This is a classification result
        only — no severity or patient details are included.
      </p>

      <div className="mt-5 flex gap-3">
        <button
          type="button"
          onClick={onBack}
          className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-slate-700"
        >
          Analyze another image
        </button>
      </div>
    </section>
  );
}