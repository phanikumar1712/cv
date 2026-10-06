import { useRef, useState } from "react";
import { classifyInjury } from "../services/api";

/**
 * Step 1: choose an injury image and send it for classification.
 *
 * Shows a skeleton while the model runs (CPU inference takes a few seconds) so
 * the wait is legible instead of looking frozen.
 */
export default function ImageUploader({ onAnalyzed, onError }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragging, setDragging] = useState(false);

  function select(selected) {
    setError(null);
    if (!selected) return;
    if (!selected.type.startsWith("image/")) {
      setError("Please choose an image file (JPEG, PNG, WEBP or BMP).");
      onError?.("Please choose an image file (JPEG, PNG, WEBP or BMP).");
      return;
    }
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  }

  async function handleAnalyze() {
    if (!file) {
      setError("Choose an image first.");
      onError?.("Choose an image first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const result = await classifyInjury(file);
      onAnalyzed({ file, previewUrl, ...result });
    } catch (err) {
      const detail = err.response?.data?.detail;
      const message =
        typeof detail === "string"
          ? detail
          : "Could not analyze the image. Is the backend running?";
      setError(message);
      onError?.(message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <h2 className="text-lg font-semibold">Upload Injury Image</h2>
      <p className="mt-1 text-sm text-slate-500">
        AI-assisted injury classification — the result is a hint, not a diagnosis.
      </p>

      <div className="mt-4 flex flex-col items-center gap-4 sm:flex-row sm:items-start">
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={loading}
          className="rounded-lg border border-slate-300 bg-slate-50 px-4 py-2 text-sm font-medium transition hover:bg-slate-100 disabled:opacity-50"
        >
          Choose Image
        </button>
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp"
          className="hidden"
          onChange={(e) => select(e.target.files?.[0])}
        />

        {previewUrl ? (
          <img
            src={previewUrl}
            alt="Selected injury"
            className="h-40 w-40 shrink-0 rounded-lg border border-slate-200 object-cover"
          />
        ) : (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              select(e.dataTransfer.files?.[0]);
            }}
            className={`flex h-40 w-40 flex-col items-center justify-center gap-1 rounded-lg border-2 border-dashed text-center text-xs transition ${
              dragging
                ? "border-sky-400 bg-sky-50 text-sky-700"
                : "border-slate-300 text-slate-400"
            }`}
          >
            <span className="text-2xl leading-none" aria-hidden="true">
              ⬆
            </span>
            <span className="px-2">Drop an image here, or use Choose Image</span>
          </div>
        )}
      </div>

      {error && (
        <p className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
          {error}
        </p>
      )}

      <button
        type="button"
        onClick={handleAnalyze}
        disabled={loading}
        className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 font-medium text-white transition hover:bg-sky-700 disabled:opacity-60 sm:w-auto"
      >
        {loading && (
          <span
            aria-hidden="true"
            className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white"
          />
        )}
        {loading ? "Analyzing image…" : "Analyze Injury"}
      </button>

      {loading && (
        <div className="mt-4 space-y-2" aria-hidden="true">
          <div className="h-3 w-2/3 animate-pulse rounded bg-slate-200" />
          <div className="h-3 w-1/2 animate-pulse rounded bg-slate-200" />
          <div className="h-3 w-5/6 animate-pulse rounded bg-slate-200" />
        </div>
      )}

      {loading && (
        <p className="sr-only" role="status">
          Analyzing the image with the classification model. This can take a few
          seconds.
        </p>
      )}
    </section>
  );
}