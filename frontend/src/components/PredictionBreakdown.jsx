/**
 * Ranked classifier output.
 *
 * Shows the runner-up classes instead of presenting one label as certain — the
 * model's own uncertainty is visible. Percentages are softmax confidences, NOT
 * medical severity; the copy below the bars says so explicitly.
 */
export default function PredictionBreakdown({ predictions = [] }) {
  if (!predictions.length) return null;

  return (
    <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          Classifier ranking
        </h3>
        <span className="text-xs text-slate-400">AI-assisted</span>
      </div>

      <ul className="mt-3 space-y-2.5">
        {predictions.map((p, i) => {
          const pct = Math.round(p.confidence * 100);
          const isTop = i === 0;
          return (
            <li key={p.injury_type}>
              <div className="flex items-center justify-between gap-3 text-sm">
                <span
                  className={`truncate ${isTop ? "font-semibold text-slate-900" : "text-slate-600"}`}
                >
                  {p.injury_type}
                </span>
                <span
                  className={`tabular-nums ${isTop ? "font-semibold text-slate-900" : "text-slate-500"}`}
                >
                  {pct}%
                </span>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className={`h-full rounded-full ${isTop ? "bg-sky-500" : "bg-slate-400"}`}
                  style={{ width: `${pct}%` }}
                />
              </div>
            </li>
          );
        })}
      </ul>

      <p className="mt-3 text-xs leading-relaxed text-slate-500">
        These are the classifier&apos;s ranked guesses, not a diagnosis. A low top
        score means the image may not match any class well.
      </p>
    </div>
  );
}