/**
 * One incoming pre-brief on the hospital dashboard.
 *
 * Case fields are optional on the wire (a pre-brief may carry only the
 * classification), so every value is rendered through `show()` which shows
 * "Not provided" for missing data rather than blank space or "null".
 */

const NOT_PROVIDED = "Not provided";

function show(value) {
  return value === null || value === undefined || value === "" ? NOT_PROVIDED : value;
}

export default function HospitalNotification({ caseItem, onView }) {
  const severityStyles = {
    high: "bg-red-100 text-red-800 border-red-200",
    medium: "bg-amber-100 text-amber-800 border-amber-200",
    low: "bg-emerald-100 text-emerald-800 border-emerald-200",
  };
  const severity = caseItem.severity;

  return (
    <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-semibold">Incoming Patient</h3>
        <span
          className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold capitalize ${
            severityStyles[severity] || "bg-slate-100 text-slate-700 border-slate-200"
          }`}
        >
          Severity: {show(severity)}
        </span>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
        <div>
          <dt className="text-xs text-slate-500">Patient ID</dt>
          <dd className="font-medium">{show(caseItem.patient_id)}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Injury (AI-assisted)</dt>
          <dd className="font-medium capitalize">{caseItem.injury_type}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Confidence</dt>
          <dd className="font-medium">{Math.round((caseItem.confidence || 0) * 100)}%</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Condition</dt>
          <dd className="font-medium capitalize">{show(caseItem.condition)}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Blood Group</dt>
          <dd className="font-medium">{show(caseItem.blood_group)}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">ETA</dt>
          <dd className="font-medium">
            {caseItem.eta_minutes === null || caseItem.eta_minutes === undefined
              ? NOT_PROVIDED
              : `${caseItem.eta_minutes} minutes`}
          </dd>
        </div>
        <div className="col-span-2">
          <dt className="text-xs text-slate-500">Location</dt>
          <dd className="font-medium">{show(caseItem.location)}</dd>
        </div>
      </dl>

      <p className="mt-2 text-xs text-slate-400">
        Received {new Date(caseItem.received_at).toLocaleString()} · Responder{" "}
        {show(caseItem.responder_id)}
      </p>

      <button
        type="button"
        onClick={() => onView(caseItem)}
        className="mt-3 rounded-lg bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-700"
      >
        View Case
      </button>
    </article>
  );
}