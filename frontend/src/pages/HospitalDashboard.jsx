import { useEffect, useRef, useState } from "react";
import HospitalNotification from "../components/HospitalNotification";
import { fetchMockCases } from "../services/api";

const NOT_PROVIDED = "Not provided";

/** Case fields are optional on the wire — show a placeholder instead of blank. */
function show(value) {
  return value === null || value === undefined || value === "" ? NOT_PROVIDED : value;
}

function CaseSkeleton() {
  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2" aria-hidden="true">
      {[0, 1].map((i) => (
        <div key={i} className="rounded-2xl border border-slate-200 bg-white p-5">
          <div className="flex items-center justify-between">
            <div className="h-4 w-32 animate-pulse rounded bg-slate-200" />
            <div className="h-5 w-24 animate-pulse rounded-full bg-slate-200" />
          </div>
          <div className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3">
            {[0, 1, 2, 3].map((j) => (
              <div key={j} className="space-y-1.5">
                <div className="h-2.5 w-16 animate-pulse rounded bg-slate-200" />
                <div className="h-3 w-24 animate-pulse rounded bg-slate-200" />
              </div>
            ))}
          </div>
          <div className="mt-5 h-8 w-28 animate-pulse rounded-lg bg-slate-200" />
        </div>
      ))}
    </div>
  );
}

/**
 * Hospital Emergency Dashboard.
 *
 * Two receive modes:
 *  1. Firebase configured (VITE_FIREBASE_API_KEY present) -> subscribe to the
 *     FCM topic via the web SDK and receive pushes. (See src/services/firebase.js)
 *  2. Otherwise -> poll the backend's mock-case endpoint every 5 s, so the
 *     full demo works locally with zero Firebase setup.
 *
 * The dashboard does NOT infer severity — it renders the responder-confirmed
 * value. Model confidence is displayed as "AI-assisted" info only.
 */
export default function HospitalDashboard() {
  const [cases, setCases] = useState([]);
  const [mode, setMode] = useState("connecting");
  const [selected, setSelected] = useState(null);
  const [loaded, setLoaded] = useState(false);
  const pollRef = useRef(null);
  const isFirebaseConfigured = Boolean(import.meta.env.VITE_FIREBASE_API_KEY);

  // Local demo mode: poll mock cases every 5 s.
  useEffect(() => {
    if (!isFirebaseConfigured) {
      setMode("local-mock");
      const load = () =>
        fetchMockCases()
          .then((c) => {
            setCases(c);
            setLoaded(true);
          })
          .catch(() => setLoaded(true));
      load();
      pollRef.current = setInterval(load, 5000);
      return () => clearInterval(pollRef.current);
    }
  }, [isFirebaseConfigured]);

  // Firebase mode: try the web-SDK push path first; fall back to polling the
  // same mock-case endpoint the local demo uses (works behind `vite dev` too).
  useEffect(() => {
    if (isFirebaseConfigured) {
      import("../services/firebase")
        .then(({ listenForAlerts }) => listenForAlerts(setCases))
        .catch(() => {
          setMode("local-mock");
          const load = () =>
            fetchMockCases()
              .then((c) => {
                setCases(c);
                setLoaded(true);
              })
              .catch(() => setLoaded(true));
          load();
          pollRef.current = setInterval(load, 5000);
        });
    }
  }, [isFirebaseConfigured]);

  return (
    <main className="mx-auto max-w-5xl px-4 py-8">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-2xl font-bold">Hospital Emergency Dashboard</h1>
        <span
          className={`rounded-full px-3 py-1 text-xs font-medium ${
            mode === "firebase"
              ? "bg-emerald-100 text-emerald-700"
              : mode === "local-mock"
                ? "bg-amber-100 text-amber-700"
                : "bg-slate-200 text-slate-600"
          }`}
        >
          {mode === "firebase"
            ? "Firebase FCM connected"
            : mode === "local-mock"
              ? "Local mock mode (no Firebase)"
              : "Connecting…"}
        </span>
      </div>

      <section className="mt-6">
        {!loaded ? (
          <CaseSkeleton />
        ) : cases.length === 0 ? (
          <div className="rounded-2xl border-2 border-dashed border-slate-300 p-12 text-center">
            <span className="text-3xl" aria-hidden="true">
              🏥
            </span>
            <h2 className="mt-3 text-sm font-semibold text-slate-700">
              No incoming patients
            </h2>
            <p className="mx-auto mt-1 max-w-sm text-sm text-slate-500">
              Waiting for pre-briefings. This page refreshes automatically every 5
              seconds — send a classified case from the Responder page to see it
              here.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {cases.map((c) => (
              <HospitalNotification
                key={c.case_id}
                caseItem={c}
                onView={setSelected}
              />
            ))}
          </div>
        )}
      </section>

      {selected && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
          onClick={() => setSelected(null)}
        >
          <div
            className="w-full max-w-lg rounded-2xl bg-white p-6 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <h2 className="text-lg font-bold">Case Detail</h2>
            <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
              <div><dt className="text-xs text-slate-500">Patient ID</dt><dd className="font-semibold">{show(selected.patient_id)}</dd></div>
              <div><dt className="text-xs text-slate-500">Patient Name</dt><dd className="font-semibold">{show(selected.patient_name)}</dd></div>
              <div><dt className="text-xs text-slate-500">Age</dt><dd className="font-semibold">{show(selected.age)}</dd></div>
              <div><dt className="text-xs text-slate-500">Blood Group</dt><dd className="font-semibold">{show(selected.blood_group)}</dd></div>
              <div><dt className="text-xs text-slate-500">Injury (AI-assisted)</dt><dd className="font-semibold capitalize">{selected.injury_type}</dd></div>
              <div><dt className="text-xs text-slate-500">Confidence</dt><dd className="font-semibold">{Math.round((selected.confidence || 0) * 100)}%</dd></div>
              <div><dt className="text-xs text-slate-500">Severity</dt><dd className="font-semibold capitalize">{show(selected.severity)}</dd></div>
              <div><dt className="text-xs text-slate-500">Condition</dt><dd className="font-semibold capitalize">{show(selected.condition)}</dd></div>
              <div className="col-span-2"><dt className="text-xs text-slate-500">Location</dt><dd className="font-semibold">{show(selected.location)}</dd></div>
              <div><dt className="text-xs text-slate-500">ETA</dt><dd className="font-semibold">{selected.eta_minutes === null || selected.eta_minutes === undefined ? NOT_PROVIDED : `${selected.eta_minutes} min`}</dd></div>
              <div><dt className="text-xs text-slate-500">Responder</dt><dd className="font-semibold">{show(selected.responder_id)}</dd></div>
            </dl>
            <button
              type="button"
              onClick={() => setSelected(null)}
              className="mt-5 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700"
            >
              Close
            </button>
          </div>
        </div>
      )}
    </main>
  );
}
