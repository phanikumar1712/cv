/**
 * Optional Firebase Web (client) SDK integration.
 *
 * Only imported when VITE_FIREBASE_API_KEY is set — the frontend must never
 * contain Firebase *Admin* credentials (those live server-side only).
 *
 * The web SDK's push notifications need a service worker; for the college
 * demo we use onMessage (foreground) plus the backend's polling endpoint as a
 * reliable fallback, so the dashboard is always populated.
 */
import { initializeApp } from "firebase/app";
import { getMessaging, onMessage } from "firebase/messaging";

const app = initializeApp({
  apiKey: import.meta.env.VITE_FIREBASE_API_KEY,
  authDomain: import.meta.env.VITE_FIREBASE_AUTH_DOMAIN,
  databaseURL: import.meta.env.VITE_FIREBASE_DATABASE_URL,
  projectId: import.meta.env.VITE_FIREBASE_PROJECT_ID,
  storageBucket: import.meta.env.VITE_FIREBASE_STORAGE_BUCKET,
  messagingSenderId: import.meta.env.VITE_FIREBASE_MESSAGING_SENDER_ID,
  appId: import.meta.env.VITE_FIREBASE_APP_ID,
});

const messaging = getMessaging(app);

/**
 * Subscribe to foreground FCM messages for the configured topic subscription
 * (topic subscription itself happens server-side via the Admin SDK send).
 *
 * @param {(cases: any[]) => void} onCases state setter from HospitalDashboard
 */
export function listenForAlerts(onCases) {
  onMessage(messaging, (payload) => {
    const data = payload.data || {};
    // Pushes carry only the summary; hydrate from the mock-cases endpoint so
    // the dashboard renders the full case without duplicating state.
    import("./api")
      .then(({ fetchMockCases }) => fetchMockCases())
      .then((cases) => onCases(cases))
      .catch(() => {});
  });
}
