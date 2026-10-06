/** 
 * Catch-all page shown when no route matches.
 * The fallback route in main.jsx links back to "/".
 */
export default function NotFound() {
  return (
    <main className="mx-auto max-w-5xl px-4 py-8 text-center">
      <h1 className="text-4xl font-bold text-slate-800">404</h1>
      <p className="mt-3 text-slate-500">
        This page could not be found.
      </p>
      <a
        href="/"
        className="mt-4 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700"
      >
        Go back to the Responder page
      </a>
    </main>
  );
}
