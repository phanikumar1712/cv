import { useEffect } from "react";

/**
 * Non-blocking toast notification.
 *
 * Used for success/error feedback so the responder never loses the current step
 * to an inline error box. Rendered in an aria-live region so screen readers
 * announce it, and auto-dismisses (errors linger longer than confirmations).
 */

const VARIANTS = {
  error: {
    wrap: "border-red-200 bg-red-50 text-red-900",
    icon: "!",
    iconWrap: "bg-red-100 text-red-700",
    role: "alert",
  },
  success: {
    wrap: "border-emerald-200 bg-emerald-50 text-emerald-900",
    icon: "✓",
    iconWrap: "bg-emerald-100 text-emerald-700",
    role: "status",
  },
  info: {
    wrap: "border-sky-200 bg-sky-50 text-sky-900",
    icon: "i",
    iconWrap: "bg-sky-100 text-sky-700",
    role: "status",
  },
};

const DISMISS_MS = { error: 8000, success: 4500, info: 5000 };

export default function Toast({ toast, onDismiss }) {
  useEffect(() => {
    if (!toast) return undefined;
    const ms = DISMISS_MS[toast.variant] || DISMISS_MS.info;
    const timer = setTimeout(() => onDismiss?.(), ms);
    return () => clearTimeout(timer);
  }, [toast, onDismiss]);

  if (!toast) return null;
  const v = VARIANTS[toast.variant] || VARIANTS.info;

  return (
    <div
      className="pointer-events-none fixed inset-x-0 bottom-0 z-50 flex justify-center px-4 pb-4 sm:justify-end sm:pb-6"
      aria-live="polite"
      aria-atomic="true"
    >
      <div
        role={v.role}
        className={`pointer-events-auto flex w-full max-w-sm items-start gap-3 rounded-xl border p-3 shadow-lg ${v.wrap}`}
      >
        <span
          className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-xs font-bold ${v.iconWrap}`}
          aria-hidden="true"
        >
          {v.icon}
        </span>
        <p className="flex-1 text-sm leading-snug">{toast.message}</p>
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Dismiss notification"
          className="shrink-0 rounded-md px-1.5 text-sm opacity-60 transition hover:opacity-100"
        >
          ✕
        </button>
      </div>
    </div>
  );
}

export { VARIANTS };