import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Routes, Route, Link } from "react-router-dom";
import App from "./App";
import ResponderPage from "./pages/ResponderPage";
import HospitalDashboard from "./pages/HospitalDashboard";
import NotFound from "./pages/NotFound";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <BrowserRouter>
      <nav className="bg-slate-900 text-white">
        <div className="mx-auto flex max-w-5xl items-center gap-6 px-4 py-3">
          <span className="font-semibold tracking-wide">🚑 Injury Pre-Brief System</span>
          <Link to="/" className="text-sm text-slate-300 hover:text-white">
            Responder
          </Link>
          <Link to="/hospital" className="text-sm text-slate-300 hover:text-white">
            Hospital Dashboard
          </Link>
        </div>
      </nav>
      <Routes>
        <Route path="/" element={<ResponderPage />} />
        <Route path="/hospital" element={<HospitalDashboard />} />
        <Route path="*" element={<NotFound />} />
      </Routes>
      <footer className="mx-auto max-w-5xl px-4 py-6 text-xs text-slate-500">
        Prototype only. AI classification is not a medical diagnosis. Clinical
        decisions must be made by qualified healthcare professionals.
      </footer>
    </BrowserRouter>
  </React.StrictMode>
);
