import React, { useMemo, useRef, useState } from "react";

const API_URL = "http://localhost:5000/predict";

function ConfidenceBar({ label, confidence }) {
  const confidenceNumber = useMemo(() => {
    if (!confidence) return 0;
    const n = Number(String(confidence).replace("%", ""));
    if (Number.isNaN(n)) return 0;
    return Math.max(0, Math.min(100, n));
  }, [confidence]);

  const accent =
    label === "Fake"
      ? "from-rose-500 to-fuchsia-500"
      : "from-indigo-500 to-cyan-400";

  return (
    <div className="w-full">
      <div className="flex items-center justify-between text-sm text-slate-300">
        <span>Confidence</span>
        <span className="font-medium text-slate-200">{confidence || "—"}</span>
      </div>
      <div className="mt-2 h-3 w-full rounded-full bg-white/10 overflow-hidden border border-white/10">
        <div
          className={`h-full bg-gradient-to-r ${accent}`}
          style={{ width: `${confidenceNumber}%` }}
        />
      </div>
    </div>
  );
}

export default function App() {
  const fileInputRef = useRef(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);

  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(null);
  const [mode, setMode] = useState(null);
  const [error, setError] = useState(null);

  const [isDragActive, setIsDragActive] = useState(false);

  async function handleDetect() {
    if (!selectedFile) {
      setError("Please upload an image first.");
      return;
    }

    setError(null);
    setPrediction(null);
    setConfidence(null);
    setMode(null);
    setLoading(true);

    try {
      const formData = new FormData();
      // Backend expects form field name: 'image'
      formData.append("image", selectedFile);

      const res = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      const data = await res.json().catch(() => ({}));

      if (!res.ok) {
        throw new Error(data?.error || "Request failed.");
      }

      setPrediction(data.prediction || null);
      setConfidence(data.confidence || null);
      setMode(data.mode || null);
    } catch (e) {
      setError(e?.message || "Detection failed. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  function validateFile(file) {
    if (!file) return "No file selected.";
    if (!file.type?.startsWith("image/")) return "File must be an image.";
    // Keep MVP lightweight: limit size
    if (file.size > 10 * 1024 * 1024) return "Image size must be <= 10MB.";
    return null;
  }

  function setPreviewFromFile(file) {
    // Use ObjectURL for fast preview (and revoke later)
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
  }

  function handleFile(file) {
    const validationError = validateFile(file);
    if (validationError) {
      setError(validationError);
      return;
    }

    // Revoke old preview URL
    if (previewUrl) URL.revokeObjectURL(previewUrl);

    setSelectedFile(file);
    setPreviewFromFile(file);

    // Clear old results
    setPrediction(null);
    setConfidence(null);
    setError(null);
  }

  function onPickFile(e) {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  }

  function onDrop(e) {
    e.preventDefault();
    setIsDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }

  function onDragOver(e) {
    e.preventDefault();
    setIsDragActive(true);
  }

  function onDragLeave(e) {
    e.preventDefault();
    setIsDragActive(false);
  }

  const resultAccent =
    prediction === "Fake"
      ? "border-rose-500/40 shadow-glow"
      : "border-indigo-500/40 shadow-glow";

  const modeBadge =
    mode === "mock" ? (
      <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-semibold text-amber-200">
        Demo mode
      </span>
    ) : mode === "model" ? (
      <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-200">
        Model mode
      </span>
    ) : null;

  return (
    <div className="min-h-screen px-4 py-10">
      <div className="mx-auto max-w-5xl">
        <header className="mb-8">
          <h1 className="text-3xl sm:text-4xl font-bold">
            <span className="bg-gradient-to-r from-indigo-400 via-fuchsia-400 to-cyan-300 bg-clip-text text-transparent">
              DeepFake Image Detection System
            </span>
          </h1>
          <p className="mt-3 max-w-2xl text-slate-300">
            Upload an image and the system will classify it as <b>REAL</b> or{" "}
            <b>FAKE / DEEPFAKE</b>. If your model isn’t available yet, the MVP
            will use a mock prediction so the app still works end-to-end.
          </p>
        </header>

        <div className="grid gap-6 lg:grid-cols-2">
          <section
            className={`rounded-2xl border border-white/10 bg-white/5 backdrop-blur p-6 shadow-lg transition ${
              isDragActive ? "ring-2 ring-indigo-400/60" : "hover:bg-white/10"
            }`}
            onDrop={onDrop}
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold text-slate-100">
                  Upload Image
                </h2>
                <p className="mt-1 text-sm text-slate-400">
                  Drag and drop an image here, or click to browse.
                </p>
              </div>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={onPickFile}
            />

            <button
              type="button"
              className="mt-5 w-full rounded-xl border border-white/10 bg-black/20 px-4 py-8 text-left transition hover:border-indigo-400/40 hover:bg-black/30"
              onClick={() => fileInputRef.current?.click()}
            >
              <div className="flex flex-col items-start gap-3 sm:flex-row sm:items-center">
                <span className="inline-flex h-10 w-10 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500/30 to-fuchsia-500/30 border border-white/10">
                  ⬆
                </span>
                <div className="flex-1">
                  <div className="font-medium text-slate-200">
                    {selectedFile ? selectedFile.name : "No file selected"}
                  </div>
                  <div className="mt-1 text-sm text-slate-400">
                    Supports JPG, PNG, BMP, WEBP (max 10MB)
                  </div>
                </div>
              </div>
            </button>

            {previewUrl && (
              <div className="mt-6 overflow-hidden rounded-xl border border-white/10 bg-black/20">
                <img
                  src={previewUrl}
                  alt="Uploaded preview"
                  className="block w-full max-h-80 object-contain"
                />
              </div>
            )}

            {error && (
              <div className="mt-5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-rose-200">
                {error}
              </div>
            )}

            <div className="mt-6 flex items-center gap-3">
              <button
                type="button"
                onClick={handleDetect}
                disabled={loading}
                className="rounded-xl bg-gradient-to-r from-indigo-500 to-fuchsia-500 px-5 py-3 font-medium text-white transition hover:brightness-110 disabled:opacity-70 disabled:cursor-not-allowed w-full sm:w-auto"
              >
                {loading ? "Detecting..." : "Detect"}
              </button>

              {loading && (
                <div className="flex items-center gap-3 text-slate-300">
                  <div className="h-5 w-5 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                  <span className="text-sm">Processing image…</span>
                </div>
              )}
            </div>
          </section>

          <section
            className={`rounded-2xl border border-white/10 bg-white/5 backdrop-blur p-6 shadow-lg transition hover:bg-white/10 ${resultAccent}`}
          >
            <h2 className="text-lg font-semibold text-slate-100">
              Prediction Result
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              The model will classify the uploaded image.
            </p>

            <div className="mt-6">
              {!prediction && !loading && (
                <div className="rounded-xl border border-white/10 bg-black/20 p-5 text-slate-400">
                  Upload an image and press <b>Detect</b>.
                </div>
              )}

              {(prediction || loading) && (
                <div className="rounded-xl border border-white/10 bg-black/20 p-5">
                  {loading ? (
                    <div className="flex items-center gap-3 text-slate-300">
                      <div className="h-4 w-4 animate-pulse rounded-full bg-gradient-to-r from-indigo-500 to-fuchsia-500" />
                      <div>Running AI inference…</div>
                    </div>
                  ) : (
                    <div className="space-y-4">
                      <div className="flex items-center justify-between gap-4">
                        <div>
                          <div className="text-sm text-slate-400">
                            Result
                          </div>
                          <div className="mt-1 text-2xl font-bold tracking-tight">
                            <span
                              className={`${
                                prediction === "Fake"
                                  ? "text-rose-300"
                                  : "text-indigo-200"
                              }`}
                            >
                              {prediction}
                            </span>
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <div
                            className={`rounded-full border px-4 py-2 text-sm font-semibold ${
                              prediction === "Fake"
                                ? "border-rose-500/30 bg-rose-500/10 text-rose-200"
                                : "border-indigo-500/30 bg-indigo-500/10 text-indigo-200"
                            }`}
                          >
                            {prediction === "Fake" ? "Alert" : "Verified"}
                          </div>
                          {modeBadge}
                        </div>
                      </div>

                      <ConfidenceBar label={prediction} confidence={confidence} />

                      {mode === "mock" && (
                        <div className="text-xs text-slate-400 leading-relaxed">
                          Note: running in demo mode (heuristics), because the
                          trained model file isn’t loaded yet.
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        </div>

        <footer className="mt-8 text-center text-xs text-slate-500">
          Built for a college MVP. Backend runs at{" "}
          <span className="text-slate-300">http://localhost:5000</span>.
        </footer>
      </div>
    </div>
  );
}

