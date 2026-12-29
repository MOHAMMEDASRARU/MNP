import { useCallback, useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  UploadCloud,
  FileImage,
  FileVideo,
  FileAudio,
  X,
  ScanLine,
  AlertCircle,
  Loader2,
} from "lucide-react";
import { LANGUAGE_OPTIONS, type LangCode, type UIMessages } from "../i18n";
import {
  uploadMediaForAnalysis,
  type AnalyzeJobCreatedResponse,
  type AnalysisResultPayload,
} from "../api/client";
import { InvestigationLiveView } from "../components/InvestigationLiveView";
import { ResultView } from "../components/ResultView";

interface AnalyzeUploadPageProps {
  lang: LangCode;
  onLangChange: (lang: LangCode) => void;
  t: UIMessages;
}

const ACCEPTED_EXTS = new Set([
  ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif",
  ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
  ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus",
]);

function isSupportedFile(file: File): boolean {
  const mime = (file.type || "").toLowerCase();
  if (mime.startsWith("image/") || mime.startsWith("video/") || mime.startsWith("audio/")) {
    return true;
  }
  const dot = file.name.lastIndexOf(".");
  if (dot >= 0) {
    return ACCEPTED_EXTS.has(file.name.slice(dot).toLowerCase());
  }
  return false;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AnalyzeUploadPage({ lang, onLangChange, t }: AnalyzeUploadPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [jobInfo, setJobInfo] = useState<AnalyzeJobCreatedResponse | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResultPayload | null>(null);

  useEffect(() => {
    if (!selectedFile || !selectedFile.type.startsWith("image/")) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const stageFile = useCallback(
    (file: File | null | undefined) => {
      if (!file) return;
      setErrorMsg(null);
      setJobInfo(null);
      setAnalysisResult(null);
      if (!isSupportedFile(file)) {
        setErrorMsg(t.unsupportedTypeError);
        return;
      }
      setSelectedFile(file);
    },
    [t.unsupportedTypeError]
  );

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    stageFile(file);
  };

  const handleSubmit = async () => {
    if (!selectedFile || isUploading) return;
    setIsUploading(true);
    setErrorMsg(null);
    setJobInfo(null);
    setAnalysisResult(null);
    try {
      const created = await uploadMediaForAnalysis(selectedFile, lang);
      setJobInfo(created);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(`${t.uploadFailedError} (${msg})`);
    } finally {
      setIsUploading(false);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setErrorMsg(null);
    setJobInfo(null);
    setAnalysisResult(null);
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  const FileIcon = selectedFile?.type.startsWith("video/")
    ? FileVideo
    : selectedFile?.type.startsWith("audio/")
      ? FileAudio
      : FileImage;

  const showScanBeam = isDragging || isUploading || Boolean(jobInfo);

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <section className="space-y-1.5">
        <div className="inline-flex items-center gap-2 rounded-full border border-lab-teal/30 bg-lab-teal/10 px-3 py-1 text-xs font-mono text-lab-tealGlow">
          <ScanLine className="h-3.5 w-3.5" />
          <span>FORENSIC INGESTION UNIT</span>
        </div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-100">{t.uploadTitle}</h2>
        <p className="text-sm text-lab-muted">{t.uploadSubtitle}</p>
      </section>

      <div className="rounded-2xl border border-lab-border bg-lab-surface/90 p-5 sm:p-6 shadow-2xl shadow-black/50 space-y-5">
        {/* Drag-and-drop forensic dropzone with animated scan line */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          className={[
            "relative overflow-hidden rounded-xl border-2 border-dashed p-8 text-center transition-all cursor-pointer",
            isDragging
              ? "border-lab-tealGlow bg-lab-teal/10 shadow-inner shadow-lab-teal/20"
              : "border-lab-border bg-lab-panel/60 hover:border-lab-teal/60 hover:bg-lab-panel",
          ].join(" ")}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*,video/*,audio/*"
            className="hidden"
            onChange={(e) => stageFile(e.target.files?.[0])}
          />

          {/* Forensic scan-line animation */}
          <motion.div
            aria-hidden="true"
            initial={{ y: "-10%" }}
            animate={
              showScanBeam
                ? { y: ["-10%", "110%", "-10%"], opacity: [0.35, 0.9, 0.35] }
                : { y: ["0%", "100%"], opacity: [0.06, 0.16, 0.06] }
            }
            transition={{
              duration: showScanBeam ? 1.8 : 4.2,
              repeat: Infinity,
              ease: "easeInOut",
            }}
            className="pointer-events-none absolute inset-x-0 top-0 h-1 bg-gradient-to-r from-transparent via-lab-tealGlow to-transparent blur-[1px]"
          />

          <div className="relative z-10 flex flex-col items-center gap-3">
            {previewUrl ? (
              <div className="relative h-36 w-36 overflow-hidden rounded-lg border border-lab-teal/40 bg-black/40">
                <img src={previewUrl} alt={selectedFile?.name || "Preview"} className="h-full w-full object-cover" />
                {isUploading && (
                  <motion.div
                    aria-hidden="true"
                    animate={{ y: [0, 144, 0] }}
                    transition={{ duration: 1.4, repeat: Infinity, ease: "linear" }}
                    className="absolute inset-x-0 top-0 h-0.5 bg-lab-tealGlow shadow-[0_0_12px_2px_rgba(45,212,191,0.85)]"
                  />
                )}
              </div>
            ) : (
              <div className="flex h-14 w-14 items-center justify-center rounded-xl border border-lab-teal/30 bg-lab-teal/10 text-lab-tealGlow">
                <UploadCloud className="h-7 w-7" />
              </div>
            )}

            <div className="space-y-1">
              <p className="text-base font-semibold text-slate-100">
                {isDragging ? t.dropActiveHeadline : t.dropHeadline}
              </p>
              <p className="text-xs text-lab-muted">{t.dropHint}</p>
            </div>

            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                inputRef.current?.click();
              }}
              className="rounded-lg border border-lab-teal/40 bg-lab-teal/15 px-4 py-1.5 text-xs font-semibold text-lab-tealGlow hover:bg-lab-teal/25 transition-colors"
            >
              {t.browseBtn}
            </button>
          </div>
        </div>

        {/* Selected specimen bar */}
        <AnimatePresence>
          {selectedFile && (
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              className="flex items-center justify-between gap-3 rounded-xl border border-lab-border bg-lab-panel px-4 py-3"
            >
              <div className="flex items-center gap-3 min-w-0">
                <FileIcon className="h-5 w-5 shrink-0 text-lab-teal" />
                <div className="min-w-0">
                  <p className="text-xs uppercase tracking-wider text-lab-muted font-mono">
                    {t.selectedFileLabel}
                  </p>
                  <p className="truncate text-sm font-medium text-slate-100">
                    {selectedFile.name}{" "}
                    <span className="text-xs font-mono text-lab-muted">
                      ({formatBytes(selectedFile.size)})
                    </span>
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={handleClear}
                className="inline-flex items-center gap-1 rounded-md border border-lab-border px-2.5 py-1 text-xs text-lab-muted hover:text-slate-100 hover:border-slate-500 transition-colors"
              >
                <X className="h-3.5 w-3.5" />
                <span>{t.clearBtn}</span>
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Report Language Switcher + Submit CTA */}
        <div className="grid gap-4 sm:grid-cols-2 sm:items-end">
          <div className="space-y-1.5">
            <label htmlFor="report-lang-select" className="block text-xs font-medium text-lab-muted">
              {t.reportLanguageLabel}
            </label>
            <div className="grid grid-cols-3 gap-1.5 rounded-xl border border-lab-border bg-lab-panel p-1">
              {LANGUAGE_OPTIONS.map((opt) => {
                const active = opt.code === lang;
                return (
                  <button
                    key={opt.code}
                    id={active ? "report-lang-select" : undefined}
                    type="button"
                    onClick={() => onLangChange(opt.code)}
                    className={[
                      "rounded-lg px-2.5 py-2 text-xs font-semibold transition-all",
                      active
                        ? "bg-lab-teal text-slate-950 shadow-sm"
                        : "text-lab-muted hover:text-slate-100 hover:bg-lab-surface/60",
                    ].join(" ")}
                  >
                    {opt.native}
                  </button>
                );
              })}
            </div>
          </div>

          <button
            type="button"
            disabled={!selectedFile || isUploading}
            onClick={handleSubmit}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-lab-teal px-5 py-2.5 text-sm font-bold text-slate-950 shadow-lg shadow-lab-teal/20 hover:bg-lab-tealGlow disabled:opacity-40 disabled:cursor-not-allowed transition-all"
          >
            {isUploading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>{t.uploadingBtn}</span>
              </>
            ) : (
              <>
                <ScanLine className="h-4 w-4" />
                <span>{t.analyzeBtn}</span>
              </>
            )}
          </button>
        </div>

        {/* Error alert */}
        {errorMsg && (
          <div className="flex items-start gap-2.5 rounded-xl border border-lab-red/40 bg-lab-red/10 px-4 py-3 text-sm text-red-200">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-lab-red" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* Live Investigation View connected to SSE */}
        {jobInfo && (
          <InvestigationLiveView
            jobId={jobInfo.job_id}
            t={t}
            onJobCompleted={setAnalysisResult}
            onRetryNewUpload={handleSubmit}
          />
        )}

        {/* Full Multimodal Result View */}
        {jobInfo && analysisResult && (
          <ResultView jobId={jobInfo.job_id} result={analysisResult} t={t} />
        )}
      </div>
    </div>
  );
}

