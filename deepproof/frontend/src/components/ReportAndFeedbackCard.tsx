import { useState } from "react";
import { FileDown, ThumbsUp, ThumbsDown, Check } from "lucide-react";
import { getJobReportUrl, submitFeedback, type AnalysisResultPayload } from "../api/client";
import { LANGUAGE_OPTIONS, type LangCode, type UIMessages } from "../i18n";

interface ReportAndFeedbackCardProps {
  jobId: string;
  result: AnalysisResultPayload;
  t: UIMessages;
}

export function ReportAndFeedbackCard({ jobId, result, t }: ReportAndFeedbackCardProps) {
  const [selectedLabel, setSelectedLabel] = useState<"correct" | "incorrect" | null>(null);
  const [comment, setComment] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleFeedback = async () => {
    if (!selectedLabel || submitting) return;
    setSubmitting(true);
    setErrorMsg(null);
    setSavedMsg(null);
    try {
      await submitFeedback({
        case_id: result.case.case_id,
        user_label: selectedLabel,
        comment,
        verdict: result.verdict,
        confidence_pct: result.confidence_pct,
      });
      setSavedMsg(t.feedbackSaved);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="grid gap-4 lg:grid-cols-2">
      {/* Multilingual PDF Report Download */}
      <div className="rounded-2xl border border-lab-border bg-lab-surface/90 p-4 sm:p-5 space-y-3">
        <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
          <FileDown className="h-4 w-4 text-lab-tealGlow" />
          <h3>{t.pdfTitle}</h3>
        </div>
        <p className="text-xs text-lab-muted leading-relaxed">{t.pdfSubtitle}</p>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1">
          {LANGUAGE_OPTIONS.map((opt) => (
            <a
              key={opt.code}
              href={getJobReportUrl(jobId, opt.code as LangCode)}
              download={`DeepProof_${result.case.case_id}_${opt.code}.pdf`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-lab-teal/40 bg-lab-teal/15 px-3 py-2 text-xs font-semibold text-lab-tealGlow hover:bg-lab-teal/25 focus:outline-none focus:ring-2 focus:ring-lab-tealGlow transition-colors"
            >
              <FileDown className="h-3.5 w-3.5 shrink-0" />
              <span>
                {opt.native} ({opt.code.toUpperCase()})
              </span>
            </a>
          ))}
        </div>
      </div>

      {/* Reviewer Feedback Control */}
      <div className="rounded-2xl border border-lab-border bg-lab-surface/90 p-4 sm:p-5 space-y-3">
        <h3 className="text-sm font-bold text-slate-100">{t.feedbackTitle}</h3>

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            aria-pressed={selectedLabel === "correct"}
            onClick={() => setSelectedLabel("correct")}
            className={[
              "inline-flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold focus:outline-none focus:ring-2 focus:ring-lab-tealGlow",
              selectedLabel === "correct"
                ? "border-lab-emerald bg-lab-emerald/20 text-emerald-200"
                : "border-lab-border bg-lab-panel text-slate-200 hover:border-slate-500",
            ].join(" ")}
          >
            <ThumbsUp className="h-3.5 w-3.5" />
            {t.feedbackCorrect}
          </button>

          <button
            type="button"
            aria-pressed={selectedLabel === "incorrect"}
            onClick={() => setSelectedLabel("incorrect")}
            className={[
              "inline-flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold focus:outline-none focus:ring-2 focus:ring-lab-tealGlow",
              selectedLabel === "incorrect"
                ? "border-lab-red bg-lab-red/20 text-red-200"
                : "border-lab-border bg-lab-panel text-slate-200 hover:border-slate-500",
            ].join(" ")}
          >
            <ThumbsDown className="h-3.5 w-3.5" />
            {t.feedbackIncorrect}
          </button>
        </div>

        <textarea
          rows={2}
          aria-label="Feedback comment"
          value={comment}
          onChange={(e) => setComment(e.target.value)}
          placeholder={t.feedbackNotePlaceholder}
          className="w-full rounded-xl border border-lab-border bg-lab-panel px-3 py-2 text-xs text-slate-100 placeholder:text-lab-muted focus:border-lab-tealGlow focus:outline-none"
        />

        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            disabled={!selectedLabel || submitting}
            onClick={handleFeedback}
            className="inline-flex items-center gap-1.5 rounded-xl bg-lab-teal px-4 py-1.5 text-xs font-bold text-slate-950 hover:bg-lab-tealGlow disabled:opacity-40 focus:outline-none focus:ring-2 focus:ring-lab-tealGlow"
          >
            <Check className="h-3.5 w-3.5" />
            {t.feedbackSubmit}
          </button>
          {savedMsg && <span className="text-xs font-mono text-lab-emerald">{savedMsg}</span>}
          {errorMsg && <span className="text-xs font-mono text-lab-red">{errorMsg}</span>}
        </div>
      </div>
    </section>
  );
}

