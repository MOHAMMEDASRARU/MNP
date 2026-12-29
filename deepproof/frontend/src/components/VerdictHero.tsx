import { motion } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  FileWarning,
  GitCompareArrows,
  HelpCircle,
  ShieldAlert,
  Sparkles,
  ExternalLink,
} from "lucide-react";
import { toOutputsUrl, type AnalysisResultPayload } from "../api/client";
import type { UIMessages } from "../i18n";

interface VerdictHeroProps {
  result: AnalysisResultPayload;
  t: UIMessages;
}

function detectCompressedMedia(result: AnalysisResultPayload): boolean {
  const mime = (result.case.mime_type || "").toLowerCase();
  const fname = (result.case.filename || "").toLowerCase();
  if (
    mime.includes("jpeg") ||
    mime.includes("webp") ||
    mime.includes("mp4") ||
    mime.includes("mpeg") ||
    mime.includes("ogg") ||
    mime.includes("mp3")
  ) {
    return true;
  }
  const metaEvidence = (result.tools?.metadata?.evidence || []).join(" ").toLowerCase();
  return (
    fname.includes("whatsapp") ||
    fname.includes("compressed") ||
    metaEvidence.includes("no camera capture exif") ||
    metaEvidence.includes("social-media") ||
    metaEvidence.includes("compressed")
  );
}

export function VerdictHero({ result, t }: VerdictHeroProps) {
  const verdict = result.verdict;
  const pct = Math.max(0, Math.min(100, Number(result.confidence_pct || 0)));
  const traceHref = result.trace_url || toOutputsUrl(result.trace_path);

  const isFake = verdict === "LIKELY FAKE";
  const isReal = verdict === "REAL";

  const accentHex = isFake ? "#ef4444" : isReal ? "#10b981" : "#f59e0b";
  const heroTheme = isFake
    ? "border-lab-red/50 bg-gradient-to-br from-lab-red/15 via-lab-surface to-lab-panel"
    : isReal
      ? "border-lab-emerald/50 bg-gradient-to-br from-lab-emerald/15 via-lab-surface to-lab-panel"
      : "border-lab-amber/50 bg-gradient-to-br from-lab-amber/15 via-lab-surface to-lab-panel";
  const badgeTheme = isFake
    ? "border-lab-red/60 bg-lab-red/20 text-red-200"
    : isReal
      ? "border-lab-emerald/60 bg-lab-emerald/20 text-emerald-200"
      : "border-lab-amber/60 bg-lab-amber/20 text-amber-200";
  const VerdictIcon = isFake ? ShieldAlert : isReal ? CheckCircle2 : HelpCircle;

  // SVG gauge geometry
  const radius = 44;
  const circumference = 2 * Math.PI * radius;
  const targetOffset = circumference * (1 - pct / 100);

  const isOod = Boolean(result.is_ood || (result.ood_score ?? 0) > 0.32);
  const hasDisagreement =
    (result.disagreements && result.disagreements.length > 0) ||
    (result.warnings || []).some((w) => w.toLowerCase().includes("disagree"));
  const isCompressed = detectCompressedMedia(result);
  const isTruncated = Boolean(result.case.duration_truncated);

  return (
    <section
      aria-label="Verdict Summary"
      className={`rounded-2xl border p-5 sm:p-6 shadow-2xl shadow-black/50 space-y-5 ${heroTheme}`}
    >
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-5">
        <div className="space-y-3 min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-1.5 text-base sm:text-lg font-extrabold tracking-wide ${badgeTheme}`}
            >
              <VerdictIcon className="h-5 w-5 shrink-0" />
              <span>{verdict}</span>
            </span>
            <span className="rounded-lg border border-lab-border bg-lab-surface/80 px-2.5 py-1 text-xs font-mono text-lab-muted">
              {t.fusedScoreLabel}: {(result.fused_fake_score * 100).toFixed(1)}%
            </span>
          </div>

          <div className="flex flex-wrap gap-2 text-[11px] font-mono text-lab-muted">
            <span className="rounded bg-lab-surface/80 px-2 py-0.5 border border-lab-border">
              Case: {result.case.case_id}
            </span>
            <span className="rounded bg-lab-surface/80 px-2 py-0.5 border border-lab-border">
              SHA-256: {result.case.sha256.slice(0, 16)}...
            </span>
            <span className="rounded bg-lab-surface/80 px-2 py-0.5 border border-lab-border">
              Mode: {result.agent_mode}
            </span>
            {traceHref && (
              <a
                href={traceHref}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded bg-lab-surface/80 px-2 py-0.5 border border-lab-teal/40 text-lab-tealGlow hover:bg-lab-teal/15 focus:outline-none focus:ring-2 focus:ring-lab-tealGlow"
              >
                <span>Trace JSON</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>

          {/* Warning chips */}
          {(isOod || hasDisagreement || isCompressed || isTruncated) && (
            <div className="flex flex-wrap gap-2 pt-1" role="list" aria-label="Forensic cautions">
              {isOod && (
                <span
                  role="listitem"
                  className="inline-flex items-center gap-1.5 rounded-full border border-lab-red/50 bg-lab-red/15 px-3 py-1 text-xs font-semibold text-red-200"
                >
                  <Sparkles className="h-3.5 w-3.5 text-lab-red" />
                  {t.chipOod}
                </span>
              )}
              {hasDisagreement && (
                <span
                  role="listitem"
                  className="inline-flex items-center gap-1.5 rounded-full border border-lab-amber/50 bg-lab-amber/15 px-3 py-1 text-xs font-semibold text-amber-200"
                >
                  <GitCompareArrows className="h-3.5 w-3.5 text-lab-amber" />
                  {t.chipDisagree}
                </span>
              )}
              {isCompressed && (
                <span
                  role="listitem"
                  className="inline-flex items-center gap-1.5 rounded-full border border-slate-500/60 bg-slate-800/80 px-3 py-1 text-xs font-medium text-slate-200"
                >
                  <FileWarning className="h-3.5 w-3.5 text-amber-300" />
                  {t.chipCompressed}
                </span>
              )}
              {isTruncated && (
                <span
                  role="listitem"
                  className="inline-flex items-center gap-1.5 rounded-full border border-lab-amber/40 bg-lab-amber/10 px-3 py-1 text-xs font-medium text-amber-200"
                >
                  <AlertTriangle className="h-3.5 w-3.5 text-lab-amber" />
                  {t.chipTruncated}
                </span>
              )}
            </div>
          )}
        </div>

        {/* Animated Confidence Gauge */}
        <div
          role="meter"
          aria-label={t.verdictConfidenceLabel}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(pct)}
          className="flex shrink-0 flex-col items-center justify-center rounded-2xl border border-lab-border bg-lab-surface/90 px-5 py-4 self-start sm:self-center"
        >
          <div className="relative h-28 w-28">
            <svg viewBox="0 0 104 104" className="h-full w-full -rotate-90">
              <circle
                cx="52"
                cy="52"
                r={radius}
                fill="none"
                stroke="#1d2b44"
                strokeWidth="9"
              />
              <motion.circle
                cx="52"
                cy="52"
                r={radius}
                fill="none"
                stroke={accentHex}
                strokeWidth="9"
                strokeLinecap="round"
                strokeDasharray={circumference}
                initial={{ strokeDashoffset: circumference }}
                animate={{ strokeDashoffset: targetOffset }}
                transition={{ duration: 0.9, ease: "easeOut" }}
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <span className="text-xl font-extrabold font-mono text-slate-100">
                {pct.toFixed(1)}%
              </span>
            </div>
          </div>
          <span className="mt-1 text-[11px] font-medium text-lab-muted text-center">
            {t.verdictConfidenceLabel}
          </span>
        </div>
      </div>

      {/* Plain-language key findings */}
      {result.agent_output?.key_findings?.length > 0 && (
        <ul className="space-y-1.5 border-t border-lab-border/70 pt-3.5 text-sm text-slate-200">
          {result.agent_output.key_findings.slice(0, 6).map((item, idx) => (
            <li key={idx} className="flex items-start gap-2 leading-relaxed">
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-lab-tealGlow" />
              <span>{item}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

