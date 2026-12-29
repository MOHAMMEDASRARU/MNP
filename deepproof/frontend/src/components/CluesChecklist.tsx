import { CheckCircle2, XCircle, ShieldCheck } from "lucide-react";
import type { AnalysisResultPayload } from "../api/client";
import type { UIMessages } from "../i18n";

interface CluesChecklistProps {
  result: AnalysisResultPayload;
  t: UIMessages;
}

export function CluesChecklist({ result, t }: CluesChecklistProps) {
  const verif = result.verification;
  if (!verif) return null;

  const details = verif.details || [];

  return (
    <section className="rounded-2xl border border-lab-border bg-lab-surface/90 p-4 sm:p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
          <ShieldCheck className="h-4 w-4 text-lab-tealGlow" />
          <h3>{t.cluesTitle}</h3>
        </div>
        <span className="rounded-lg border border-lab-border bg-lab-panel px-2.5 py-0.5 text-xs font-mono text-lab-muted">
          {verif.summary_line}
        </span>
      </div>

      {details.length === 0 ? (
        <p className="text-xs text-lab-muted">{t.noSpatialClues}</p>
      ) : (
        <ul className="space-y-2">
          {details.map((d, idx) => {
            const verified = d.status === "VERIFIED";
            return (
              <li
                key={`${d.tool}-${idx}`}
                className={[
                  "flex flex-col sm:flex-row sm:items-center justify-between gap-2 rounded-xl border px-3.5 py-2.5 text-xs",
                  verified
                    ? "border-lab-emerald/40 bg-lab-emerald/10 text-emerald-100"
                    : "border-lab-border bg-lab-panel/70 text-lab-muted",
                ].join(" ")}
              >
                <div className="flex items-center gap-2 min-w-0">
                  {verified ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-lab-emerald" />
                  ) : (
                    <XCircle className="h-4 w-4 shrink-0 text-slate-400" />
                  )}
                  <span className="font-mono font-semibold text-slate-100">{d.tool}</span>
                  <span className="truncate font-mono text-[11px]">bbox {JSON.stringify(d.bbox)}</span>
                </div>
                <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                  <span>
                    {d.baseline_score.toFixed(2)} → {d.masked_score.toFixed(2)} (Δ {d.delta >= 0 ? "+" : ""}
                    {d.delta.toFixed(2)})
                  </span>
                  <span
                    className={[
                      "rounded-full px-2 py-0.5 font-semibold",
                      verified
                        ? "bg-lab-emerald/20 text-emerald-200 border border-lab-emerald/40"
                        : "bg-slate-800 text-slate-300 border border-slate-600",
                    ].join(" ")}
                  >
                    {verified ? t.cluesConfirmed : t.cluesDiscarded}
                  </span>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

