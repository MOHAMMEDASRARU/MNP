import { useState } from "react";
import { ChevronDown, Wrench, SkipForward } from "lucide-react";
import type { AnalysisResultPayload, ToolOutputItem } from "../api/client";
import type { UIMessages } from "../i18n";

interface ToolsAccordionProps {
  result: AnalysisResultPayload;
  t: UIMessages;
}

export function ToolsAccordion({ result, t }: ToolsAccordionProps) {
  const [openTools, setOpenTools] = useState<Record<string, boolean>>({});
  const [skippedOpen, setSkippedOpen] = useState<boolean>(false);

  const toolEntries = Object.entries(result.tools || {}) as Array<[string, ToolOutputItem]>;
  const skipped = result.agent_output?.tools_skipped || [];

  const toggleTool = (name: string) => {
    setOpenTools((prev) => ({ ...prev, [name]: !prev[name] }));
  };

  return (
    <section className="rounded-2xl border border-lab-border bg-lab-surface/90 p-4 sm:p-5 space-y-3">
      <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
        <Wrench className="h-4 w-4 text-lab-tealGlow" />
        <h3>{t.toolsAccordionTitle}</h3>
      </div>

      <div className="space-y-2">
        {toolEntries.map(([name, info]) => {
          const isOpen = Boolean(openTools[name]);
          const panelId = `tool-acc-panel-${name}`;
          const fake = info.calibrated_fake_score ?? info.fake_score ?? 0;
          const conf = info.calibrated_confidence ?? info.confidence ?? 0;
          const riskColor = fake >= 0.62 ? "text-lab-red" : fake <= 0.38 ? "text-lab-emerald" : "text-lab-amber";

          return (
            <div key={name} className="rounded-xl border border-lab-border bg-lab-panel/60 overflow-hidden">
              <button
                type="button"
                aria-expanded={isOpen}
                aria-controls={panelId}
                onClick={() => toggleTool(name)}
                className="flex w-full items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-lab-panel focus:outline-none focus:ring-2 focus:ring-inset focus:ring-lab-tealGlow"
              >
                <div className="flex flex-wrap items-center gap-2 min-w-0">
                  <span className="font-mono text-xs font-bold text-slate-100">{name}</span>
                  {info.applicable ? (
                    <span className={`font-mono text-xs font-semibold ${riskColor}`}>
                      fake={fake.toFixed(2)} · conf={conf.toFixed(2)}
                    </span>
                  ) : (
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                      {t.stateSkipped}
                    </span>
                  )}
                </div>
                <ChevronDown
                  className={`h-4 w-4 shrink-0 text-lab-muted transition-transform ${
                    isOpen ? "rotate-180" : ""
                  }`}
                />
              </button>

              {isOpen && (
                <div
                  id={panelId}
                  className="border-t border-lab-border/70 bg-lab-surface/70 px-3.5 py-3 text-xs text-slate-300 space-y-1.5"
                >
                  {(info.evidence || []).map((line, i) => (
                    <p key={i} className="leading-relaxed">
                      • {line}
                    </p>
                  ))}
                  {info.ood_score !== null && info.ood_score !== undefined && (
                    <p className="font-mono text-[11px] text-lab-amber">
                      OOD score: {info.ood_score.toFixed(3)}
                    </p>
                  )}
                </div>
              )}
            </div>
          );
        })}

        {skipped.length > 0 && (
          <div className="rounded-xl border border-lab-border/70 bg-lab-surface/50 overflow-hidden">
            <button
              type="button"
              aria-expanded={skippedOpen}
              aria-controls="skipped-tools-panel"
              onClick={() => setSkippedOpen((v) => !v)}
              className="flex w-full items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-lab-panel/70 focus:outline-none focus:ring-2 focus:ring-inset focus:ring-lab-tealGlow"
            >
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-lab-muted">
                <SkipForward className="h-3.5 w-3.5" />
                {t.skippedToolsTitle} ({skipped.length})
              </span>
              <ChevronDown
                className={`h-4 w-4 shrink-0 text-lab-muted transition-transform ${
                  skippedOpen ? "rotate-180" : ""
                }`}
              />
            </button>
            {skippedOpen && (
              <div id="skipped-tools-panel" className="border-t border-lab-border/70 px-3.5 py-2.5 space-y-1.5">
                {skipped.map((s, idx) => (
                  <p key={`${s.tool}-${idx}`} className="text-xs text-lab-muted">
                    <span className="font-mono font-semibold text-slate-200">{s.tool}:</span> {s.reason}
                  </p>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

