import { AlertOctagon, MessageSquareText, Scale } from "lucide-react";
import type { AnalysisResultPayload } from "../api/client";
import type { UIMessages } from "../i18n";

interface TranscriptFactCheckProps {
  result: AnalysisResultPayload;
  t: UIMessages;
  onSeekTo?: (seconds: number) => void;
}

function parseSegStartSeconds(startStr: string): number | null {
  const num = Number.parseFloat(String(startStr).replace(/[^0-9.]/g, ""));
  return Number.isFinite(num) ? num : null;
}

export function TranscriptFactCheck({ result, t, onSeekTo }: TranscriptFactCheckProps) {
  const transcript = (result.transcript || "").trim();
  const segments = result.speech_segments || [];
  const scams = result.scam_patterns || [];
  const claims = result.factcheck_claims || [];

  if (!transcript && scams.length === 0 && claims.length === 0 && result.case.media_type === "image") {
    return null;
  }

  return (
    <section className="rounded-2xl border border-lab-border bg-lab-surface/90 p-4 sm:p-5 space-y-4">
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
            <MessageSquareText className="h-4 w-4 text-lab-tealGlow" />
            <h3>{t.transcriptTitle}</h3>
          </div>
          {result.speech_language && (
            <span className="rounded-lg border border-lab-teal/40 bg-lab-teal/10 px-2.5 py-0.5 text-xs font-mono text-lab-tealGlow">
              lang={result.speech_language} ({((result.asr_confidence || 0) * 100).toFixed(0)}%)
            </span>
          )}
        </div>

        {transcript ? (
          <div className="space-y-2">
            <blockquote className="rounded-xl border border-lab-border bg-lab-panel/70 p-3 text-xs sm:text-sm text-slate-200 leading-relaxed">
              {transcript}
            </blockquote>
            {segments.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {segments.slice(0, 10).map((seg, i) => {
                  const sec = parseSegStartSeconds(seg.start);
                  return (
                    <button
                      key={i}
                      type="button"
                      disabled={sec === null || !onSeekTo}
                      onClick={() => sec !== null && onSeekTo?.(sec)}
                      className="rounded-lg border border-lab-border bg-lab-panel px-2 py-1 text-left text-[11px] font-mono text-slate-300 hover:border-lab-tealGlow focus:outline-none focus:ring-2 focus:ring-lab-tealGlow disabled:opacity-70"
                    >
                      <span className="text-lab-tealGlow">[{seg.start}-{seg.end}]</span> {seg.text}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <p className="text-xs text-lab-muted">{t.noSpeechDetected}</p>
        )}
      </div>

      {/* Scam-Pattern Warnings */}
      {scams.length > 0 && (
        <div className="rounded-xl border border-lab-red/40 bg-lab-red/10 p-3.5 space-y-1.5">
          <div className="flex items-center gap-1.5 text-xs font-bold text-red-200">
            <AlertOctagon className="h-4 w-4 text-lab-red" />
            <span>{t.scamWarningsTitle}</span>
          </div>
          {scams.map((s, idx) => (
            <p key={idx} className="text-xs text-red-100">
              <strong className="font-mono">{s.category}:</strong> {s.warning}
            </p>
          ))}
        </div>
      )}

      {/* Fact-Check Claims Table */}
      <div className="space-y-2">
        <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
          <Scale className="h-4 w-4 text-lab-tealGlow" />
          <h4>{t.factCheckTitle}</h4>
        </div>
        {claims.length === 0 ? (
          <p className="text-xs text-lab-muted">{t.noClaimsFound}</p>
        ) : (
          <div className="overflow-x-auto rounded-xl border border-lab-border">
            <table className="w-full min-w-[480px] text-left text-xs">
              <thead className="bg-lab-panel text-lab-muted font-mono">
                <tr>
                  <th className="px-3 py-2">{t.colClaim}</th>
                  <th className="px-3 py-2">{t.colStatus}</th>
                  <th className="px-3 py-2">{t.colSources}</th>
                  <th className="px-3 py-2">{t.colReason}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-lab-border/70 bg-lab-surface/60">
                {claims.map((c, idx) => {
                  const statusCls =
                    c.verdict === "SUPPORTED"
                      ? "text-lab-emerald"
                      : c.verdict === "CONTRADICTED"
                        ? "text-lab-red"
                        : "text-lab-amber";
                  return (
                    <tr key={idx}>
                      <td className="px-3 py-2 text-slate-100">{c.claim}</td>
                      <td className={`px-3 py-2 font-mono font-bold ${statusCls}`}>{c.verdict}</td>
                      <td className="px-3 py-2 space-y-1">
                        {c.sources?.length ? (
                          c.sources.slice(0, 2).map((u, sidx) => (
                            <a
                              key={sidx}
                              href={u}
                              target="_blank"
                              rel="noreferrer"
                              className="block truncate max-w-[180px] text-lab-tealGlow underline"
                            >
                              {u}
                            </a>
                          ))
                        ) : (
                          <span className="text-lab-muted">-</span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-lab-muted">{c.rationale}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

