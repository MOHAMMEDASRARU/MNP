import { useCallback, useRef, useState } from "react";
import { SlidersHorizontal, AudioWaveform } from "lucide-react";
import { toOutputsUrl, type AnalysisResultPayload } from "../api/client";
import type { UIMessages } from "../i18n";

interface HeatmapSliderProps {
  result: AnalysisResultPayload;
  t: UIMessages;
}

export function HeatmapSlider({ result, t }: HeatmapSliderProps) {
  const [sliderPct, setSliderPct] = useState<number>(50);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const beforeUrl =
    toOutputsUrl(result.case.analysis_image_path) ||
    result.thumbnail_url ||
    toOutputsUrl(result.case.thumbnail_path) ||
    toOutputsUrl(result.case.frame_paths?.[0]);

  const afterUrl = result.heatmap_url || toOutputsUrl(result.best_heatmap_path);
  const voicePlotUrl = result.voice_timeline_url || toOutputsUrl(result.voice_timeline_path);

  const updateFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const raw = ((clientX - rect.left) / rect.width) * 100;
    setSliderPct(Math.max(0, Math.min(100, Math.round(raw))));
  }, []);

  if (!beforeUrl && !afterUrl && !voicePlotUrl) {
    return null;
  }

  return (
    <section className="rounded-2xl border border-lab-border bg-lab-surface/90 p-4 sm:p-5 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
          {afterUrl ? (
            <SlidersHorizontal className="h-4 w-4 text-lab-tealGlow" />
          ) : (
            <AudioWaveform className="h-4 w-4 text-lab-tealGlow" />
          )}
          <h3>{t.heatmapTitle}</h3>
        </div>
        {afterUrl && (
          <span className="font-mono text-xs text-lab-tealGlow">{sliderPct}%</span>
        )}
      </div>

      {beforeUrl && afterUrl ? (
        <div className="space-y-3">
          <div
            ref={containerRef}
            onPointerDown={(e) => {
              draggingRef.current = true;
              (e.currentTarget as HTMLDivElement).setPointerCapture(e.pointerId);
              updateFromClientX(e.clientX);
            }}
            onPointerMove={(e) => {
              if (draggingRef.current) updateFromClientX(e.clientX);
            }}
            onPointerUp={() => {
              draggingRef.current = false;
            }}
            className="relative w-full overflow-hidden rounded-xl border border-lab-border bg-black/60 select-none touch-none max-h-[420px] flex items-center justify-center"
          >
            {/* Base (Original / Before) */}
            <img
              src={beforeUrl}
              alt={t.heatmapBeforeLabel}
              className="block w-full max-h-[420px] object-contain pointer-events-none"
            />

            {/* Clipped Overlay (Heatmap / After) */}
            <div
              aria-hidden="true"
              style={{ clipPath: `inset(0 ${100 - sliderPct}% 0 0)` }}
              className="absolute inset-0 flex items-center justify-center"
            >
              <img
                src={afterUrl}
                alt={t.heatmapAfterLabel}
                className="block w-full h-full max-h-[420px] object-contain pointer-events-none"
              />
            </div>

            {/* Divider handle line */}
            <div
              aria-hidden="true"
              style={{ left: `${sliderPct}%` }}
              className="absolute inset-y-0 w-0.5 bg-lab-tealGlow shadow-[0_0_10px_rgba(45,212,191,0.9)] pointer-events-none"
            >
              <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-lab-tealGlow bg-lab-bg px-1.5 py-1 text-[10px] font-mono text-lab-tealGlow shadow">
                ||
              </div>
            </div>

            <span className="pointer-events-none absolute left-2.5 top-2.5 rounded bg-black/75 px-2 py-0.5 text-[11px] font-mono text-slate-100">
              {t.heatmapAfterLabel}
            </span>
            <span className="pointer-events-none absolute right-2.5 top-2.5 rounded bg-black/75 px-2 py-0.5 text-[11px] font-mono text-slate-100">
              {t.heatmapBeforeLabel}
            </span>
          </div>

          <input
            type="range"
            min={0}
            max={100}
            value={sliderPct}
            aria-label={t.heatmapSliderAria}
            onChange={(e) => setSliderPct(Number(e.target.value))}
            className="w-full accent-lab-teal cursor-pointer focus:outline-none focus:ring-2 focus:ring-lab-tealGlow rounded"
          />
        </div>
      ) : voicePlotUrl ? (
        <div className="overflow-hidden rounded-xl border border-lab-border bg-black/40">
          <img
            src={voicePlotUrl}
            alt="Voice-clone score waveform timeline"
            className="w-full object-contain max-h-[340px]"
          />
        </div>
      ) : beforeUrl ? (
        <div className="overflow-hidden rounded-xl border border-lab-border bg-black/40">
          <img
            src={beforeUrl}
            alt={t.heatmapBeforeLabel}
            className="w-full object-contain max-h-[340px]"
          />
        </div>
      ) : null}
    </section>
  );
}

