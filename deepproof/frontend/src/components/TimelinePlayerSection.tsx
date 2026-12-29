import { useMemo, useState, type RefObject } from "react";
import {
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { Play, Clock3 } from "lucide-react";
import { toOutputsUrl, type AnalysisResultPayload } from "../api/client";
import type { UIMessages } from "../i18n";

export interface SeekableSegment {
  label: string;
  startSec: number;
  endSec: number;
  score: number;
  source: string;
}

interface TimelinePlayerSectionProps {
  result: AnalysisResultPayload;
  t: UIMessages;
  mediaRef: RefObject<HTMLVideoElement | HTMLAudioElement | null>;
  onSeekTo: (seconds: number) => void;
}

export function TimelinePlayerSection({
  result,
  t,
  mediaRef,
  onSeekTo,
}: TimelinePlayerSectionProps) {
  const [activeSec, setActiveSec] = useState<number | null>(null);
  const mediaType = result.case.media_type;

  const mediaUrl =
    toOutputsUrl(result.case.original_path) ||
    (mediaType === "audio" ? toOutputsUrl(result.case.audio_path) : null);

  const segments: SeekableSegment[] = useMemo(() => {
    const out: SeekableSegment[] = [];

    // 1. Voice-clone 4s timeline windows (audio or video)
    for (const w of result.voice_timeline?.timeline || []) {
      out.push({
        label: `${w.start_sec.toFixed(1)}s`,
        startSec: w.start_sec,
        endSec: w.end_sec,
        score: Number(w.score.toFixed(2)),
        source: "voice",
      });
    }

    // 2. Lip-sync suspicious ranges in ms (bbox: [s_ms, 0, e_ms, 1])
    for (const reg of result.tools?.lipsync?.regions || []) {
      if (Array.isArray(reg.bbox) && reg.bbox.length === 4) {
        const s = Number(reg.bbox[0]) / 1000;
        const e = Number(reg.bbox[2]) / 1000;
        out.push({
          label: `${s.toFixed(1)}s`,
          startSec: Number(s.toFixed(2)),
          endSec: Number(e.toFixed(2)),
          score: Number(reg.score.toFixed(2)),
          source: "lipsync",
        });
      }
    }

    // 3. Fallback to sampled video frame timestamps if video had silent audio
    if (out.length === 0 && mediaType === "video" && (result.case.frame_timestamps?.length || 0) > 0) {
      const frameScore = Number(
        (
          result.tools?.image_detector?.calibrated_fake_score ??
          result.tools?.image_detector?.fake_score ??
          result.fused_fake_score
        ).toFixed(2)
      );
      for (const ts of result.case.frame_timestamps || []) {
        out.push({
          label: `${ts.toFixed(1)}s`,
          startSec: ts,
          endSec: ts,
          score: frameScore,
          source: "frame",
        });
      }
    }

    return out;
  }, [result, mediaType]);

  if (mediaType === "image" && segments.length === 0) {
    return null;
  }

  const handleSeek = (sec: number) => {
    setActiveSec(sec);
    onSeekTo(sec);
  };

  return (
    <section className="rounded-2xl border border-lab-border bg-lab-surface/90 p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
          <Clock3 className="h-4 w-4 text-lab-tealGlow" />
          <h3>{t.timelineTitle}</h3>
        </div>
        {activeSec !== null && (
          <span className="rounded bg-lab-teal/15 px-2 py-0.5 text-xs font-mono text-lab-tealGlow border border-lab-teal/40">
            Seek: {activeSec.toFixed(2)}s
          </span>
        )}
      </div>

      {/* Responsive native media player */}
      {mediaUrl && mediaType === "video" && (
        <video
          ref={mediaRef as RefObject<HTMLVideoElement>}
          src={mediaUrl}
          controls
          playsInline
          className="w-full max-h-[320px] rounded-xl border border-lab-border bg-black"
        />
      )}
      {mediaUrl && mediaType === "audio" && (
        <audio
          ref={mediaRef as RefObject<HTMLAudioElement>}
          src={mediaUrl}
          controls
          className="w-full rounded-lg"
        />
      )}

      {/* Recharts Interactive Timeline */}
      {segments.length > 0 ? (
        <div className="space-y-2.5">
          <p className="text-xs text-lab-muted">{t.timelineSeekHint}</p>
          <div className="h-48 w-full min-w-0 rounded-xl border border-lab-border bg-lab-panel/60 p-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={segments} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#1d2b44" />
                <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#1d2b44" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0b1220",
                    borderColor: "#1d2b44",
                    borderRadius: "8px",
                    fontSize: "12px",
                    color: "#e2e8f0",
                  }}
                />
                <Bar
                  dataKey="score"
                  radius={[4, 4, 0, 0]}
                  cursor="pointer"
                  onClick={(barData) => {
                    const sec = Number((barData as unknown as SeekableSegment)?.startSec ?? 0);
                    handleSeek(sec);
                  }}
                >
                  {segments.map((entry, idx) => (
                    <Cell
                      key={`${entry.label}-${idx}`}
                      fill={entry.score >= 0.55 ? "#ef4444" : entry.score >= 0.4 ? "#f59e0b" : "#14b8a6"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Keyboard-accessible timestamp seek chips */}
          <div className="flex flex-wrap gap-1.5">
            {segments.map((seg, idx) => (
              <button
                key={`${seg.source}-${seg.startSec}-${idx}`}
                type="button"
                onClick={() => handleSeek(seg.startSec)}
                className="inline-flex items-center gap-1 rounded-lg border border-lab-border bg-lab-panel px-2.5 py-1 text-xs font-mono text-slate-200 hover:border-lab-tealGlow hover:text-lab-tealGlow focus:outline-none focus:ring-2 focus:ring-lab-tealGlow"
              >
                <Play className="h-3 w-3 text-lab-tealGlow" />
                <span>
                  {seg.startSec.toFixed(1)}s ({seg.score.toFixed(2)})
                </span>
              </button>
            ))}
          </div>
        </div>
      ) : (
        <p className="text-xs text-lab-muted">{t.timelineNoEvents}</p>
      )}
    </section>
  );
}

