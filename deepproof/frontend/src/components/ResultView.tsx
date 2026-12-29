import { useCallback, useRef } from "react";
import type { AnalysisResultPayload } from "../api/client";
import type { UIMessages } from "../i18n";
import { VerdictHero } from "./VerdictHero";
import { HeatmapSlider } from "./HeatmapSlider";
import { CluesChecklist } from "./CluesChecklist";
import { ToolsAccordion } from "./ToolsAccordion";
import { TranscriptFactCheck } from "./TranscriptFactCheck";
import { TimelinePlayerSection } from "./TimelinePlayerSection";
import { ReportAndFeedbackCard } from "./ReportAndFeedbackCard";

interface ResultViewProps {
  jobId: string;
  result: AnalysisResultPayload;
  t: UIMessages;
}

export function ResultView({ jobId, result, t }: ResultViewProps) {
  const mediaRef = useRef<HTMLVideoElement | HTMLAudioElement | null>(null);

  const handleSeekTo = useCallback((seconds: number) => {
    const el = mediaRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, seconds);
    const playPromise = el.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch(() => {
        // Ignore browser autoplay block; seek position still applies cleanly
      });
    }
  }, []);

  return (
    <div data-testid="result-view" className="space-y-5">
      <VerdictHero result={result} t={t} />

      <div className="grid gap-5 lg:grid-cols-12 items-start">
        <div className="lg:col-span-6 space-y-5 min-w-0">
          <HeatmapSlider result={result} t={t} />
          <TimelinePlayerSection
            result={result}
            t={t}
            mediaRef={mediaRef}
            onSeekTo={handleSeekTo}
          />
        </div>

        <div className="lg:col-span-6 space-y-5 min-w-0">
          <CluesChecklist result={result} t={t} />
          <ToolsAccordion result={result} t={t} />
        </div>
      </div>

      <TranscriptFactCheck result={result} t={t} onSeekTo={handleSeekTo} />

      <ReportAndFeedbackCard jobId={jobId} result={result} t={t} />
    </div>
  );
}

