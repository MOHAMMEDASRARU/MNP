import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  CheckCircle2,
  Clock,
  Loader2,
  RotateCcw,
  ShieldAlert,
  SkipForward,
  Cpu,
  ShieldCheck,
  Wifi,
  WifiOff,
  FileSearch,
  Eye,
  Layers,
  Sparkles,
  Mic,
  AudioWaveform,
  Video,
  Globe,
} from "lucide-react";
import {
  getJobEventsUrl,
  getJobStatus,
  type AnalysisResultPayload,
  type JobSSEEvent,
  type ToolOutputItem,
} from "../api/client";
import type { UIMessages } from "../i18n";

export type StepState = "queued" | "running" | "done" | "skipped" | "failed";

interface StepCardData {
  id: string;
  label: string;
  state: StepState;
  finding: string;
  score?: number;
  confidence?: number;
}

interface ToolDef {
  id: string;
  label: string;
  icon: typeof FileSearch;
}

const TOOL_CATALOG: ToolDef[] = [
  { id: "metadata", label: "metadata", icon: FileSearch },
  { id: "image_detector", label: "image_detector", icon: Eye },
  { id: "reconstruction", label: "reconstruction", icon: Layers },
  { id: "physics_checker", label: "physics_checker", icon: Sparkles },
  { id: "semantic_inspector", label: "semantic_inspector", icon: Cpu },
  { id: "asr", label: "asr", icon: Mic },
  { id: "voice_detector", label: "voice_detector", icon: AudioWaveform },
  { id: "lipsync", label: "lipsync", icon: Video },
  { id: "factcheck", label: "factcheck", icon: Globe },
];

const CLAUDE_TOOL_TO_CANONICAL: Record<string, string> = {
  inspect_metadata: "metadata",
  detect_image_forgery: "image_detector",
  test_vae_reconstruction: "reconstruction",
  check_facial_physics: "physics_checker",
  inspect_semantics: "semantic_inspector",
  transcribe_audio: "asr",
  detect_voice_spoof: "voice_detector",
  check_lipsync: "lipsync",
  factcheck_claims: "factcheck",
};

function detectActiveStepFromMessage(message: string): string | null {
  const lower = message.toLowerCase();

  // Check Claude dynamic agent messages: "Agent running tool X/Y: <name>..."
  for (const [alias, canon] of Object.entries(CLAUDE_TOOL_TO_CANONICAL)) {
    if (lower.includes(alias) || lower.includes(canon)) {
      return canon;
    }
  }

  if (lower.includes("metadata") || lower.includes("c2pa")) return "metadata";
  if (lower.includes("clip/vit") || lower.includes("grad-cam") || lower.includes("visual detector")) {
    return "image_detector";
  }
  if (lower.includes("vae") || lower.includes("reconstruction")) return "reconstruction";
  if (lower.includes("lighting") || lower.includes("catchlight") || lower.includes("seam")) {
    return "physics_checker";
  }
  if (lower.includes("semantic")) return "semantic_inspector";
  if (lower.includes("transcrib") || lower.includes("whisper")) return "asr";
  if (lower.includes("wav2vec") || lower.includes("voice-clone")) return "voice_detector";
  if (lower.includes("lip") || lower.includes("synchronization")) return "lipsync";
  if (lower.includes("scam patterns") || lower.includes("factual claims") || lower.includes("factcheck")) {
    return "factcheck";
  }
  if (lower.includes("self-verification") || lower.includes("mask-and-retest")) return "verifier";
  if (
    lower.includes("calibrat") ||
    lower.includes("fusing") ||
    lower.includes("detective agent") ||
    lower.includes("pdf screening report")
  ) {
    return "agent";
  }
  return null;
}

function initialStepsMap(): Record<string, StepState> {
  const map: Record<string, StepState> = { verifier: "queued", agent: "queued" };
  for (const t of TOOL_CATALOG) {
    map[t.id] = "queued";
  }
  return map;
}

interface InvestigationLiveViewProps {
  jobId: string;
  t: UIMessages;
  onJobCompleted?: (result: AnalysisResultPayload) => void;
  onRetryNewUpload?: () => Promise<void> | void;
}

const MAX_SSE_RECONNECTS = 3;

export function InvestigationLiveView({
  jobId,
  t,
  onJobCompleted,
  onRetryNewUpload,
}: InvestigationLiveViewProps) {
  const [stepStates, setStepStates] = useState<Record<string, StepState>>(() => initialStepsMap());
  const [progress, setProgress] = useState<number>(0);
  const [statusMessage, setStatusMessage] = useState<string>(t.awaitingSignal);
  const [sseMode, setSseMode] = useState<"connecting" | "live" | "reconnecting" | "completed" | "error">(
    "connecting"
  );
  const [sseErrorText, setSseErrorText] = useState<string | null>(null);
  const [reconnectAttempt, setReconnectAttempt] = useState<number>(0);
  const [result, setResult] = useState<AnalysisResultPayload | null>(null);
  const [streamNonce, setStreamNonce] = useState<number>(0);

  const terminalRef = useRef(false);
  const currentRunningRef = useRef<string | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);

  const resetForJob = useCallback(() => {
    terminalRef.current = false;
    currentRunningRef.current = null;
    setStepStates(initialStepsMap());
    setProgress(0);
    setStatusMessage(t.awaitingSignal);
    setSseMode("connecting");
    setSseErrorText(null);
    setReconnectAttempt(0);
    setResult(null);
  }, [t.awaitingSignal]);

  useEffect(() => {
    resetForJob();
  }, [jobId, resetForJob]);

  const applyProgressEvent = useCallback((ev: JobSSEEvent) => {
    setProgress(ev.progress ?? 0);
    if (ev.message) setStatusMessage(ev.message);

    const active = detectActiveStepFromMessage(ev.message || "");
    if (active) {
      setStepStates((prev) => {
        const next = { ...prev };
        const prevActive = currentRunningRef.current;
        if (prevActive && prevActive !== active && next[prevActive] === "running") {
          next[prevActive] = "done";
        }
        // Mark any skipped intermediate deterministic tools before verifier/agent as done if previously running
        if (active === "verifier" || active === "agent") {
          for (const td of TOOL_CATALOG) {
            if (next[td.id] === "running") next[td.id] = "done";
          }
          if (active === "agent" && next.verifier === "running") {
            next.verifier = "done";
          }
        }
        if (next[active] !== "done") {
          next[active] = "running";
        }
        currentRunningRef.current = active;
        return next;
      });
    }
  }, []);

  const hydrateFinalSnapshot = useCallback(async () => {
    const snap = await getJobStatus(jobId);
    setProgress(snap.progress);
    setStatusMessage(snap.message);
    if (snap.status === "completed" && snap.result) {
      terminalRef.current = true;
      const res = snap.result;
      setResult(res);
      setSseMode("completed");
      setSseErrorText(null);
      setStepStates(() => {
        const finalMap: Record<string, StepState> = {
          verifier: "done",
          agent: "done",
        };
        const skippedSet = new Set(
          (res.agent_output?.tools_skipped || []).map((s) => s.tool)
        );
        for (const td of TOOL_CATALOG) {
          const info = res.tools?.[td.id];
          if (info && info.applicable) {
            finalMap[td.id] = "done";
          } else if (info || skippedSet.has(td.id)) {
            finalMap[td.id] = "skipped";
          } else {
            finalMap[td.id] = "skipped";
          }
        }
        return finalMap;
      });
      onJobCompleted?.(res);
      return true;
    }
    if (snap.status === "failed") {
      terminalRef.current = true;
      setSseMode("error");
      setSseErrorText(snap.error || snap.message || "Job execution failed.");
      setStepStates((prev) => {
        const next = { ...prev };
        for (const key of Object.keys(next)) {
          if (next[key] === "running") next[key] = "failed";
        }
        return next;
      });
      return true;
    }
    return false;
  }, [jobId, onJobCompleted]);

  useEffect(() => {
    if (!jobId || terminalRef.current) return;

    let es: EventSource | null = null;
    let cancelled = false;
    let localRetries = 0;

    const connect = () => {
      if (cancelled || terminalRef.current) return;
      setSseMode(localRetries === 0 ? "connecting" : "reconnecting");
      es = new EventSource(getJobEventsUrl(jobId));

      const onEventPayload = (rawEvent: MessageEvent) => {
        if (cancelled) return;
        setSseMode("live");
        setSseErrorText(null);
        setReconnectAttempt(0);
        try {
          const parsed = JSON.parse(rawEvent.data) as JobSSEEvent;
          applyProgressEvent(parsed);
        } catch {
          // Ignore malformed keepalive/event JSON
        }
      };

      es.addEventListener("queued", onEventPayload);
      es.addEventListener("progress", onEventPayload);

      es.addEventListener("completed", (rawEvent: MessageEvent) => {
        if (cancelled) return;
        try {
          const parsed = JSON.parse(rawEvent.data) as JobSSEEvent;
          applyProgressEvent(parsed);
        } catch {
          // Ignore
        }
        es?.close();
        hydrateFinalSnapshot().catch((err) => {
          if (!cancelled) {
            setSseMode("error");
            setSseErrorText(err instanceof Error ? err.message : String(err));
          }
        });
      });

      es.addEventListener("failed", (rawEvent: MessageEvent) => {
        if (cancelled) return;
        terminalRef.current = true;
        try {
          const parsed = JSON.parse(rawEvent.data) as JobSSEEvent;
          setSseErrorText(parsed.message || "Job failed.");
        } catch {
          setSseErrorText("Job failed.");
        }
        setSseMode("error");
        es?.close();
        void hydrateFinalSnapshot();
      });

      es.onerror = () => {
        if (cancelled || terminalRef.current) {
          es?.close();
          return;
        }
        es?.close();

        // Always check job snapshot first in case job already completed right before disconnect
        void hydrateFinalSnapshot()
          .then((isDone) => {
            if (isDone || cancelled || terminalRef.current) return;
            localRetries += 1;
            setReconnectAttempt(localRetries);
            if (localRetries <= MAX_SSE_RECONNECTS) {
              setSseMode("reconnecting");
              setSseErrorText(`SSE connection lost; retry ${localRetries}/${MAX_SSE_RECONNECTS}...`);
              const delayMs = 1000 * localRetries;
              reconnectTimerRef.current = window.setTimeout(connect, delayMs);
            } else {
              setSseMode("error");
              setSseErrorText("SSE stream disconnected after maximum reconnect attempts.");
            }
          })
          .catch(() => {
            if (cancelled || terminalRef.current) return;
            localRetries += 1;
            setReconnectAttempt(localRetries);
            if (localRetries <= MAX_SSE_RECONNECTS) {
              setSseMode("reconnecting");
              reconnectTimerRef.current = window.setTimeout(connect, 1000 * localRetries);
            } else {
              setSseMode("error");
              setSseErrorText("Unable to reach SSE endpoint or job status API.");
            }
          });
      };
    };

    connect();

    return () => {
      cancelled = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      es?.close();
    };
  }, [jobId, streamNonce, applyProgressEvent, hydrateFinalSnapshot]);

  const handleRetryClick = async () => {
    setSseErrorText(null);
    setReconnectAttempt(0);
    // If the job itself failed cleanly on backend, allow re-uploading staged file when callback provided
    if (sseMode === "error" && terminalRef.current && onRetryNewUpload) {
      await onRetryNewUpload();
      return;
    }
    try {
      const done = await hydrateFinalSnapshot();
      if (!done) {
        terminalRef.current = false;
        setStreamNonce((n) => n + 1);
      }
    } catch {
      terminalRef.current = false;
      setStreamNonce((n) => n + 1);
    }
  };

  const toolCards: StepCardData[] = useMemo(() => {
    const skipReasonByTool = new Map<string, string>(
      (result?.agent_output?.tools_skipped || []).map((s) => [s.tool, s.reason])
    );
    return TOOL_CATALOG.map((td) => {
      const state = stepStates[td.id] || "queued";
      const info: ToolOutputItem | undefined = result?.tools?.[td.id];
      let finding = t.awaitingSignal;

      if (info && info.applicable) {
        finding = info.evidence?.[0] || "Completed.";
      } else if (info && !info.applicable) {
        finding = info.evidence?.[0] || skipReasonByTool.get(td.id) || t.stateSkipped;
      } else if (skipReasonByTool.has(td.id)) {
        finding = skipReasonByTool.get(td.id)!;
      } else if (state === "running") {
        finding = statusMessage;
      } else if (state === "done") {
        finding = "Executed; aggregating forensic signal...";
      }

      return {
        id: td.id,
        label: td.label,
        state,
        finding,
        score: info?.applicable ? (info.calibrated_fake_score ?? info.fake_score) : undefined,
        confidence: info?.applicable ? (info.calibrated_confidence ?? info.confidence) : undefined,
      };
    });
  }, [result, stepStates, statusMessage, t.awaitingSignal, t.stateSkipped]);

  const verifierCard: StepCardData = useMemo(() => {
    const state = stepStates.verifier || "queued";
    let finding = t.awaitingSignal;
    if (result?.verification?.summary_line) {
      finding = result.verification.summary_line;
    } else if (state === "running") {
      finding = statusMessage;
    } else if (state === "done") {
      finding = "Mask & re-test verification finished.";
    }
    return { id: "verifier", label: t.verifierTitle, state, finding };
  }, [result, stepStates.verifier, statusMessage, t.awaitingSignal, t.verifierTitle]);

  const agentCard: StepCardData = useMemo(() => {
    const state = stepStates.agent || "queued";
    let finding = t.awaitingSignal;
    if (result) {
      const gOk = result.grounding ? (result.grounding.ok ? "grounded" : `filtered ${result.grounding.dropped_count || 0}`) : "verified";
      finding = `${result.verdict} (${result.confidence_pct.toFixed(1)}%) · ${result.agent_mode} · ${gOk}`;
    } else if (state === "running") {
      finding = statusMessage;
    }
    return { id: "agent", label: t.agentTitle, state, finding };
  }, [result, stepStates.agent, statusMessage, t.agentTitle, t.awaitingSignal]);

  const stateLabel = (s: StepState): string => {
    if (s === "running") return t.stateRunning;
    if (s === "done") return t.stateDone;
    if (s === "skipped") return t.stateSkipped;
    if (s === "failed") return t.stateFailed;
    return t.stateQueued;
  };

  const stateStyles = (s: StepState): string => {
    if (s === "running") {
      return "border-lab-tealGlow/70 bg-lab-teal/10 shadow-md shadow-lab-teal/15";
    }
    if (s === "done") {
      return "border-lab-emerald/40 bg-lab-panel/90";
    }
    if (s === "failed") {
      return "border-lab-red/50 bg-lab-red/10";
    }
    if (s === "skipped") {
      return "border-lab-border/70 bg-lab-surface/60 opacity-75";
    }
    return "border-lab-border bg-lab-panel/50";
  };

  const renderStateBadge = (s: StepState) => {
    if (s === "running") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-lab-teal/50 bg-lab-teal/20 px-2 py-0.5 text-[11px] font-mono text-lab-tealGlow">
          <Loader2 className="h-3 w-3 animate-spin" />
          {stateLabel(s)}
        </span>
      );
    }
    if (s === "done") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-lab-emerald/40 bg-lab-emerald/15 px-2 py-0.5 text-[11px] font-mono text-emerald-300">
          <CheckCircle2 className="h-3 w-3" />
          {stateLabel(s)}
        </span>
      );
    }
    if (s === "skipped") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-slate-600 bg-slate-800/70 px-2 py-0.5 text-[11px] font-mono text-slate-300">
          <SkipForward className="h-3 w-3" />
          {stateLabel(s)}
        </span>
      );
    }
    if (s === "failed") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-lab-red/50 bg-lab-red/20 px-2 py-0.5 text-[11px] font-mono text-red-300">
          <ShieldAlert className="h-3 w-3" />
          {stateLabel(s)}
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-lab-border bg-lab-surface px-2 py-0.5 text-[11px] font-mono text-lab-muted">
        <Clock className="h-3 w-3" />
        {stateLabel(s)}
      </span>
    );
  };

  const pct = Math.round(Math.max(0, Math.min(1, progress)) * 100);

  return (
    <section
      data-testid="investigation-live-view"
      className="rounded-2xl border border-lab-border bg-lab-surface/90 p-5 sm:p-6 shadow-2xl shadow-black/50 space-y-5"
    >
      {/* Header + SSE status + Retry */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <h3 className="text-lg font-bold text-slate-100">{t.liveTitle}</h3>
          <p className="text-xs font-mono text-lab-muted">
            Job <span className="text-lab-tealGlow">{jobId}</span> · {statusMessage}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {sseMode === "live" || sseMode === "connecting" ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-lab-teal/40 bg-lab-teal/15 px-3 py-1 text-xs font-mono text-lab-tealGlow">
              <Wifi className="h-3.5 w-3.5 animate-pulse" />
              {t.sseConnected}
            </span>
          ) : sseMode === "reconnecting" ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-lab-amber/40 bg-lab-amber/15 px-3 py-1 text-xs font-mono text-amber-300">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              {t.sseReconnecting} ({reconnectAttempt}/{MAX_SSE_RECONNECTS})
            </span>
          ) : sseMode === "completed" ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-lab-emerald/40 bg-lab-emerald/15 px-3 py-1 text-xs font-mono text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              {t.sseCompleted}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-lab-red/40 bg-lab-red/15 px-3 py-1 text-xs font-mono text-red-300">
              <WifiOff className="h-3.5 w-3.5" />
              {t.sseError}
            </span>
          )}

          {(sseMode === "error" || sseMode === "reconnecting") && (
            <button
              type="button"
              onClick={handleRetryClick}
              data-testid="sse-retry-btn"
              className="inline-flex items-center gap-1.5 rounded-lg border border-lab-teal/50 bg-lab-teal/20 px-3 py-1 text-xs font-semibold text-lab-tealGlow hover:bg-lab-teal/30 transition-colors"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              {t.retryBtn}
            </button>
          )}
        </div>
      </div>

      {/* Overall progress bar */}
      <div className="space-y-1">
        <div className="flex justify-between text-xs font-mono text-lab-muted">
          <span>{statusMessage}</span>
          <span>{pct}%</span>
        </div>
        <div className="h-2 w-full overflow-hidden rounded-full bg-lab-panel border border-lab-border">
          <motion.div
            animate={{ width: `${pct}%` }}
            transition={{ duration: 0.3, ease: "easeOut" }}
            className="h-full bg-gradient-to-r from-lab-teal to-lab-tealGlow"
          />
        </div>
      </div>

      {sseErrorText && (
        <div className="flex items-center justify-between gap-2 rounded-xl border border-lab-red/40 bg-lab-red/10 px-4 py-2.5 text-xs text-red-200">
          <span>{sseErrorText}</span>
          <button
            type="button"
            onClick={handleRetryClick}
            className="shrink-0 underline font-semibold text-lab-tealGlow"
          >
            {t.retryBtn}
          </button>
        </div>
      )}

      {/* Forensic Tool Cards */}
      <div className="space-y-2.5">
        <h4 className="text-xs font-mono uppercase tracking-wider text-lab-muted">
          {t.toolsGridTitle}
        </h4>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {toolCards.map((card) => {
            const def = TOOL_CATALOG.find((x) => x.id === card.id)!;
            const Icon = def.icon;
            return (
              <motion.div
                key={card.id}
                layout
                data-testid={`tool-card-${card.id}`}
                data-state={card.state}
                className={`rounded-xl border p-3.5 transition-colors space-y-2 ${stateStyles(card.state)}`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Icon className="h-4 w-4 shrink-0 text-lab-tealGlow" />
                    <span className="truncate font-mono text-xs font-semibold text-slate-100">
                      {card.label}
                    </span>
                  </div>
                  {renderStateBadge(card.state)}
                </div>

                {card.score !== undefined && (
                  <div className="flex items-center gap-2 text-[11px] font-mono">
                    <span className="rounded bg-lab-surface px-1.5 py-0.5 text-slate-200 border border-lab-border">
                      fake={card.score.toFixed(2)}
                    </span>
                    <span className="rounded bg-lab-surface px-1.5 py-0.5 text-lab-muted border border-lab-border">
                      conf={(card.confidence ?? 0).toFixed(2)}
                    </span>
                  </div>
                )}

                <p className="text-xs text-lab-muted leading-relaxed line-clamp-3">
                  {card.finding}
                </p>
              </motion.div>
            );
          })}
        </div>
      </div>

      {/* Self-Verification & Agent Synthesis Steps */}
      <div className="space-y-2.5">
        <h4 className="text-xs font-mono uppercase tracking-wider text-lab-muted">
          {t.pipelineStepsTitle}
        </h4>
        <div className="grid gap-3 sm:grid-cols-2">
          {[
            { card: verifierCard, icon: ShieldCheck, testId: "step-card-verifier" },
            { card: agentCard, icon: Cpu, testId: "step-card-agent" },
          ].map(({ card, icon: StepIcon, testId }) => (
            <motion.div
              key={card.id}
              layout
              data-testid={testId}
              data-state={card.state}
              className={`rounded-xl border p-4 transition-colors space-y-2 ${stateStyles(card.state)}`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <StepIcon className="h-4 w-4 text-lab-tealGlow" />
                  <span className="text-sm font-semibold text-slate-100">{card.label}</span>
                </div>
                {renderStateBadge(card.state)}
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">{card.finding}</p>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  );
}

