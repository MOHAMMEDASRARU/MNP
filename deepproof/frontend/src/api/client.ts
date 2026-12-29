import type { LangCode } from "../i18n";

export interface AnalyzeJobCreatedResponse {
  job_id: string;
  status: string;
  language: string;
  filename: string;
  events_url: string;
  result_url: string;
  report_url: string;
}

export interface ToolOutputItem {
  tool: string;
  applicable: boolean;
  fake_score: number;
  confidence: number;
  evidence: string[];
  regions?: Array<{ bbox: number[]; score: number }>;
  heatmap_path?: string | null;
  ood_score?: number | null;
  error?: string | null;
  calibrated_fake_score?: number;
  calibrated_confidence?: number;
}

export interface VerificationDetail {
  tool: string;
  bbox: number[];
  region_score: number;
  baseline_score: number;
  masked_score: number;
  delta: number;
  status: "VERIFIED" | "UNSUPPORTED" | string;
}

export interface SpeechSegment {
  start: string;
  end: string;
  text: string;
}

export interface FactCheckClaim {
  claim: string;
  verdict: "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE" | string;
  rationale: string;
  sources: string[];
}

export interface ScamPatternItem {
  category: string;
  warning: string;
}

export interface TimelineEntry {
  start_sec: number;
  end_sec: number;
  score: number;
}

export interface AnalysisResultPayload {
  agent_mode: string;
  language: string;
  verdict: "REAL" | "LIKELY FAKE" | "INCONCLUSIVE" | string;
  confidence: number;
  confidence_pct: number;
  fused_fake_score: number;
  warnings: string[];
  disagreements: string[];
  ood_score?: number | null;
  is_ood?: boolean;
  case: {
    case_id: string;
    original_path: string;
    filename: string;
    media_type: "image" | "video" | "audio" | string;
    mime_type: string;
    sha256: string;
    file_size_bytes?: number;
    width?: number | null;
    height?: number | null;
    duration_sec?: number | null;
    duration_truncated?: boolean;
    warnings?: string[];
    analysis_image_path?: string | null;
    thumbnail_path?: string | null;
    frame_paths?: string[];
    frame_timestamps?: number[];
    audio_path?: string | null;
  };
  verification?: {
    clues_checked: number;
    clues_confirmed: number;
    clues_discarded: number;
    threshold?: number;
    summary_line: string;
    details?: VerificationDetail[];
  };
  grounding?: {
    ok: boolean;
    dropped_count?: number;
  };
  agent_output: {
    verdict: string;
    confidence: number;
    key_findings: string[];
    tools_used: string[];
    tools_skipped: Array<{ tool: string; reason: string }>;
    disagreements: string[];
    recommendations: string[];
  };
  tools: Record<string, ToolOutputItem>;
  transcript?: string;
  speech_language?: string;
  speech_segments?: SpeechSegment[];
  asr_confidence?: number;
  factcheck_claims?: FactCheckClaim[];
  scam_patterns?: ScamPatternItem[];
  best_heatmap_path?: string | null;
  voice_timeline_path?: string | null;
  voice_timeline?: {
    timeline: TimelineEntry[];
    suspicious_ranges: TimelineEntry[];
  };
  trace_path?: string | null;
  heatmap_url?: string | null;
  thumbnail_url?: string | null;
  voice_timeline_url?: string | null;
  report_url?: string | null;
  trace_url?: string | null;
}

export interface FeedbackPayload {
  case_id: string;
  user_label: "correct" | "incorrect";
  comment?: string;
  verdict?: string;
  confidence_pct?: number;
}

export interface FeedbackResponse {
  status: string;
  case_id: string;
  csv_path: string;
}

export function toOutputsUrl(pathStr?: string | null): string | null {
  if (!pathStr) return null;
  const normalized = pathStr.replace(/\\/g, "/");
  if (normalized.startsWith("/outputs/")) return `${API_BASE}${normalized}`;
  const idx = normalized.toLowerCase().lastIndexOf("/outputs/");
  if (idx >= 0) {
    return `${API_BASE}${normalized.slice(idx)}`;
  }
  return null;
}

export function getJobReportUrl(jobId: string, lang: LangCode): string {
  return `${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/report?lang=${encodeURIComponent(lang)}`;
}

export async function submitFeedback(payload: FeedbackPayload): Promise<FeedbackResponse> {
  const response = await fetch(`${API_BASE}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const err = await response.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // Ignore parse error
    }
    throw new Error(detail);
  }
  return (await response.json()) as FeedbackResponse;
}

export interface JobSnapshotResponse {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  language: string;
  filename: string;
  created_at: string;
  updated_at: string;
  progress: number;
  message: string;
  pdf_path?: string | null;
  error?: string | null;
  result?: AnalysisResultPayload | null;
}

export interface JobSSEEvent {
  event: string;
  job_id: string;
  status: string;
  progress: number;
  message: string;
  timestamp_utc: string;
}

export const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

export function getJobEventsUrl(jobId: string): string {
  return `${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/events`;
}

export async function getJobStatus(jobId: string): Promise<JobSnapshotResponse> {
  const response = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = await response.json();
      if (payload?.detail) detail = String(payload.detail);
    } catch {
      // Ignore parse failure
    }
    throw new Error(detail);
  }
  return (await response.json()) as JobSnapshotResponse;
}

export async function uploadMediaForAnalysis(
  file: File,
  lang: LangCode
): Promise<AnalyzeJobCreatedResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("lang", lang);

  const response = await fetch(`${API_BASE}/api/analyze`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = await response.json();
      if (payload?.detail) {
        detail = String(payload.detail);
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return (await response.json()) as AnalyzeJobCreatedResponse;
}

