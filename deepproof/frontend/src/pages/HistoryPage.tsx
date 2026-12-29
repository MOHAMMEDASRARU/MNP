import { History } from "lucide-react";
import type { UIMessages } from "../i18n";

export function HistoryPage({ t }: { t: UIMessages }) {
  return (
    <div className="mx-auto max-w-4xl rounded-2xl border border-lab-border bg-lab-surface/80 p-8 space-y-3">
      <div className="inline-flex items-center gap-2 text-lab-tealGlow">
        <History className="h-5 w-5" />
        <h2 className="text-xl font-bold">{t.historyStubTitle}</h2>
      </div>
      <p className="text-sm text-lab-muted">{t.historyStubBody}</p>
    </div>
  );
}

