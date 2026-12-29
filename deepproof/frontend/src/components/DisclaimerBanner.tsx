import { AlertTriangle } from "lucide-react";
import type { UIMessages } from "../i18n";

interface DisclaimerBannerProps {
  t: UIMessages;
}

export function DisclaimerBanner({ t }: DisclaimerBannerProps) {
  return (
    <div
      role="note"
      className="border-b border-lab-amber/30 bg-lab-amber/10 px-4 py-2.5 text-xs sm:text-sm text-amber-100"
    >
      <div className="mx-auto flex max-w-6xl items-start gap-2.5">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-lab-amber" />
        <p className="leading-relaxed">
          <span className="font-bold tracking-wide text-lab-amber">{t.disclaimerTitle}:</span>{" "}
          {t.disclaimerBody}
        </p>
      </div>
    </div>
  );
}

