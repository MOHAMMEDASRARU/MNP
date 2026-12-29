import { NavLink } from "react-router-dom";
import { ShieldCheck, ScanSearch, History, Info, Languages } from "lucide-react";
import type { ReactNode } from "react";
import { LANGUAGE_OPTIONS, type LangCode, type UIMessages } from "../i18n";
import { DisclaimerBanner } from "./DisclaimerBanner";

interface AppShellProps {
  lang: LangCode;
  onLangChange: (lang: LangCode) => void;
  t: UIMessages;
  children: ReactNode;
}

export function AppShell({ lang, onLangChange, t, children }: AppShellProps) {
  const navCls = ({ isActive }: { isActive: boolean }) =>
    [
      "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors",
      isActive
        ? "bg-lab-teal/15 text-lab-tealGlow border border-lab-teal/40"
        : "text-lab-muted hover:text-lab-text hover:bg-lab-panel/80 border border-transparent",
    ].join(" ");

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-30 border-b border-lab-border bg-lab-surface/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-lab-teal/40 bg-lab-teal/10 text-lab-tealGlow shadow-sm shadow-lab-teal/20">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-100">{t.brandTitle}</h1>
              <p className="text-xs text-lab-muted">{t.brandSubtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <nav aria-label="Primary navigation" className="flex items-center gap-1">
              <NavLink to="/" end className={navCls}>
                <ScanSearch className="h-4 w-4" />
                <span>{t.navAnalyze}</span>
              </NavLink>
              <NavLink to="/history" className={navCls}>
                <History className="h-4 w-4" />
                <span>{t.navHistory}</span>
              </NavLink>
              <NavLink to="/about" className={navCls}>
                <Info className="h-4 w-4" />
                <span>{t.navAbout}</span>
              </NavLink>
            </nav>

            <div className="flex items-center gap-1.5 rounded-lg border border-lab-border bg-lab-panel px-2.5 py-1.5">
              <Languages className="h-4 w-4 text-lab-teal" />
              <select
                aria-label={t.langLabel}
                value={lang}
                onChange={(e) => onLangChange(e.target.value as LangCode)}
                className="bg-transparent text-xs font-medium text-slate-100 focus:outline-none cursor-pointer"
              >
                {LANGUAGE_OPTIONS.map((opt) => (
                  <option key={opt.code} value={opt.code} className="bg-lab-surface text-slate-100">
                    {opt.native} ({opt.code.toUpperCase()})
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>
        <DisclaimerBanner t={t} />
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8">{children}</main>

      <footer className="border-t border-lab-border/70 bg-lab-surface/60 px-4 py-3 text-center text-xs text-lab-muted">
        {t.helplineLabel}
      </footer>
    </div>
  );
}

