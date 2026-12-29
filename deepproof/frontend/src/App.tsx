import { useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { UI_TEXT, type LangCode } from "./i18n";
import { AppShell } from "./components/AppShell";
import { AnalyzeUploadPage } from "./pages/AnalyzeUploadPage";
import { HistoryPage } from "./pages/HistoryPage";
import { AboutPage } from "./pages/AboutPage";

export function App() {
  const [lang, setLang] = useState<LangCode>("en");
  const t = UI_TEXT[lang];

  return (
    <BrowserRouter>
      <AppShell lang={lang} onLangChange={setLang} t={t}>
        <Routes>
          <Route
            path="/"
            element={<AnalyzeUploadPage lang={lang} onLangChange={setLang} t={t} />}
          />
          <Route path="/history" element={<HistoryPage t={t} />} />
          <Route path="/about" element={<AboutPage t={t} />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
    </BrowserRouter>
  );
}

export default App;

