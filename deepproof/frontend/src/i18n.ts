export type LangCode = "en" | "ta" | "hi";

export const LANGUAGE_OPTIONS: { code: LangCode; label: string; native: string }[] = [
  { code: "en", label: "English", native: "English" },
  { code: "ta", label: "Tamil", native: "தமிழ்" },
  { code: "hi", label: "Hindi", native: "हिन्दी" },
];

export interface UIMessages {
  brandTitle: string;
  brandSubtitle: string;
  navAnalyze: string;
  navHistory: string;
  navAbout: string;
  disclaimerTitle: string;
  disclaimerBody: string;
  langLabel: string;
  uploadTitle: string;
  uploadSubtitle: string;
  dropHeadline: string;
  dropActiveHeadline: string;
  dropHint: string;
  browseBtn: string;
  clearBtn: string;
  selectedFileLabel: string;
  reportLanguageLabel: string;
  analyzeBtn: string;
  uploadingBtn: string;
  scanningStatus: string;
  queuedTitle: string;
  jobIdLabel: string;
  statusLabel: string;
  nextStepHint: string;
  unsupportedTypeError: string;
  uploadFailedError: string;
  historyStubTitle: string;
  historyStubBody: string;
  aboutStubTitle: string;
  aboutStubBody: string;
  helplineLabel: string;
  liveTitle: string;
  sseConnected: string;
  sseReconnecting: string;
  sseCompleted: string;
  sseError: string;
  retryBtn: string;
  stateQueued: string;
  stateRunning: string;
  stateDone: string;
  stateSkipped: string;
  stateFailed: string;
  verifierTitle: string;
  agentTitle: string;
  toolsGridTitle: string;
  pipelineStepsTitle: string;
  keyFindingLabel: string;
  awaitingSignal: string;
  verdictConfidenceLabel: string;
  fusedScoreLabel: string;
  chipOod: string;
  chipDisagree: string;
  chipCompressed: string;
  chipTruncated: string;
  heatmapTitle: string;
  heatmapBeforeLabel: string;
  heatmapAfterLabel: string;
  heatmapSliderAria: string;
  cluesTitle: string;
  cluesConfirmed: string;
  cluesDiscarded: string;
  noSpatialClues: string;
  toolsAccordionTitle: string;
  skippedToolsTitle: string;
  timelineTitle: string;
  timelineSeekHint: string;
  timelineNoEvents: string;
  transcriptTitle: string;
  factCheckTitle: string;
  scamWarningsTitle: string;
  noSpeechDetected: string;
  noClaimsFound: string;
  colClaim: string;
  colStatus: string;
  colSources: string;
  colReason: string;
  pdfTitle: string;
  pdfSubtitle: string;
  feedbackTitle: string;
  feedbackCorrect: string;
  feedbackIncorrect: string;
  feedbackNotePlaceholder: string;
  feedbackSubmit: string;
  feedbackSaved: string;
}

export const UI_TEXT: Record<LangCode, UIMessages> = {
  en: {
    brandTitle: "DeepProof-GenAI",
    brandSubtitle: "Explainable Multimodal Forensic Screening Lab",
    navAnalyze: "Analyze",
    navHistory: "History",
    navAbout: "About",
    disclaimerTitle: "SCREENING TOOL NOTICE",
    disclaimerBody:
      "DeepProof-GenAI is an automated forensic screening aid designed to guide human judgment. Outputs are probabilistic indicators, NOT final legal proof. Preserve unmodified original evidence.",
    langLabel: "Language",
    uploadTitle: "Submit Media for Forensic Screening",
    uploadSubtitle:
      "Upload an image, video (max 60s analyzed), or audio clip to enqueue multi-tool agentic screening.",
    dropHeadline: "Drag & drop image, video, or audio here",
    dropActiveHeadline: "Release file to stage forensic specimen",
    dropHint: "Supports PNG, JPG, WEBP, MP4, MOV, WAV, MP3, OGG, M4A · Max 100 MB",
    browseBtn: "Select File",
    clearBtn: "Clear",
    selectedFileLabel: "Staged Specimen",
    reportLanguageLabel: "Findings & PDF Report Language",
    analyzeBtn: "Start Forensic Scan",
    uploadingBtn: "Dispatching to Detective Agent...",
    scanningStatus: "FORENSIC SCAN QUEUED — STREAM READY",
    queuedTitle: "Job Queued Successfully",
    jobIdLabel: "Job ID",
    statusLabel: "Status",
    nextStepHint: "Connected to POST /api/analyze. SSE stream & report endpoints are active for this job.",
    unsupportedTypeError: "Unsupported file type. Upload an image, video, or audio file.",
    uploadFailedError: "Upload failed. Ensure the DeepProof FastAPI server is running.",
    historyStubTitle: "Screening History",
    historyStubBody:
      "Case history log view (connected to GET /api/history & DELETE /api/history/{id}) will appear in this route.",
    aboutStubTitle: "Methodology & Cybercrime Reporting",
    aboutStubBody:
      "DeepProof-GenAI orchestrates visual, physical, VAE reconstruction, acoustic, and fact-checking tools with self-verification and calibrated uncertainty.",
    helplineLabel: "India Cybercrime Helpline: 1930 · https://cybercrime.gov.in",
    liveTitle: "Live Investigation Pipeline",
    sseConnected: "SSE Live Stream",
    sseReconnecting: "Reconnecting SSE...",
    sseCompleted: "Pipeline Complete",
    sseError: "Stream Disconnected / Error",
    retryBtn: "Retry",
    stateQueued: "queued",
    stateRunning: "running",
    stateDone: "done",
    stateSkipped: "skipped",
    stateFailed: "failed",
    verifierTitle: "Self-Verification (Mask & Re-Test)",
    agentTitle: "Detective Agent, Calibration & Fusion",
    toolsGridTitle: "Forensic Tool Cards",
    pipelineStepsTitle: "Verification & Agent Synthesis",
    keyFindingLabel: "Key Finding",
    awaitingSignal: "Waiting in queue...",
    verdictConfidenceLabel: "Calibrated Confidence",
    fusedScoreLabel: "Fused Synthetic Risk",
    chipOod: "Unfamiliar AI Generator (OOD)",
    chipDisagree: "Detectors Disagree",
    chipCompressed: "Compressed / Stripped Media",
    chipTruncated: "Duration Capped at 60s",
    heatmapTitle: "Forensic Visual Overlay (Before / After)",
    heatmapBeforeLabel: "Original",
    heatmapAfterLabel: "Heatmap Overlay",
    heatmapSliderAria: "Adjust before and after forensic heatmap comparison slider",
    cluesTitle: "Self-Verification Clues Checklist",
    cluesConfirmed: "VERIFIED",
    cluesDiscarded: "DISCARDED",
    noSpatialClues: "No flagged bounding-box regions required mask-and-retest verification.",
    toolsAccordionTitle: "Tool-by-Tool Forensic Evidence",
    skippedToolsTitle: "Skipped Tools & Reasons",
    timelineTitle: "Media Player & Suspicion Timeline",
    timelineSeekHint: "Click any timeline bar or timestamp chip to seek playback",
    timelineNoEvents: "No timestamped suspicion segments flagged for this clip.",
    transcriptTitle: "Speech Transcript",
    factCheckTitle: "Fact-Check Verification Table",
    scamWarningsTitle: "Scam-Pattern Warnings",
    noSpeechDetected: "No speech transcript available for this file.",
    noClaimsFound: "No checkable factual claims extracted or claim check skipped.",
    colClaim: "Claim",
    colStatus: "Status",
    colSources: "Sources",
    colReason: "Reason",
    pdfTitle: "Download Multilingual Screening Report (PDF)",
    pdfSubtitle: "Includes verdict, SHA-256 evidence metadata, heatmaps, clues checklist & 1930 portal guidance.",
    feedbackTitle: "Reviewer Feedback (Was this screening accurate?)",
    feedbackCorrect: "Yes — Correct",
    feedbackIncorrect: "No — Incorrect",
    feedbackNotePlaceholder: "Optional reviewer comment (e.g. authentic phone capture, AI face-swap...)",
    feedbackSubmit: "Submit Feedback",
    feedbackSaved: "Feedback logged to outputs/feedback.csv",
  },
  ta: {
    brandTitle: "DeepProof-GenAI",
    brandSubtitle: "விளக்கக்கூடிய பன்மொழி தடயவியல் சோதனை ஆய்வகம்",
    navAnalyze: "பகுப்பாய்வு",
    navHistory: "வரலாறு",
    navAbout: "விவரம்",
    disclaimerTitle: "சோதனைக் கருவி அறிவிப்பு",
    disclaimerBody:
      "DeepProof-GenAI என்பது மனிதத் தீர்ப்பிற்கு வழிகாட்ட உதவும் தானியங்கி AI சோதனைக் கருவியாகும். இவை நிகழ்தகவு அறிகுறிகள் மட்டுமே; இறுதி சட்டபூர்வ ஆதாரம் அல்ல. அசல் கோப்பை மாற்றாமல் பாதுகாக்கவும்.",
    langLabel: "மொழி",
    uploadTitle: "தடயவியல் சோதனைக்கு ஊடகத்தைச் சமர்ப்பிக்கவும்",
    uploadSubtitle:
      "படம், காணொளி (அதிகபட்சம் 60 வினாடிகள்), அல்லது ஒலி கோப்பைப் பதிவேற்றவும்.",
    dropHeadline: "படம், காணொளி அல்லது ஒலிக் கோப்பை இங்கே இழுத்து விடவும்",
    dropActiveHeadline: "சோதனைக்காக கோப்பை விடுவிக்கவும்",
    dropHint: "PNG, JPG, WEBP, MP4, MOV, WAV, MP3, OGG, M4A · அதிகபட்சம் 100 MB",
    browseBtn: "கோப்பைத் தேர்ந்தெடுக்கவும்",
    clearBtn: "அழி",
    selectedFileLabel: "தேர்ந்தெடுக்கப்பட்ட கோப்பு",
    reportLanguageLabel: "விளக்கம் மற்றும் PDF அறிக்கை மொழி",
    analyzeBtn: "தடயவியல் சோதனையைத் தொடங்கு",
    uploadingBtn: "சோதனை வரிசையில் சேர்க்கப்படுகிறது...",
    scanningStatus: "சோதனை தொடங்கப்பட்டது — JOB ID தயார்",
    queuedTitle: "சோதனைப் பணி பதிவு செய்யப்பட்டது",
    jobIdLabel: "பணி எண் (Job ID)",
    statusLabel: "நிலை",
    nextStepHint: "POST /api/analyze உடன் இணைக்கப்பட்டது. SSE மற்றும் அறிக்கை இணைப்புகள் தயார்.",
    unsupportedTypeError: "ஆதரிக்கப்படாத கோப்பு வகை. படம், காணொளி அல்லது ஒலி கோப்பைப் பதிவேற்றவும்.",
    uploadFailedError: "பதிவேற்றம் தோல்வியடைந்தது. FastAPI சேவையகம் இயங்குவதை உறுதிப்படுத்தவும்.",
    historyStubTitle: "சோதனை வரலாறு",
    historyStubBody: "முந்தைய வழக்கு பதிவுகள் இந்தப் பகுதியில் காண்பிக்கப்படும்.",
    aboutStubTitle: "முறைமை மற்றும் புகார் வழிகாட்டி",
    aboutStubBody:
      "DeepProof-GenAI பல தடயவியல் கருவிகள், சுய-சரிபார்ப்பு மற்றும் அளவீடு செய்யப்பட்ட நம்பகத்தன்மையுடன் செயல்படுகிறது.",
    helplineLabel: "இந்திய சைபர் குற்ற உதவி எண்: 1930 · https://cybercrime.gov.in",
    liveTitle: "நேரடி தடயவியல் சோதனை ஓட்டம்",
    sseConnected: "SSE நேரடி இணைப்பு",
    sseReconnecting: "மீண்டும் இணைக்கிறது...",
    sseCompleted: "சோதனை முடிந்தது",
    sseError: "இணைப்பு துண்டிக்கப்பட்டது",
    retryBtn: "மீண்டும் முயற்சி",
    stateQueued: "வரிசையில்",
    stateRunning: "இயங்குகிறது",
    stateDone: "முடிந்தது",
    stateSkipped: "தவிர்க்கப்பட்டது",
    stateFailed: "தோல்வி",
    verifierTitle: "சுய-சரிபார்ப்பு (மறைத்து சோதித்தல்)",
    agentTitle: "துப்பறியும் முகவர் மற்றும் அளவீடு",
    toolsGridTitle: "தடயவியல் கருவி அட்டைகள்",
    pipelineStepsTitle: "சரிபார்ப்பு மற்றும் முகவர் படிகள்",
    keyFindingLabel: "முக்கிய கண்டறிதல்",
    awaitingSignal: "வரிசையில் காத்திருக்கிறது...",
    verdictConfidenceLabel: "அளவீடு செய்யப்பட்ட நம்பகத்தன்மை",
    fusedScoreLabel: "ஒருங்கிணைந்த போலி மதிப்பெண்",
    chipOod: "அறியப்படாத AI கருவி (OOD)",
    chipDisagree: "கருவிகள் முரண்படுகின்றன",
    chipCompressed: "சுருக்கப்பட்ட / EXIF இல்லாத கோப்பு",
    chipTruncated: "60 வினாடிகள் வரம்பு",
    heatmapTitle: "முன் / பின் தடயவியல் வெப்பப்பட ஒப்பீடு",
    heatmapBeforeLabel: "அசல்",
    heatmapAfterLabel: "வெப்பப்படம்",
    heatmapSliderAria: "அசல் மற்றும் வெப்பப்பட ஒப்பீட்டு ஸ்லைடரை நகர்த்தவும்",
    cluesTitle: "சுய-சரிபார்ப்பு தடயப் பட்டியல்",
    cluesConfirmed: "உறுதி",
    cluesDiscarded: "நீக்கப்பட்டது",
    noSpatialClues: "சரிபார்க்க வேண்டிய சந்தேகப் பகுதிகள் எதுவும் குறிக்கப்படவில்லை.",
    toolsAccordionTitle: "கருவி வாரியான தடயவியல் சான்றுகள்",
    skippedToolsTitle: "தவிர்க்கப்பட்ட கருவிகள் & காரணங்கள்",
    timelineTitle: "ஊடக இயக்கி மற்றும் சந்தேக காலவரிசை",
    timelineSeekHint: "அந்த நேரத்திற்குச் செல்ல எந்தப் பட்டியையும் தட்டவும்",
    timelineNoEvents: "நேர அடிப்படையிலான சந்தேகப் பகுதிகள் எதுவும் இல்லை.",
    transcriptTitle: "பேச்சு எழுத்து வடிவம்",
    factCheckTitle: "உண்மைச் சரிபார்ப்பு அட்டவணை",
    scamWarningsTitle: "மோசடி எச்சரிக்கைகள்",
    noSpeechDetected: "பேச்சு உரை எதுவும் கண்டறியப்படவில்லை.",
    noClaimsFound: "சரிபார்க்கக்கூடிய கூற்றுகள் எதுவும் இல்லை.",
    colClaim: "கூற்று",
    colStatus: "நிலை",
    colSources: "ஆதாரங்கள்",
    colReason: "காரணம்",
    pdfTitle: "பன்மொழி சோதனை அறிக்கையைப் பதிவிறக்கவும் (PDF)",
    pdfSubtitle: "SHA-256 குறியீடு, வெப்பப்படம், தடயச் சரிபார்ப்பு & 1930 புகார் வழிகாட்டி அடங்கும்.",
    feedbackTitle: "பயனர் கருத்து (இந்த முடிவு சரியானதா?)",
    feedbackCorrect: "ஆம் — சரி",
    feedbackIncorrect: "இல்லை — தவறு",
    feedbackNotePlaceholder: "விருப்பக் குறிப்பு (எ.கா. அசல் கேமரா புகைப்படம், AI குரல்...)",
    feedbackSubmit: "கருத்தைச் சமர்ப்பி",
    feedbackSaved: "கருத்து feedback.csv கோப்பில் பதிவு செய்யப்பட்டது",
  },
  hi: {
    brandTitle: "DeepProof-GenAI",
    brandSubtitle: "व्याख्यात्मक बहुभाषी फ़ोरेंसिक स्क्रीनिंग लैब",
    navAnalyze: "जांच करें",
    navHistory: "इतिहास",
    navAbout: "परिचय",
    disclaimerTitle: "स्क्रीनिंग उपकरण सूचना",
    disclaimerBody:
      "DeepProof-GenAI मानवीय निर्णय में सहायता के लिए एक स्वचालित AI स्क्रीनिंग उपकरण है। ये निष्कर्ष संभाव्य संकेतक मात्र हैं, अंतिम कानूनी प्रमाण नहीं। मूल फ़ाइल को बिना बदले सुरक्षित रखें।",
    langLabel: "भाषा",
    uploadTitle: "फ़ोरेंसिक स्क्रीनिंग के लिए मीडिया अपलोड करें",
    uploadSubtitle:
      "मल्टी-टूल जांच शुरू करने के लिए छवि, वीडियो (अधिकतम 60 सेकंड), या ऑडियो फ़ाइल अपलोड करें।",
    dropHeadline: "छवि, वीडियो या ऑडियो फ़ाइल यहाँ खींचकर छोड़ें",
    dropActiveHeadline: "फ़ाइल जोड़ने के लिए छोड़ें",
    dropHint: "PNG, JPG, WEBP, MP4, MOV, WAV, MP3, OGG, M4A · अधिकतम 100 MB",
    browseBtn: "फ़ाइल चुनें",
    clearBtn: "साफ़ करें",
    selectedFileLabel: "चयनित फ़ाइल",
    reportLanguageLabel: "निष्कर्ष और PDF रिपोर्ट की भाषा",
    analyzeBtn: "फ़ोरेंसिक स्कैन शुरू करें",
    uploadingBtn: "जांच कतार में भेजा जा रहा है...",
    scanningStatus: "जांच कतारबद्ध — JOB ID प्राप्त",
    queuedTitle: "जांच कार्य सफलतापूर्वक कतारबद्ध",
    jobIdLabel: "जॉब आईडी",
    statusLabel: "स्थिति",
    nextStepHint: "POST /api/analyze से सफलतापूर्वक जुड़ा। SSE और रिपोर्ट एंडपॉइंट तैयार हैं।",
    unsupportedTypeError: "असमर्थित फ़ाइल प्रकार। कृपया छवि, वीडियो या ऑडियो अपलोड करें।",
    uploadFailedError: "अपलोड विफल रहा। सुनिश्चित करें कि DeepProof FastAPI सर्वर चल रहा है।",
    historyStubTitle: "स्क्रीनिंग इतिहास",
    historyStubBody: "पिछले जांच मामलों की सूची इस रूट में दिखाई देगी।",
    aboutStubTitle: "कार्यप्रणाली और रिपोर्टिंग मार्गदर्शन",
    aboutStubBody:
      "DeepProof-GenAI दृश्य, भौतिक, पुनर्निर्माण, ध्वनि और तथ्य-जांच उपकरणों को स्व-सत्यापन के साथ जोड़ता है।",
    helplineLabel: "भारत साइबर अपराध हेल्पलाइन: 1930 · https://cybercrime.gov.in",
    liveTitle: "लाइव फ़ोरेंसिक जांच पाइपलाइन",
    sseConnected: "SSE लाइव स्ट्रीम",
    sseReconnecting: "पुनः कनेक्ट हो रहा है...",
    sseCompleted: "जांच पूर्ण",
    sseError: "स्ट्रीम त्रुटि / डिस्कनेक्ट",
    retryBtn: "पुनः प्रयास करें",
    stateQueued: "कतारबद्ध",
    stateRunning: "प्रगति पर",
    stateDone: "पूर्ण",
    stateSkipped: "छोड़ा गया",
    stateFailed: "विफल",
    verifierTitle: "स्व-सत्यापन (मास्क और पुनः परीक्षण)",
    agentTitle: "जासूस एजेंट, कैलिब्रेशन और फ़्यूज़न",
    toolsGridTitle: "फ़ोरेंसिक उपकरण कार्ड",
    pipelineStepsTitle: "सत्यापन और एजेंट चरण",
    keyFindingLabel: "मुख्य निष्कर्ष",
    awaitingSignal: "कतार में प्रतीक्षारत...",
    verdictConfidenceLabel: "कैलिब्रेटेड विश्वास स्तर",
    fusedScoreLabel: "समग्र सिंथेटिक जोखिम",
    chipOod: "अपरिचित AI टूल चेतावनी (OOD)",
    chipDisagree: "उपकरणों में असहमति",
    chipCompressed: "कम्प्रेस्ड / मेटाडेटा-रहित मीडिया",
    chipTruncated: "अवधि 60 सेकंड तक सीमित",
    heatmapTitle: "मूल बनाम हीटमैप स्लाइडर तुलना",
    heatmapBeforeLabel: "मूल",
    heatmapAfterLabel: "हीटमैप",
    heatmapSliderAria: "मूल और हीटमैप तुलना स्लाइडर समायोजित करें",
    cluesTitle: "स्व-सत्यापन संकेत चेकलिस्ट",
    cluesConfirmed: "पुष्ट",
    cluesDiscarded: "अस्वीकृत",
    noSpatialClues: "पुनः परीक्षण के लिए कोई संदिग्ध क्षेत्र चिह्नित नहीं हुआ।",
    toolsAccordionTitle: "उपकरण-वार फ़ोरेंसिक साक्ष्य",
    skippedToolsTitle: "छोड़े गए उपकरण और कारण",
    timelineTitle: "मीडिया प्लेयर और संदेह समयरेखा",
    timelineSeekHint: "सीधे उस समय पर जाने के लिए किसी भी बार या समय पर क्लिक करें",
    timelineNoEvents: "कोई समय-आधारित संदिग्ध खंड नहीं मिला।",
    transcriptTitle: "वाक् प्रतिलेख",
    factCheckTitle: "तथ्य-जांच तालिका",
    scamWarningsTitle: "धोखाधड़ी चेतावनी",
    noSpeechDetected: "कोई वाक् प्रतिलेख उपलब्ध नहीं है।",
    noClaimsFound: "कोई सत्यापन योग्य दावा नहीं मिला या दावा-जांच छोड़ी गई।",
    colClaim: "दावा",
    colStatus: "स्थिति",
    colSources: "स्रोत",
    colReason: "कारण",
    pdfTitle: "बहुभाषी स्क्रीनिंग रिपोर्ट डाउनलोड करें (PDF)",
    pdfSubtitle: "निष्कर्ष, SHA-256, हीटमैप, स्व-सत्यापन और 1930 रिपोर्टिंग मार्गदर्शन शामिल।",
    feedbackTitle: "समीक्षक प्रतिक्रिया (क्या यह परिणाम सही था?)",
    feedbackCorrect: "हाँ — सही",
    feedbackIncorrect: "नहीं — गलत",
    feedbackNotePlaceholder: "वैकल्पिक टिप्पणी (जैसे असली कैमरा फोटो, AI क्लोन आवाज...)",
    feedbackSubmit: "प्रतिक्रिया भेजें",
    feedbackSaved: "प्रतिक्रिया feedback.csv में सहेजी गई",
  },
};

