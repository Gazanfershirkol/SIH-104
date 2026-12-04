# VEYLIX — Design System

- **Document Identifier:** `DESIGN_SYSTEM.md`
- **Product:** VEYLIX Real-Time Voice Integrity Security Dashboard
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Frontend Design System

---

## 1. Brand Identity & Design Principles

VEYLIX is a mission-critical cybersecurity and speech forensics platform. The visual interface embodies **restraint, precision, situational awareness, and evidentiary transparency**:

1. **Evidence Over Decoration:** Visual elements prioritize high-density telemetry, clear information hierarchy, and deterministic security actions.
2. **Explicit Uncertainty:** The interface clearly distinguishes between authenticated genuine speech, confirmed spoof attacks, and `INSUFFICIENT EVIDENCE`. It never forces a premature green or red decision when audio energy is lacking.
3. **Decoupled Identity vs. Authenticity:** Speaker identity similarity and spoof risk are rendered on distinct visual widgets to ensure operators understand that matching an enrolled voice does not equal authentic speech.
4. **Accessible High-Contrast Dark Mode:** Designed for 24/7 Security Operations Center (SOC) environments with deep space-grade contrast, muted borders, and vibrant semantic status indicators.

---

## 2. Core Design Tokens & Palette

### 2.1 Surfaces & Structural Tokens
```css
:root {
  --bg:             #060910;                  /* Deep Obsidian Background */
  --bg-card:        #0c1220;                  /* Primary Dark Navy Card */
  --bg-card-alt:    #0f1829;                  /* Elevated Card / Panel */
  --border:         rgba(255, 255, 255, 0.07);/* Subtle Glassmorphic Stroke */
  --border-hover:   rgba(255, 255, 255, 0.13);/* Interactive Hover Stroke */
  --accent:         #38bdf8;                  /* Cyber Sky Blue (Primary Brand) */
}
```

### 2.2 Typography Tokens
```css
:root {
  --font-sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
  --font-mono: ui-monospace, 'SFMono-Regular', Menlo, Monaco, Consolas, monospace;
  --text-primary:   #e2e8f0;                  /* High Contrast Body (Slate 200) */
  --text-secondary: #94a3b8;                  /* Secondary Labels (Slate 400) */
  --text-muted:     #475569;                  /* De-emphasized Hints (Slate 600) */
}
```

### 2.3 Semantic Risk Colors
Status colors are paired with semi-transparent background tints and distinct SVG icons to prevent reliance on color alone:

| Risk Tier | Score Range | Color Token | Hex Code | Background Tint | Border Stroke | Semantic Meaning |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **LOW** | $0\text{--}30$ | `--risk-low` | `#22c55e` | `rgba(34, 197, 94, 0.12)` | `rgba(34, 197, 94, 0.30)` | Genuine human speech patterns verified. |
| **MEDIUM** | $31\text{--}60$ | `--risk-medium`| `#f59e0b` | `rgba(245, 158, 11, 0.12)`| `rgba(245, 158, 11, 0.30)`| Mild acoustic anomalies or identity drift. |
| **HIGH** | $61\text{--}80$ | `--risk-high` | `#f97316` | `rgba(249, 115, 22, 0.12)`| `rgba(249, 115, 22, 0.30)`| Strong spoof markers or unverified impersonator. |
| **CRITICAL** | $81\text{--}100$ | `--risk-critical`| `#ef4444`| `rgba(239, 68, 68, 0.15)`| `rgba(239, 68, 68, 0.40)`| Confirmed synthetic voice clone detected. |
| **INSUFFICIENT**| N/A | `--risk-neutral` | `#94a3b8`| `rgba(148, 163, 184, 0.10)`| `rgba(148, 163, 184, 0.20)`| Silence, low RMS energy ($<0.01$), or stream drop. |

---

## 3. Layout Architecture & Hierarchy

The application layout ([`frontend/src/App.css`](frontend/src/App.css)) is structured around a centralized 1440px dashboard:

1. **Sticky Glassmorphic Header (`.vox-header`):**
   - Brand Icon (`.brand-icon`): Sky blue shield glyph with subtle drop-shadow glow.
   - Title & Version (`.brand-text`): `VEYLIX` bold sans-serif with version sub-badge.
   - Live Connection Pill (`.header-live-indicator`): Glowing green dot (`#22c55e`) when WebSocket is connected; pulsing gray dot during reconnects.
   - Audio Input Selector: Microphone toggle, sensitivity gain, and sample rate status.
2. **Main Dashboard Grid (`.vox-main`):**
   - **Column A (Primary Evidence):**
     - [`AIAnalysisCard.tsx`](frontend/src/components/AIAnalysisCard.tsx): Real-time AASIST risk dial, spoof probability breakdown, and temporal telemetry badges (median risk, volatility, persistent spoof windows).
   - **Column B (Arbitration & Action):**
     - [`RecommendedAction.tsx`](frontend/src/components/RecommendedAction.tsx): Prominent actionable security banner (`Continue normally`, `Request additional verification`, `Pause sensitive action and verify caller`, `Block sensitive action and escalate`).
     - [`RiskTimeline.tsx`](frontend/src/components/RiskTimeline.tsx): Continuous historical rolling-window risk chart showing stability across speech chunks.
     - [`PreventionWorkflow.tsx`](frontend/src/components/PreventionWorkflow.tsx): Recommended procedural playbook for operator mitigation.

---

## 4. Component Design Patterns

### 4.1 Canonical Action Banners
Action recommendations map risk tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) to clear operator actions (with badge labels and detailed guidance in `RecommendedAction.tsx` and `veylix_risk_engine.py`):
- **`LOW` (`Continue normally`):** Green banner indicating nominal call state.
- **`MEDIUM` (`Request additional verification`):** Amber banner prompting operator to ask challenge questions.
- **`HIGH` (`Pause sensitive action and verify caller`):** Orange banner instructing operator to pause transaction authorization.
- **`CRITICAL` (`Block sensitive action and escalate`):** Red urgent banner triggering immediate security escalation and transfer to fraud team.
- **`INSUFFICIENT EVIDENCE`:** Slate banner indicating audio energy is below the $0.01$ threshold (`type: "no_speech"`).

### 4.2 Step-Up Verification Modal ([`VerifyCallerModal.tsx`](frontend/src/components/VerifyCallerModal.tsx))
Triggered when an operator clicks "Verify Caller" or when `CRITICAL` risk is reached:
- Modal backdrop: `rgba(6, 9, 16, 0.85)` with `backdrop-filter: blur(8px)`.
- Challenge selection: Out-of-band SMS OTP, push notification, or static security challenge questions.
- Result callback: Updates audit trail with operator challenge outcome.

---

## 5. Accessibility & Responsive Specifications

- **Text Label Requirement:** All colored badges must contain human-readable text (e.g. `HIGH RISK`, `SPOOF SUSPECTED`). Never use color alone to communicate security state.
- **Monospace Telemetry:** All timestamps, sample rates, window indices, and cryptographic hashes are styled with `--font-mono` to ensure tabular alignment.
- **Contrast Ratios:** All text elements exceed WCAG AA contrast standards ($\ge 4.5:1$ against `--bg-card`).
- **Responsive Stacking:** On viewport widths $\le 1024\text{px}$, the two-column dashboard stacks into a single linear feed, keeping the Action Banner and Live Analysis Card pinned to the top.
