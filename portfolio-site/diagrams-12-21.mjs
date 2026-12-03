/**
 * Bespoke conceptual & architectural SVG diagrams for Projects 12–21.
 * Plain-English labels, domain-authentic visuals, theme-native CSS tokens.
 */
import { arrow, box, panel, pathArrow, pill, svgFrame, text } from "./svg-kit.mjs";

export const DIAGRAMS_12_21 = {
  // 12: Uversky (2000) Charge-Hydropathy Phase Diagram + ESM-2 embedding branch
  "12-protein-explorer": {
    heading: "Biophysics phase boundary & protein language embeddings",
    caption:
      "<strong>Classic biochemistry meets modern protein AI:</strong> The Uversky charge–hydropathy boundary cleanly separates tightly folded proteins from flexible disordered ones, paired with pretrained ESM-2 embeddings that cluster functional families from sequence alone.",
    svg: svgFrame(
      `
  ${panel(16, 16, 424, 220, "1. Uversky Charge–Hydropathy Phase Map")}
  <line x1="62" y1="194" x2="412" y2="194" class="d-axis"/>
  <line x1="62" y1="48" x2="62" y2="194" class="d-axis"/>
  ${text(238, 218, "Mean Hydrophobicity  (water-fearing →)", { anchor: "middle", cls: "d-sub" })}
  <text x="34" y="124" text-anchor="middle" transform="rotate(-90 34 124)" class="d-sub">Mean Net Charge</text>

  <!-- Uversky diagonal boundary -->
  <line x1="120" y1="190" x2="365" y2="54" class="d-line-accent d-dash"/>
  <text x="150" y="76" class="d-kicker d-accent">Disordered (Flexible)</text>
  <text x="292" y="178" class="d-kicker">Folded (Globular)</text>

  <!-- IDP dots (upper-left) -->
  <circle cx="132" cy="108" r="5" class="d-dot"/>
  <circle cx="164" cy="96" r="5" class="d-dot"/>
  <circle cx="192" cy="118" r="5" class="d-dot"/>
  ${text(132, 134, "α-Synuclein · Tau", { cls: "d-sub d-accent" })}

  <!-- Globular dots (lower-right) -->
  <circle cx="312" cy="134" r="5" class="d-dot-hollow"/>
  <circle cx="348" cy="116" r="5" class="d-dot-hollow"/>
  <circle cx="366" cy="146" r="5" class="d-dot-hollow"/>
  ${text(286, 158, "Lysozyme · Globins", { cls: "d-sub" })}

  ${panel(456, 16, 288, 220, "2. Sequence-to-Family Pipeline")}
  ${box(476, 48, 248, 42, "FASTA Sequence", "MW · pI · BLOSUM62 alignment")}
  ${arrow(600, 90, 600, 114, { accent: true })}
  ${box(476, 116, 248, 44, "ESM-2 Language Model", "320-dim contextual vector", { accent: true })}
  ${arrow(600, 160, 600, 182)}
  ${pill(496, 184, 208, 28, "Clusters protein families (87.5% 1-NN)")}
`,
      { height: 252, label: "Uversky charge-hydropathy diagram and ESM-2 protein pipeline" },
    ),
  },

  // 13: Safety Guardrail Priority Gate -> Parallel Hybrid Search -> RRF -> Grounded Claude
  "13-llm-pharma-assistant": {
    heading: "Safety-first retrieval & citation pipeline",
    caption:
      "<strong>Defense in depth for medical Q&amp;A:</strong> Every question passes an ordered safety gate first (blocking harmful requests before routing emergencies), then combines exact keyword search and semantic search so Claude answers strictly from FDA drug labels.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 220, "Guardrailed Hybrid Retrieval Architecture")}
  ${box(32, 92, 94, 58, "User Query", "Drug question")}
  ${arrow(126, 121, 152, 121, { accent: true })}

  <!-- Guardrail Gate -->
  ${box(154, 54, 148, 134, "Safety Gate", "", { accent: true })}
  ${pill(166, 98, 124, 20, "1. Block harm", { accent: true })}
  ${pill(166, 124, 124, 20, "2. Triage 911")}
  ${pill(166, 150, 124, 20, "3. Pharma scope")}

  <!-- Parallel retrieval -->
  ${pathArrow("M 302 100 L 348 76")}
  ${pathArrow("M 302 142 L 348 166")}
  ${box(350, 52, 122, 46, "Keyword Search", "Exact drug terms")}
  ${box(350, 144, 122, 46, "Semantic Search", "Meaning match")}

  <!-- Fuse -->
  ${pathArrow("M 472 76 L 516 112")}
  ${pathArrow("M 472 166 L 516 130")}
  ${box(518, 92, 86, 58, "Rank Fusion", "RRF merge")}
  ${arrow(604, 121, 630, 121, { accent: true })}

  ${box(632, 68, 98, 106, "Claude", "Grounded +", { accent: true })}
  ${pill(640, 144, 82, 20, "Citations")}
`,
      { height: 252, label: "Safety guardrail gate and hybrid search RAG architecture" },
    ),
  },

  // 14: Dual Streaming Topology (Prescriptions + Adverse Events) -> Sliding Window -> S3 + Alerts
  "14-streaming-pipeline": {
    heading: "Real-time prescription & safety event streaming",
    caption:
      "<strong>Continuous pharmacovigilance in flight:</strong> Prescription fills and adverse-event feeds flow through Kafka/Kinesis sliding windows—catching drug interactions and rare single-drug safety spikes in real time while archiving Parquet files to S3.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 220, "Dual-Topic Event Streaming Topology (Kafka & AWS Kinesis)")}
  <!-- Stream 1 -->
  ${box(32, 54, 132, 54, "Pharmacy POS", "Prescription fills")}
  ${arrow(164, 81, 202, 81)}
  ${box(204, 54, 164, 54, "Interaction Check", "Live pair lookup")}
  ${arrow(368, 81, 412, 81)}
  ${box(414, 54, 134, 54, "Alert Stream", "WebSocket UI", { accent: true })}

  <!-- Stream 2 -->
  ${box(32, 144, 132, 54, "Safety Reports", "FAERS events")}
  ${arrow(164, 171, 202, 171, { accent: true })}
  ${box(204, 144, 164, 54, "Sliding Window", "Zero-cell PRR / IC025", { accent: true })}
  ${arrow(368, 171, 412, 171, { accent: true })}
  ${box(414, 144, 134, 54, "Safety Signals", "Auto-escalated")}

  <!-- S3 Sink -->
  ${pathArrow("M 548 81 L 594 116")}
  ${pathArrow("M 548 171 L 594 136")}
  ${box(596, 84, 132, 84, "S3 Data Lake", "Partitioned Parquet")}
  ${pill(608, 192, 108, 22, "DLQ for bad msgs", { muted: true })}
`,
      { height: 252, label: "Kafka and Kinesis real-time pharmaceutical streaming architecture" },
    ),
  },

  // 15: Always-valid sequential boundary (mSPRT) vs naive peeking + CUPED
  "15-ab-testing-platform": {
    heading: "Safe continuous peeking & variance reduction",
    caption:
      "<strong>Why naive A/B tests mislead teams:</strong> Checking a standard t-test every day inflates false positives sharply. Always-valid sequential bounds (mSPRT) let teams monitor experiments continuously, while pre-experiment history (CUPED) cuts noise nearly in half.",
    svg: svgFrame(
      `
  ${panel(16, 16, 444, 220, "1. Continuous Monitoring Boundary (mSPRT vs. Fixed Threshold)")}
  <line x1="56" y1="194" x2="438" y2="194" class="d-axis"/>
  <line x1="56" y1="48" x2="56" y2="194" class="d-axis"/>
  ${text(248, 218, "Users enrolled over time →", { anchor: "middle", cls: "d-sub" })}

  <!-- Fixed naive threshold -->
  <line x1="56" y1="126" x2="432" y2="126" class="d-line d-dash"/>
  ${text(432, 120, "Fixed test cutoff (peeking causes false alarms)", { anchor: "end", cls: "d-sub" })}

  <!-- Always-valid mSPRT wider funnel curving down -->
  <path d="M 68 60 Q 170 74 280 94 T 432 106" fill="none" class="d-line-accent"/>
  ${text(260, 74, "Always-valid mSPRT boundary", { cls: "d-sub d-accent" })}

  <!-- Random walk under null that crosses naive line but stays under mSPRT -->
  <polyline points="68,184 102,162 136,170 172,118 210,148 250,138 292,158 340,144 388,164 426,154"
            fill="none" class="d-line" stroke-width="1.6"/>
  <circle cx="172" cy="118" r="4.5" class="d-dot-hollow"/>
  ${text(172, 108, "False hit avoided", { anchor: "middle", cls: "d-sub" })}

  ${panel(476, 16, 268, 220, "2. Experiment Safeguards")}
  ${box(494, 50, 232, 46, "Traffic Split Check (SRM)", "Flags broken bucketing")}
  ${box(494, 108, 232, 48, "Pre-Period Adjustment", "CUPED cuts noise ~49%", { accent: true })}
  ${box(494, 168, 232, 48, "Bayesian & Frequentist", "Unified rollout decision")}
`,
      { height: 252, label: "Always-valid sequential testing boundary and CUPED variance reduction" },
    ),
  },

  // 16: SCD Type-2 Effective-Dated History Timeline + Transformation Flow
  "16-pharma-etl-informatica": {
    heading: "Slowly Changing Dimension (SCD Type-2) version timeline",
    caption:
      "<strong>Tracking drug-master changes without overwriting history:</strong> Every attribute update closes the prior version's end date and opens a new active row—audited continuously for overlapping dates, silent gaps, or duplicate current rows.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 128, "1. Versioned Drug Record Timeline (No Overlaps · No Gaps · One Current Row)")}
  ${text(34, 62, "NDC 0071-0155", { cls: "d-kicker" })}
  ${box(142, 46, 174, 44, "v1 · Original Label", "2023-01-01 → 2024-06-30")}
  ${box(318, 46, 188, 44, "v2 · Strength Update", "2024-07-01 → 2025-11-30")}
  ${box(508, 46, 218, 44, "v3 · Active Current Row", "2025-12-01 → Present", { accent: true })}
  ${pill(142, 106, 174, 22, "Integrity rule: NO_OVERLAP")}
  ${pill(334, 106, 168, 22, "Integrity rule: NO_GAP")}
  ${pill(520, 106, 206, 22, "Integrity rule: SINGLE_CURRENT", { accent: true })}

  ${panel(16, 158, 728, 82, "2. Informatica-Style Mapping Pipeline")}
  ${box(34, 186, 118, 40, "Source CSV/XML", "Supplier feeds")}
  ${arrow(152, 206, 178, 206)}
  ${box(180, 186, 134, 40, "Cleanse & Lookup", "NDC / MedDRA")}
  ${arrow(314, 206, 340, 206)}
  ${box(342, 186, 140, 40, "Router & Strategy", "Insert vs Update", { accent: true })}
  ${arrow(482, 206, 508, 206)}
  ${box(510, 186, 214, 40, "SCD2 Target + Audit", "Control-M scheduled")}
`,
      { height: 254, label: "SCD Type 2 effective-dated history timeline and ETL pipeline" },
    ),
  },

  // 17: Edge Camera-Trap -> ONNX -> Diel Activity Clock & Biodiversity Metrics
  "17-wildlife-classifier": {
    heading: "From remote camera trap to ecosystem monitoring",
    caption:
      "<strong>Edge vision feeding conservation ecology:</strong> Night/IR motion triggers run through a lightweight ONNX model (4.5× faster on CPU), turning raw wildlife photos into activity-pattern clocks and rare-species richness estimates.",
    svg: svgFrame(
      `
  ${panel(16, 16, 446, 220, "1. Edge-to-Cloud Species Pipeline")}
  ${box(34, 54, 126, 56, "Camera Trap", "Day & IR night")}
  ${arrow(160, 82, 190, 82)}
  ${box(192, 54, 126, 56, "MobileNetV3", "Exported ONNX", { accent: true })}
  ${arrow(318, 82, 348, 82, { accent: true })}
  ${box(350, 54, 96, 56, "2.96 ms", "CPU edge")}

  ${arrow(398, 110, 398, 144)}
  ${box(34, 146, 186, 62, "Calibrated Confidence", "Flags empty/human triggers")}
  ${arrow(220, 177, 252, 177)}
  ${box(254, 146, 192, 62, "Biodiversity Store", "Shannon · Simpson · Chao1", { accent: true })}

  ${panel(478, 16, 266, 220, "2. 24-Hour Activity Clock")}
  <!-- Stylized circular 24h diel activity clock -->
  <circle cx="611" cy="128" r="64" fill="none" class="d-axis"/>
  <circle cx="611" cy="128" r="42" fill="none" class="d-grid d-dash"/>
  <!-- Dawn / dusk crepuscular arcs -->
  <path d="M 556 96 A 64 64 0 0 1 572 78" fill="none" class="d-line-accent" stroke-width="5"/>
  <path d="M 650 78 A 64 64 0 0 1 666 96" fill="none" class="d-line-accent" stroke-width="5"/>
  <!-- Nocturnal peak dot -->
  <circle cx="611" cy="192" r="5" class="d-dot"/>
  ${text(611, 56, "Noon (Diurnal)", { anchor: "middle", cls: "d-sub" })}
  ${text(611, 214, "Midnight (Nocturnal)", { anchor: "middle", cls: "d-sub d-accent" })}
  ${text(520, 132, "Dawn", { anchor: "middle", cls: "d-kicker" })}
  ${text(702, 132, "Dusk", { anchor: "middle", cls: "d-kicker" })}
  ${text(611, 132, "Diel Pattern", { anchor: "middle", cls: "d-sub" })}
`,
      { height: 252, label: "Edge camera-trap ONNX pipeline and 24-hour wildlife activity clock" },
    ),
  },

  // 18: Nutrition vs Taste Pareto Frontier Curve
  "18-recipe-optimizer": {
    heading: "Balancing nutrition and flavor along the Pareto frontier",
    caption:
      "<strong>Multi-objective recipe reformulation:</strong> Instead of forcing one rigid trade-off, constrained optimization traces the frontier of recipes where you cannot improve nutritional quality any further without sacrificing flavor—while respecting allergies and dietary rules.",
    svg: svgFrame(
      `
  ${panel(16, 16, 456, 220, "1. Nutrition vs. Taste Trade-Off Frontier")}
  <line x1="64" y1="194" x2="446" y2="194" class="d-axis"/>
  <line x1="64" y1="48" x2="64" y2="194" class="d-axis"/>
  ${text(255, 218, "Nutritional Quality Score →", { anchor: "middle", cls: "d-sub" })}
  <text x="36" y="124" text-anchor="middle" transform="rotate(-90 36 124)" class="d-sub">Taste Fidelity</text>

  <!-- Pareto curve -->
  <path d="M 118 68 Q 258 76 336 116 T 404 176" fill="none" class="d-line-accent" stroke-width="2.2"/>
  <circle cx="136" cy="70" r="5" class="d-dot"/>
  <circle cx="242" cy="84" r="5" class="d-dot"/>
  <circle cx="332" cy="114" r="6" class="d-dot"/>
  <circle cx="392" cy="164" r="5" class="d-dot"/>

  <!-- Dominated points inside -->
  <circle cx="152" cy="136" r="4" class="d-dot-muted"/>
  <circle cx="206" cy="148" r="4" class="d-dot-muted"/>
  <circle cx="246" cy="162" r="4" class="d-dot-muted"/>
  <circle cx="178" cy="116" r="4" class="d-dot-muted"/>
  ${text(200, 178, "Sub-optimal recipes", { anchor: "middle", cls: "d-sub" })}
  ${pill(260, 52, 168, 22, "Optimal Pareto Frontier", { accent: true })}

  ${panel(488, 16, 256, 220, "2. Real-World Constraints")}
  ${box(506, 50, 220, 44, "Bioavailability", "Iron · calcium · spice synergy")}
  ${box(506, 108, 220, 46, "Smart Swaps", "Vegan / GF fallback rules", { accent: true })}
  ${box(506, 168, 220, 46, "Daily Targets", "Sodium · sat fat · protein")}
`,
      { height: 252, label: "Nutrition versus taste Pareto frontier and dietary constraint optimizer" },
    ),
  },

  // 19: Causal Expanding-Window Backtest Timeline + Conformal Prediction Band
  "19-pharma-forecaster": {
    heading: "Leak-free expanding backtests & calibrated uncertainty bands",
    caption:
      "<strong>Honest demand forecasting:</strong> Each backtest fold trains strictly on past quarters before predicting ahead, and split-conformal calibration wraps every forecast in an uncertainty band that actually covers future demand at the promised rate.",
    svg: svgFrame(
      `
  ${panel(16, 16, 368, 220, "1. Causal Expanding-Window Backtest")}
  ${text(34, 62, "Fold 1", { cls: "d-kicker" })}
  <rect x="90" y="48" width="96" height="22" rx="3" class="d-box"/>
  <rect x="190" y="48" width="42" height="22" rx="3" class="d-box-accent"/>
  ${text(138, 63, "Train", { anchor: "middle", cls: "d-sub" })}
  ${text(211, 63, "Test", { anchor: "middle", cls: "d-pill-text d-accent" })}

  ${text(34, 102, "Fold 2", { cls: "d-kicker" })}
  <rect x="90" y="88" width="142" height="22" rx="3" class="d-box"/>
  <rect x="236" y="88" width="42" height="22" rx="3" class="d-box-accent"/>
  ${text(161, 103, "Train", { anchor: "middle", cls: "d-sub" })}
  ${text(257, 103, "Test", { anchor: "middle", cls: "d-pill-text d-accent" })}

  ${text(34, 142, "Fold 3", { cls: "d-kicker" })}
  <rect x="90" y="128" width="188" height="22" rx="3" class="d-box"/>
  <rect x="282" y="128" width="42" height="22" rx="3" class="d-box-accent"/>
  ${text(184, 143, "Train", { anchor: "middle", cls: "d-sub" })}
  ${text(303, 143, "Test", { anchor: "middle", cls: "d-pill-text d-accent" })}

  ${text(34, 182, "Fold k", { cls: "d-kicker" })}
  <rect x="90" y="168" width="234" height="22" rx="3" class="d-box"/>
  <rect x="328" y="168" width="42" height="22" rx="3" class="d-box-accent"/>
  ${text(207, 183, "Expanding history →", { anchor: "middle", cls: "d-sub" })}
  ${text(349, 183, "Test", { anchor: "middle", cls: "d-pill-text d-accent" })}
  ${text(200, 218, "Compared directly against seasonal naive baseline", { anchor: "middle", cls: "d-sub" })}

  ${panel(400, 16, 344, 220, "2. Forecast + Split-Conformal Band")}
  <line x1="426" y1="194" x2="726" y2="194" class="d-axis"/>
  <!-- Historical line -->
  <polyline points="432,158 468,140 504,152 540,126 576,136" fill="none" class="d-line" stroke-width="1.8"/>
  <!-- Cutoff -->
  <line x1="576" y1="54" x2="576" y2="194" class="d-line d-dash"/>
  <!-- Conformal uncertainty polygon -->
  <polygon points="576,120 626,88 676,94 720,66 720,126 676,148 626,144 576,152" class="d-fill-soft"/>
  <!-- Point forecast -->
  <polyline points="576,136 626,116 676,121 720,96" fill="none" class="d-line-accent" stroke-width="2"/>
  ${text(504, 72, "History", { anchor: "middle", cls: "d-kicker" })}
  ${text(650, 72, "90% Conformal Band", { anchor: "middle", cls: "d-kicker d-accent" })}
  ${text(572, 218, "Distribution-free bounds for shortage alerts", { anchor: "middle", cls: "d-sub" })}
`,
      { height: 252, label: "Causal expanding-window backtest and split-conformal forecast band" },
    ),
  },

  // 20: Multi-Agent Coordinator Hub-and-Spoke with Real Chemistry Tools
  "20-pharma-agents": {
    heading: "Coordinated multi-agent research with real chemistry tools",
    caption:
      "<strong>Grounded agents instead of free-text guessing:</strong> A central coordinator breaks complex drug questions into subtasks across four domain specialists, with molecular properties and structural alerts computed by RDKit rather than approximated by an LLM.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 220, "Hub-and-Spoke Multi-Agent Orchestration")}
  ${box(32, 92, 108, 58, "Research Query", "Compound / drug")}
  ${arrow(140, 121, 174, 121, { accent: true })}
  ${box(176, 84, 128, 74, "Coordinator", "Splits & merges", { accent: true })}

  <!-- Four specialist agents -->
  ${pathArrow("M 304 96 L 368 58")}
  ${pathArrow("M 304 112 L 368 102", { accent: true })}
  ${pathArrow("M 304 130 L 368 148")}
  ${pathArrow("M 304 146 L 368 194")}

  ${box(370, 38, 174, 38, "Literature Agent", "PubMed & trials")}
  ${box(370, 84, 174, 38, "Chemistry Agent", "Exact RDKit + PAINS", { accent: true })}
  ${box(370, 130, 174, 38, "Drug Safety Agent", "Adverse events")}
  ${box(370, 176, 174, 38, "Regulatory Agent", "FDA / EMA guidance")}

  <!-- Reconverge -->
  ${pathArrow("M 544 58 L 604 104")}
  ${pathArrow("M 544 102 L 604 116", { accent: true })}
  ${pathArrow("M 544 148 L 604 128")}
  ${pathArrow("M 544 194 L 604 140")}

  ${box(606, 84, 122, 74, "Briefing", "Streamed report", { accent: true })}
`,
      { height: 252, label: "Multi-agent coordinator dispatching to four pharmaceutical specialist agents" },
    ),
  },

  // 21: Phase III Survival Curves + Predictive vs Prognostic Interaction Slopes
  "21-clinical-trial-eda": {
    heading: "Survival readout & finding who responds best",
    caption:
      "<strong>Separating overall efficacy from companion diagnostics:</strong> Right-censored Kaplan–Meier curves track progression-free survival over time, while treatment-by-biomarker slopes separate true <em>predictive</em> markers (IL-6, TNF-α) from markers that don't change drug benefit.",
    svg: svgFrame(
      `
  ${panel(16, 16, 356, 220, "1. Progression-Free Survival (Kaplan–Meier)")}
  <line x1="56" y1="194" x2="352" y2="194" class="d-axis"/>
  <line x1="56" y1="50" x2="56" y2="194" class="d-axis"/>
  ${text(204, 218, "Weeks since randomization →", { anchor: "middle", cls: "d-sub" })}
  <text x="34" y="124" text-anchor="middle" transform="rotate(-90 34 124)" class="d-sub">Survival %</text>

  <!-- 50% median line -->
  <line x1="56" y1="122" x2="348" y2="122" class="d-grid d-dash"/>
  ${text(344, 117, "50% median", { anchor: "end", cls: "d-kicker" })}

  <!-- RX-7281 step curve (higher) -->
  <polyline points="56,56 104,56 104,70 156,70 156,88 212,88 212,110 264,110 264,126 320,126 320,140 346,140"
            fill="none" class="d-line-accent" stroke-width="2.1"/>
  <!-- Placebo step curve (drops faster) -->
  <polyline points="56,56 92,56 92,84 132,84 132,112 174,112 174,140 226,140 226,162 292,162 292,176 346,176"
            fill="none" class="d-line" stroke-width="1.6"/>
  ${pill(224, 52, 116, 22, "RX-7281 (62.6w)", { accent: true })}
  ${pill(72, 152, 112, 22, "Placebo (38.3w)", { muted: true })}

  ${panel(388, 16, 356, 220, "2. Predictive Biomarker Interaction")}
  <line x1="428" y1="194" x2="724" y2="194" class="d-axis"/>
  <line x1="428" y1="50" x2="428" y2="194" class="d-axis"/>
  ${text(576, 218, "Baseline Inflammation (IL-6 / TNF-α) →", { anchor: "middle", cls: "d-sub" })}
  <text x="406" y="124" text-anchor="middle" transform="rotate(-90 406 124)" class="d-sub">Clinical Benefit</text>

  <!-- Non-parallel diverging lines -->
  <line x1="442" y1="158" x2="712" y2="148" class="d-line" stroke-width="1.8"/>
  <line x1="442" y1="130" x2="712" y2="66" class="d-line-accent" stroke-width="2.2"/>
  <!-- Gap arrow at high biomarker -->
  <line x1="686" y1="146" x2="686" y2="78" class="d-line-accent d-dash" marker-end="url(#arr-accent)"/>
  ${text(674, 114, "Larger gain", { anchor: "end", cls: "d-sub d-accent" })}
  ${text(456, 174, "Placebo (flat)", { cls: "d-sub" })}
  ${text(456, 112, "RX-7281 (steeper slope)", { cls: "d-sub d-accent" })}
`,
      { height: 252, label: "Kaplan-Meier survival curves and predictive biomarker interaction slopes" },
    ),
  },
};
