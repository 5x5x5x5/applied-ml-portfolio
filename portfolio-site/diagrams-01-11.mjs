/**
 * Bespoke conceptual & architectural SVG diagrams for Projects 01–11.
 * Plain-English labels, domain-authentic visuals, theme-native CSS tokens.
 */
import { arrow, box, panel, pathArrow, pill, svgFrame, text } from "./svg-kit.mjs";

export const DIAGRAMS_01_11 = {
  // 01: Clinical negation span annotation -> 2x2 safety signal table
  "01-pharma-sentinel": {
    heading: "How safety reports are read & screened",
    caption:
      "<strong>Negation-aware text screening:</strong> Standard keyword matchers miscount ruled-out symptoms like <em>\"no fever\"</em>. PharmaSentinel tags negated phrases before scoring report severity and checks whether a drug–reaction pair shows up far more often than background reports.",
    svg: svgFrame(
      `
  ${panel(16, 18, 430, 118, "1. Clinical Note Parsing (Negation Scope)")}
  <text x="32" y="62" class="d-title">"Patient developed </text>
  <rect x="155" y="46" width="112" height="24" rx="4" class="d-pill-accent"/>
  <text x="211" y="62" text-anchor="middle" class="d-pill-text d-accent">severe rash</text>
  <text x="274" y="62" class="d-title">after 40mg dose,</text>
  <rect x="32" y="82" width="106" height="24" rx="4" class="d-box-dash"/>
  <text x="85" y="98" text-anchor="middle" class="d-sub">no fever</text>
  <text x="148" y="98" class="d-sub">→ masked so it never inflates severity</text>
  ${pill(290, 108, 142, 20, "Event kept: RASH", { accent: true })}

  ${panel(16, 152, 430, 82, "2. Severity Scoring (Cloud FastAPI)")}
  ${box(32, 180, 115, 40, "Text Features", "TF-IDF + phrases")}
  ${arrow(147, 200, 175, 200)}
  ${box(177, 180, 120, 40, "Classifier", "4 severity tiers", { accent: true })}
  ${arrow(297, 200, 325, 200)}
  ${box(327, 180, 105, 40, "Alert Tier", "Calibrated score")}

  ${arrow(446, 82, 484, 82, { accent: true })}
  ${arrow(446, 198, 484, 152)}

  ${panel(486, 18, 258, 216, "3. Drug–Reaction Signal Table")}
  ${text(578, 56, "Reaction", { anchor: "middle", cls: "d-kicker" })}
  ${text(678, 56, "Other", { anchor: "middle", cls: "d-kicker" })}
  ${text(500, 96, "Drug", { cls: "d-kicker" })}
  ${text(500, 142, "Other", { cls: "d-kicker" })}
  <rect x="536" y="66" width="84" height="44" rx="4" class="d-box-accent"/>
  <text x="578" y="86" text-anchor="middle" class="d-title d-accent">a (pair)</text>
  <text x="578" y="101" text-anchor="middle" class="d-sub">target signal</text>
  <rect x="630" y="66" width="84" height="44" rx="4" class="d-box"/>
  <text x="672" y="92" text-anchor="middle" class="d-sub">b</text>
  <rect x="536" y="118" width="84" height="44" rx="4" class="d-box"/>
  <text x="578" y="144" text-anchor="middle" class="d-sub">c</text>
  <rect x="630" y="118" width="84" height="44" rx="4" class="d-box"/>
  <text x="672" y="144" text-anchor="middle" class="d-sub">d</text>
  ${pill(502, 178, 226, 22, "Disproportionality: PRR · ROR · IC025", { accent: true })}
  ${text(615, 220, "False-discovery controlled across pairs", { anchor: "middle", cls: "d-sub" })}
`,
      { height: 252, label: "Clinical negation parsing and drug-reaction signal screening" },
    ),
  },

  // 02: ACMG 5-tier pathogenicity spectrum + gene-grouped cross-validation
  "02-cloud-genomics": {
    heading: "Clinical variant classification & gene-safe validation",
    caption:
      "<strong>Two safeguards for clinical genomics:</strong> Every DNA variant is placed on the five-tier medical spectrum using transparent rule codes, and model validation holds out <em>entire genes</em> at a time so the classifier cannot memorize a gene's neighborhood.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 114, "1. Clinical Pathogenicity Spectrum (ACMG / AMP Rules)")}
  <line x1="60" y1="74" x2="700" y2="74" class="d-axis"/>
  ${pill(44, 58, 112, 32, "Benign")}
  ${pill(176, 58, 126, 32, "Likely Benign")}
  ${pill(322, 58, 116, 32, "Uncertain (VUS)", { muted: true })}
  ${pill(458, 58, 132, 32, "Likely Pathogenic")}
  ${pill(610, 58, 116, 32, "Pathogenic", { accent: true })}
  ${text(100, 110, "Common in population", { anchor: "middle", cls: "d-sub" })}
  ${text(380, 110, "Not enough evidence yet", { anchor: "middle", cls: "d-sub" })}
  ${text(668, 110, "Rare + damaging", { anchor: "middle", cls: "d-sub" })}

  ${panel(16, 144, 728, 96, "2. Gene-Grouped Validation (No Gene Leakage Between Train & Test)")}
  ${box(34, 176, 130, 46, "Gene BRCA1", "Train fold only")}
  ${box(178, 176, 130, 46, "Gene TP53", "Train fold only")}
  ${box(322, 176, 130, 46, "Gene MLH1", "Train fold only")}
  <line x1="472" y1="168" x2="472" y2="230" class="d-line d-dash"/>
  ${box(492, 176, 110, 46, "Gene CFTR", "Held-out test", { accent: true })}
  ${box(616, 176, 110, 46, "Gene LDLR", "Held-out test", { accent: true })}
`,
      { height: 254, label: "Five-tier clinical variant spectrum and gene-grouped cross-validation" },
    ),
  },

  // 03: Point-in-time as-of join timeline + anchored drift bins
  "03-feature-forge": {
    heading: "Point-in-time features & anchored drift monitoring",
    caption:
      "<strong>Preventing silent training bugs:</strong> Historical features are joined strictly <em>as-of</em> each prediction timestamp (zero future data leaking in), and live serving data is scored against fixed baseline bins so gradual drift cannot hide.",
    svg: svgFrame(
      `
  ${panel(16, 18, 376, 214, "1. Point-in-Time As-Of Join (No Look-Ahead)")}
  <line x1="40" y1="126" x2="366" y2="126" class="d-axis" marker-end="url(#arr)"/>
  ${text(362, 144, "Time", { anchor: "end", cls: "d-kicker" })}
  <circle cx="95" cy="126" r="5" class="d-dot"/>
  <text x="95" y="106" text-anchor="middle" class="d-sub">Feature v1</text>
  <text x="95" y="152" text-anchor="middle" class="d-sub">Mar 01</text>

  <circle cx="205" cy="126" r="6" class="d-dot-hollow"/>
  <line x1="205" y1="62" x2="205" y2="120" class="d-line-accent d-dash"/>
  ${pill(134, 42, 142, 22, "Prediction: Mar 12", { accent: true })}
  <path d="M 102 120 Q 150 96 198 120" fill="none" class="d-line-accent" marker-end="url(#arr-accent)"/>
  ${text(150, 176, "Uses v1 only", { anchor: "middle", cls: "d-sub d-accent" })}

  <circle cx="305" cy="126" r="5" class="d-dot-muted"/>
  <text x="305" y="106" text-anchor="middle" class="d-sub">Feature v2</text>
  <text x="305" y="152" text-anchor="middle" class="d-sub">Mar 20</text>
  <text x="305" y="176" text-anchor="middle" class="d-sub">Blocked (future)</text>
  ${text(40, 212, "Snowflake as-of join keeps training identical to serving", { cls: "d-sub" })}

  ${panel(408, 18, 336, 214, "2. Baseline-Anchored Drift Bins")}
  <line x1="436" y1="186" x2="720" y2="186" class="d-axis"/>
  <!-- Fixed baseline bin dividers -->
  <line x1="490" y1="64" x2="490" y2="186" class="d-grid d-dash"/>
  <line x1="548" y1="64" x2="548" y2="186" class="d-grid d-dash"/>
  <line x1="606" y1="64" x2="606" y2="186" class="d-grid d-dash"/>
  <line x1="664" y1="64" x2="664" y2="186" class="d-grid d-dash"/>
  <!-- Baseline curve -->
  <path d="M 442 184 Q 492 178 525 98 Q 550 62 575 104 Q 608 176 660 184" class="d-fill-muted" stroke="var(--text-muted)" stroke-width="1.4"/>
  <!-- Shifted live curve -->
  <path d="M 526 184 Q 574 178 614 96 Q 642 64 670 108 Q 696 172 716 184" class="d-fill-soft" stroke="var(--accent)" stroke-width="1.8"/>
  ${pill(436, 48, 108, 20, "Training baseline", { muted: true })}
  ${pill(598, 48, 120, 20, "Shifted live traffic", { accent: true })}
  ${text(578, 212, "Fixed bin edges + FDR control prevent false alarms", { anchor: "middle", cls: "d-sub" })}
`,
      { height: 250, label: "Point-in-time feature join and baseline-anchored drift detection" },
    ),
  },

  // 04: Symmetric drug-pair representation + scaffold split
  "04-drug-interaction-ml": {
    heading: "Order-independent drug pairs & chemical scaffold splits",
    caption:
      "<strong>Why drug-pair ML often looks better on paper than in clinics:</strong> Drug A + Drug B must produce the exact same prediction as B + A, and testing on <em>unseen molecular backbones</em> reveals how well the model generalizes to truly new compounds.",
    svg: svgFrame(
      `
  ${panel(16, 18, 424, 214, "1. Symmetric Drug-Pair Encoding  f(A, B) = f(B, A)")}
  <!-- Stylized hexagon molecule A -->
  <polygon points="72,66 94,78 94,104 72,116 50,104 50,78" fill="none" class="d-line-accent"/>
  <line x1="94" y1="78" x2="112" y2="68" class="d-line-accent"/>
  <text x="72" y="96" text-anchor="middle" class="d-title">A</text>
  <text x="72" y="136" text-anchor="middle" class="d-sub">Drug A</text>

  <!-- Stylized double ring molecule B -->
  <polygon points="72,154 94,166 94,192 72,204 50,192 50,166" fill="none" class="d-line"/>
  <text x="72" y="184" text-anchor="middle" class="d-title">B</text>
  <text x="72" y="220" text-anchor="middle" class="d-sub">Drug B</text>

  ${arrow(108, 92, 162, 122)}
  ${arrow(108, 178, 162, 148)}

  ${box(164, 72, 144, 118, "Symmetric Set", "", { accent: true })}
  ${pill(178, 116, 116, 20, "Union   A ∪ B")}
  ${pill(178, 142, 116, 20, "Shared  A ∩ B")}
  ${pill(178, 168, 116, 20, "Min / Max ratio")}

  ${arrow(308, 131, 336, 131, { accent: true })}
  ${box(338, 102, 86, 58, "Risk", "XGBoost")}

  ${panel(456, 18, 288, 214, "2. Honest Chemical Splitting")}
  ${text(472, 58, "Random split (leaks known drugs)", { cls: "d-sub" })}
  <rect x="472" y="68" width="252" height="22" rx="4" class="d-box"/>
  <rect x="472" y="68" width="52" height="22" rx="4" class="d-fill-soft"/>
  <rect x="556" y="68" width="44" height="22" rx="4" class="d-fill-soft"/>
  <rect x="640" y="68" width="42" height="22" rx="4" class="d-fill-soft"/>
  ${text(598, 83, "Same scaffolds mixed in train & test", { anchor: "middle", cls: "d-sub" })}

  ${text(472, 126, "Scaffold split (new drug families)", { cls: "d-sub d-accent" })}
  <rect x="472" y="136" width="164" height="30" rx="4" class="d-box"/>
  <text x="554" y="155" text-anchor="middle" class="d-sub">Known backbones (Train)</text>
  <rect x="644" y="136" width="80" height="30" rx="4" class="d-box-accent"/>
  <text x="684" y="155" text-anchor="middle" class="d-pill-text d-accent">Unseen</text>

  ${text(472, 198, "Exposes real generalization to", { cls: "d-sub" })}
  ${text(472, 214, "novel clinical compounds", { cls: "d-sub" })}
`,
      { height: 250, label: "Symmetric drug pair features and chemical scaffold splitting" },
    ),
  },

  // 05: Sub-100ms request anatomy & calibration path
  "05-rx-predict": {
    heading: "Low-latency pharmacogenomic request path",
    caption:
      "<strong>Fast &amp; calibrated clinical serving:</strong> Patient gene markers are hashed for instant cache lookup; cache misses run a calibrated response model with confidence bounds while staying well inside a 100 ms latency budget.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 134, "1. Online Request Path (FastAPI + Redis)")}
  ${box(32, 56, 132, 64, "Patient Profile", "CYP2D6 · CYP2C19")}
  ${arrow(164, 88, 194, 88)}
  ${box(196, 56, 126, 64, "Feature Hash", "Cache key")}
  ${arrow(322, 88, 352, 88)}
  ${box(354, 56, 126, 64, "Redis Cache", "Hit: <1 ms", { accent: true })}
  ${arrow(480, 74, 526, 74, { accent: true })}
  ${text(503, 66, "hit", { anchor: "middle", cls: "d-sub d-accent" })}
  ${pathArrow("M 417 120 L 417 136 L 560 136 L 560 122", { dashed: true })}
  ${text(488, 132, "miss → calibrated model", { anchor: "middle", cls: "d-sub" })}
  ${box(528, 56, 198, 64, "Response + Confidence", "Calibrated tier + 95% CI", { accent: true })}

  ${panel(16, 164, 728, 76, "2. Latency Budget Allocation (Target SLA: 100 ms)")}
  <rect x="36" y="196" width="688" height="22" rx="4" class="d-box"/>
  <rect x="36" y="196" width="24" height="22" rx="4" class="d-box-accent"/>
  ${text(70, 211, "Measured p99: 1.42 ms  (98.6% headroom remaining inside 100 ms SLA)", { cls: "d-sub d-accent" })}
`,
      { height: 254, label: "Low-latency pharmacogenomic serving path and 100ms SLA budget" },
    ),
  },

  // 06: Streaming ICU trace: sensor artifact vs true drift (Theil-Sen vs OLS + CUSUM)
  "06-biomarker-dash": {
    heading: "Separating true patient drift from sensor spikes",
    caption:
      "<strong>Why robust statistics matter in bedside monitoring:</strong> A single loose-lead spike pulls ordinary trend lines off course. Prior-baseline scoring, median-slope regression (Theil–Sen), and cumulative-sum (CUSUM) bounds catch slow deterioration without false alarms.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 224, "Live Bedside Vital Trace (e.g., Heart Rate / Biomarker Stream)")}
  <!-- Axes -->
  <line x1="60" y1="196" x2="716" y2="196" class="d-axis"/>
  <line x1="60" y1="48" x2="60" y2="196" class="d-axis"/>
  ${text(388, 222, "Streaming time window (each point scored against prior history before updating)", { anchor: "middle", cls: "d-sub" })}

  <!-- Safe reference band -->
  <rect x="61" y="122" width="654" height="44" class="d-fill-muted"/>
  ${text(70, 137, "Normal reference band", { cls: "d-kicker" })}

  <!-- CUSUM alert threshold -->
  <line x1="60" y1="90" x2="716" y2="90" class="d-line-accent d-dash"/>
  ${text(712, 84, "Alert threshold (CUSUM)", { anchor: "end", cls: "d-sub d-accent" })}

  <!-- Normal baseline + single spike artifact + genuine upward drift -->
  <polyline points="72,146 116,144 160,148 204,143 248,146 286,58 326,144 374,141 424,136 476,126 528,114 580,100 632,84 684,70"
            fill="none" class="d-line" stroke-width="1.8"/>

  <!-- Spike annotation -->
  <circle cx="286" cy="58" r="5" class="d-dot-hollow"/>
  ${pill(216, 36, 140, 20, "Single sensor artifact", { muted: true })}

  <!-- OLS line fooled by spike -->
  <line x1="72" y1="126" x2="420" y2="108" class="d-line d-dash"/>
  ${text(350, 102, "Ordinary line (skewed)", { cls: "d-sub" })}

  <!-- Robust Theil-Sen tracking real shift -->
  <line x1="72" y1="146" x2="374" y2="143" class="d-line-accent"/>
  <line x1="374" y1="143" x2="684" y2="72" class="d-line-accent"/>
  ${pill(520, 146, 186, 22, "Robust trend catches drift", { accent: true })}
  <circle cx="632" cy="84" r="5" class="d-dot"/>
`,
      { height: 254, label: "Bedside vital trace showing sensor spike resilience and drift alert" },
    ),
  },

  // 07: Data Vault 2.0 Hub-Link-Satellite -> Star Mart
  "07-pharma-data-vault": {
    heading: "Data Vault 2.0 model from raw feeds to analytics marts",
    caption:
      "<strong>Auditable pharma warehousing:</strong> Core business keys (Hubs), relationships (Links), and full historical attributes (Satellites) are stored separately using deterministic SHA-256 keys, then projected into clean star schemas for reporting.",
    svg: svgFrame(
      `
  ${panel(16, 16, 146, 218, "1. Staging")}
  ${box(28, 52, 122, 42, "Drug Feed", "NDC check")}
  ${box(28, 108, 122, 42, "Trial Feed", "NCT / CDISC")}
  ${box(28, 164, 122, 42, "Safety Feed", "CTCAE v5")}

  ${arrow(162, 124, 194, 124)}

  ${panel(196, 16, 352, 218, "2. Raw Vault (Insert-Only History)")}
  ${box(214, 48, 118, 44, "HUB_DRUG", "SHA-256 key", { accent: true })}
  ${box(412, 48, 118, 44, "HUB_EVENT", "SHA-256 key", { accent: true })}
  ${arrow(332, 70, 352, 70)}
  ${arrow(412, 70, 392, 70)}
  <rect x="352" y="54" width="40" height="32" rx="4" class="d-pill-accent"/>
  <text x="372" y="74" text-anchor="middle" class="d-pill-text d-accent">LNK</text>

  ${arrow(273, 92, 273, 126)}
  ${arrow(471, 92, 471, 126)}
  ${box(214, 128, 138, 46, "SAT_DRUG_ATTR", "Versioned history")}
  ${box(392, 128, 138, 46, "SAT_AE_DETAIL", "Versioned history")}
  ${pill(256, 194, 232, 22, "Point-in-Time Snapshot Tables")}

  ${arrow(548, 124, 580, 124, { accent: true })}

  ${panel(582, 16, 162, 218, "3. Star Marts")}
  ${box(596, 56, 134, 46, "DIM_DRUG", "SCD Type 2")}
  ${box(596, 114, 134, 46, "FACT_SAFETY", "Analytics ready", { accent: true })}
  ${box(596, 172, 134, 44, "Quality Gate", "Fail-closed DQ")}
`,
      { height: 250, label: "Data Vault 2.0 Hub Link Satellite to star schema data warehouse" },
    ),
  },

  // 08: 21 CFR Part 11 SHA-256 Hash-Chained Audit Trail + Submission State Machine
  "08-reg-record": {
    heading: "Tamper-evident audit chain & submission workflow",
    caption:
      "<strong>21 CFR Part 11 integrity:</strong> Every regulatory action is cryptographically linked to the previous entry's SHA-256 hash—so editing, deleting, or swapping a single historical record breaks the chain immediately.",
    svg: svgFrame(
      `
  ${panel(16, 16, 728, 114, "1. Cryptographic Hash-Chained Audit Log")}
  ${box(34, 48, 198, 66, "Entry #101 · Created", "hash: 7f9a…21c (genesis)")}
  ${arrow(232, 81, 278, 81, { accent: true })}
  ${box(280, 48, 198, 66, "Entry #102 · Reviewed", "prev: 7f9a… → hash: 3b4e…", { accent: true })}
  ${arrow(478, 81, 524, 81, { accent: true })}
  ${box(526, 48, 200, 66, "Entry #103 · Approved", "prev: 3b4e… → hash: 9d10…")}
  ${text(255, 72, "link", { anchor: "middle", cls: "d-sub d-accent" })}
  ${text(501, 72, "link", { anchor: "middle", cls: "d-sub d-accent" })}

  ${panel(16, 144, 728, 96, "2. Regulatory Submission Lifecycle & Dual-Control Privacy")}
  ${pill(34, 182, 86, 30, "DRAFT")}
  ${arrow(120, 197, 146, 197)}
  ${pill(148, 182, 108, 30, "SUBMITTED")}
  ${arrow(256, 197, 282, 197)}
  ${pill(284, 182, 122, 30, "UNDER REVIEW")}
  ${arrow(406, 197, 432, 197, { accent: true })}
  ${pill(434, 182, 104, 30, "APPROVED", { accent: true })}
  <line x1="556" y1="168" x2="556" y2="226" class="d-line d-dash"/>
  ${box(572, 170, 156, 52, "Re-Identification", "Requires 2 people")}
`,
      { height: 254, label: "SHA-256 hash-chained audit trail and submission state machine" },
    ),
  },

  // 09: Microscopy Stain Normalization -> CNN -> Calibrated Prediction + Grad-CAM Check
  "09-cell-vision": {
    heading: "From blood smear image to verified visual explanation",
    caption:
      "<strong>Trusting medical computer vision:</strong> Stain normalization removes lab-to-lab color variation, temperature scaling calibrates confidence, and a weight-randomization check verifies that Grad-CAM heatmaps reflect learned cell morphology—not just edges.",
    svg: svgFrame(
      `
  ${panel(16, 18, 728, 214, "Peripheral Blood Microscopy Pipeline")}
  <!-- Stylized blood smear cell circle -->
  <rect x="32" y="64" width="110" height="96" rx="6" class="d-box"/>
  <circle cx="87" cy="112" r="30" class="d-fill-soft" stroke="var(--accent)" stroke-width="1.5"/>
  <circle cx="78" cy="106" r="10" class="d-fill-muted" stroke="var(--text-primary)" stroke-width="1.2"/>
  <circle cx="96" cy="118" r="9" class="d-fill-muted" stroke="var(--text-primary)" stroke-width="1.2"/>
  ${text(87, 178, "Raw blood smear", { anchor: "middle", cls: "d-sub" })}

  ${arrow(142, 112, 172, 112)}
  ${box(174, 78, 128, 68, "Stain Norm", "Macenko colors")}
  ${arrow(302, 112, 332, 112)}
  ${box(334, 78, 126, 68, "CNN Classifier", "ResNet-18", { accent: true })}

  <!-- Two outputs -->
  ${pathArrow("M 460 98 L 504 72", { accent: true })}
  ${pathArrow("M 460 126 L 504 156")}

  ${box(506, 46, 218, 56, "Calibrated Cell Probabilities", "Temperature-scaled confidence", { accent: true })}
  ${box(506, 126, 218, 78, "Grad-CAM Sanity Check", "Trained map vs. random weights")}
  ${pill(526, 176, 178, 20, "Confirms true morphology focus", { accent: true })}
`,
      { height: 250, label: "Microscopy stain normalization, CNN classifier, and Grad-CAM verification" },
    ),
  },

  // 10: SMILES VAE encoder -> continuous latent space -> decoder -> drug-likeness filters
  "10-molecule-gen": {
    heading: "Generating novel drug-like molecules from a latent map",
    caption:
      "<strong>Avoiding mode collapse in generative chemistry:</strong> A Variational Autoencoder maps molecular strings into a smooth latent space using cyclical annealing so generated candidates stay chemically valid, diverse, and drug-like.",
    svg: svgFrame(
      `
  ${panel(16, 18, 728, 214, "SMILES Variational Autoencoder & Medicinal Chemistry Screen")}
  ${box(32, 82, 118, 64, "Input Molecule", "CC(=O)Oc1…")}
  ${arrow(150, 114, 176, 114)}
  ${box(178, 82, 108, 64, "Encoder", "GRU network")}
  ${arrow(286, 114, 314, 114, { accent: true })}

  <!-- Latent space cloud -->
  <ellipse cx="384" cy="114" rx="68" ry="54" class="d-fill-soft" stroke="var(--accent)" stroke-width="1.5" stroke-dasharray="4 3"/>
  <circle cx="362" cy="96" r="3.5" class="d-dot"/>
  <circle cx="394" cy="108" r="3.5" class="d-dot"/>
  <circle cx="378" cy="134" r="3.5" class="d-dot-muted"/>
  <circle cx="410" cy="94" r="3.5" class="d-dot-muted"/>
  <line x1="362" y1="96" x2="394" y2="108" class="d-line-accent"/>
  ${text(384, 52, "Latent Space (z)", { anchor: "middle", cls: "d-kicker d-accent" })}
  ${text(384, 186, "Cyclical annealing keeps", { anchor: "middle", cls: "d-sub" })}
  ${text(384, 200, "map active & diverse", { anchor: "middle", cls: "d-sub" })}

  ${arrow(452, 114, 480, 114, { accent: true })}
  ${box(482, 82, 108, 64, "Decoder", "Generates SMILES")}
  ${arrow(590, 114, 616, 114)}
  ${box(618, 62, 112, 104, "Chem Filter", "Valid · Novel", { accent: true })}
  ${pill(626, 134, 96, 22, "Lipinski · QED")}
`,
      { height: 250, label: "SMILES VAE latent space generation and medicinal chemistry filters" },
    ),
  },

  // 11: Leaf photo -> Calibrated CNN -> Unknown/OOD gate -> Pathogen-specific treatment router
  "11-plant-pathologist": {
    heading: "Confidence-gated diagnosis & pathogen-specific guidance",
    caption:
      "<strong>Why biology matters in treatment advice:</strong> Low-confidence or off-topic photos are flagged as unknown instead of guessed, and confirmed diseases route by true biology—for example, viral infections trigger insect-vector control rather than useless fungicides.",
    svg: svgFrame(
      `
  ${panel(16, 18, 728, 214, "Field Leaf Triage & Pathogen Routing")}
  ${box(32, 84, 114, 62, "Leaf Photo", "Mobile camera")}
  ${arrow(146, 115, 174, 115)}
  ${box(176, 84, 128, 62, "Vision Model", "Calibrated probs", { accent: true })}
  ${arrow(304, 115, 336, 115, { accent: true })}

  <!-- Decision diamond-ish gate -->
  ${box(338, 76, 136, 78, "Confidence Gate", "Known crop leaf?", { dashed: true })}
  ${pathArrow("M 406 154 L 406 196 L 516 196")}
  ${text(458, 188, "low confidence", { anchor: "middle", cls: "d-sub" })}
  ${pill(518, 182, 206, 28, "Flag as Unknown / Retake Photo", { muted: true })}

  <!-- Confident branch to pathogen biology -->
  ${pathArrow("M 474 96 L 516 70", { accent: true })}
  ${pathArrow("M 474 115 L 516 115", { accent: true })}
  ${pathArrow("M 474 134 L 516 154")}

  ${pill(518, 52, 206, 28, "Fungal / Oomycete → Targeted spray", { accent: true })}
  ${pill(518, 100, 206, 28, "Bacterial → Copper + sanitation")}
  ${pill(518, 140, 206, 28, "Viral → Vector control (no fungicide)")}
`,
      { height: 250, label: "Confidence-gated plant disease diagnosis and pathogen-specific treatment routing" },
    ),
  },
};
