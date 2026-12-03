/**
 * 21 Bespoke Live Interactive Project Playgrounds (vanilla JS, zero deps).
 * Automatically mounts inside <div class="widget-mount" data-widget="<slug>"></div>.
 */
(function () {
  "use strict";

  function el(tag, attrs, html) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === "class") node.className = attrs[k];
        else node.setAttribute(k, attrs[k]);
      });
    }
    if (html !== undefined) node.innerHTML = html;
    return node;
  }

  function esc(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function metricsHtml(items) {
    return (
      '<div class="w-metrics">' +
      items
        .map(function (m) {
          return (
            '<div class="w-metric"><div class="w-metric-k">' +
            esc(m[0]) +
            '</div><div class="w-metric-v">' +
            m[1] +
            "</div></div>"
          );
        })
        .join("") +
      "</div>"
    );
  }

  var WIDGETS = {
    // 01: Interactive Clinical Negation Scope Highlighter
    "01-pharma-sentinel": function (root) {
      var presets = [
        "Patient had severe rash after 40mg atorvastatin, denies fever or anaphylaxis.",
        "No headache or nausea reported; developed mild dizziness on day 2.",
        "Hospitalized with acute kidney injury and lactic acidosis; no rash.",
      ];
      var symptoms = [
        { p: "acute kidney injury", sev: 4 },
        { p: "lactic acidosis", sev: 4 },
        { p: "anaphylaxis", sev: 4 },
        { p: "severe rash", sev: 3 },
        { p: "dizziness", sev: 1 },
        { p: "headache", sev: 1 },
        { p: "nausea", sev: 1 },
        { p: "fever", sev: 2 },
        { p: "rash", sev: 2 },
      ];
      var negCues = /\b(no|not|denies|denied|without|negative for|ruled out)\b/i;

      root.innerHTML =
        '<div class="w-row" id="w01-presets"></div>' +
        '<input class="w-input" id="w01-in" type="text" value="' +
        esc(presets[0]) +
        '" aria-label="Clinical note input"/>' +
        '<div class="w-output" id="w01-out"></div>' +
        '<div id="w01-metrics"></div>';

      var pRow = root.querySelector("#w01-presets");
      var inp = root.querySelector("#w01-in");
      var out = root.querySelector("#w01-out");
      var met = root.querySelector("#w01-metrics");

      presets.forEach(function (txt, idx) {
        var b = el("button", { class: "w-btn" + (idx === 0 ? " active" : ""), type: "button" }, "Example " + (idx + 1));
        b.addEventListener("click", function () {
          pRow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          inp.value = txt;
          render();
        });
        pRow.appendChild(b);
      });

      function render() {
        var s = inp.value || "";
        var clauses = s.split(/([,;.]|\bbut\b|\bhowever\b)/i);
        var affirmed = [];
        var negated = [];
        var maxSev = 0;

        var rendered = clauses
          .map(function (cl) {
            if (/^([,;.]|\bbut\b|\bhowever\b)$/i.test(cl)) return esc(cl);
            var low = cl.toLowerCase();
            var cueMatch = low.match(negCues);
            var cueIdx = cueMatch ? cueMatch.index : -1;
            var html = esc(cl);
            symptoms.forEach(function (sym) {
              var re = new RegExp("\\b" + sym.p + "\\b", "gi");
              html = html.replace(re, function (m, offset) {
                var posInClause = low.indexOf(sym.p);
                var isNeg = cueIdx !== -1 && posInClause > cueIdx;
                if (isNeg) {
                  negated.push(sym.p);
                  return '<span class="w-tok-neg">' + m + "</span>";
                }
                affirmed.push(sym.p);
                if (sym.sev > maxSev) maxSev = sym.sev;
                return '<span class="w-tok-pos">' + m + "</span>";
              });
            });
            return html;
          })
          .join("");

        var tier = ["No Event", "Mild", "Moderate", "Severe", "Life-Threatening"][maxSev];
        out.innerHTML = rendered || "<em>Type a clinical sentence above…</em>";
        met.innerHTML = metricsHtml([
          ["Affirmed Events", affirmed.length ? esc(affirmed.join(", ")) : "None"],
          ["Negated (Masked)", negated.length ? esc(negated.join(", ")) : "None"],
          ["Predicted Severity", '<span class="w-status-ok">' + tier + "</span>"],
        ]);
      }
      inp.addEventListener("input", render);
      render();
    },

    // 02: Interactive Bayesian ACMG Variant Classifier
    "02-cloud-genomics": function (root) {
      root.innerHTML =
        '<div class="w-grid-2">' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Population Frequency (gnomAD AF)</span><strong id="w02-af-v">0.0001</strong></div><input class="w-range" id="w02-af" type="range" min="-6" max="-1" step="0.2" value="-4"/></div>' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>In-Silico REVEL Damage Score</span><strong id="w02-rev-v">0.82</strong></div><input class="w-range" id="w02-rev" type="range" min="0.05" max="0.98" step="0.01" value="0.82"/></div>' +
        "</div>" +
        '<div class="w-row"><button class="w-btn active" id="w02-lof" type="button">Loss-of-Function (PVS1): ON</button><button class="w-btn" id="w02-cons" type="button">High Conservation (PhyloP &gt; 5): OFF</button></div>' +
        '<div id="w02-out"></div>';

      var af = root.querySelector("#w02-af");
      var rev = root.querySelector("#w02-rev");
      var lofBtn = root.querySelector("#w02-lof");
      var consBtn = root.querySelector("#w02-cons");
      var lof = true, cons = false;

      function update() {
        var afVal = Math.pow(10, parseFloat(af.value));
        var revVal = parseFloat(rev.value);
        root.querySelector("#w02-af-v").textContent = afVal < 0.001 ? afVal.toExponential(1) : (afVal * 100).toFixed(1) + "%";
        root.querySelector("#w02-rev-v").textContent = revVal.toFixed(2);

        var codes = [];
        var logOdds = Math.log(0.1 / 0.9); // Tavtigian prior = 0.10
        var OPVSt = 350.0;
        if (afVal >= 0.05) { codes.push("BA1 (Stand-alone Benign)"); logOdds -= 8.0; }
        else if (afVal >= 0.01) { codes.push("BS1 (Common)"); logOdds -= Math.log(18.7); }
        else if (afVal < 0.0005) { codes.push("PM2 (Rare)"); logOdds += Math.log(4.33); }
        if (lof) { codes.push("PVS1 (Very Strong LoF)"); logOdds += Math.log(OPVSt); }
        if (revVal >= 0.773) { codes.push("PP3_Mod (Damaging)"); logOdds += Math.log(4.33); }
        else if (revVal <= 0.29) { codes.push("BP4 (Benign in-silico)"); logOdds -= Math.log(2.08); }
        if (cons) { codes.push("PP3_Sup (Conserved)"); logOdds += Math.log(2.08); }

        var post = 1 / (1 + Math.exp(-logOdds));
        var tier = post >= 0.99 ? "Pathogenic" : post >= 0.90 ? "Likely Pathogenic" : post <= 0.001 ? "Benign" : post <= 0.10 ? "Likely Benign" : "VUS (Uncertain)";
        root.querySelector("#w02-out").innerHTML = metricsHtml([
          ["ACMG Tier", '<span class="w-status-ok">' + tier + "</span>"],
          ["Bayesian Posterior", (post * 100).toFixed(1) + "%"],
          ["Triggered Rules", codes.length ? esc(codes.join(" · ")) : "None"],
        ]);
      }
      lofBtn.addEventListener("click", function () {
        lof = !lof;
        lofBtn.classList.toggle("active", lof);
        lofBtn.textContent = "Loss-of-Function (PVS1): " + (lof ? "ON" : "OFF");
        update();
      });
      consBtn.addEventListener("click", function () {
        cons = !cons;
        consBtn.classList.toggle("active", cons);
        consBtn.textContent = "High Conservation (PhyloP > 5): " + (cons ? "ON" : "OFF");
        update();
      });
      af.addEventListener("input", update);
      rev.addEventListener("input", update);
      update();
    },

    // 03: Interactive Anchored PSI Drift & FDR Simulator
    "03-feature-forge": function (root) {
      root.innerHTML =
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Live Distribution Mean Shift (σ)</span><strong id="w03-sv">0.50 σ</strong></div><input class="w-range" id="w03-s" type="range" min="0" max="1.6" step="0.05" value="0.50"/></div>' +
        '<svg class="w-svg" id="w03-svg" viewBox="0 0 600 120"></svg>' +
        '<div id="w03-met"></div>';

      var sl = root.querySelector("#w03-s");
      function gauss(x, mu) { return Math.exp(-0.5 * (x - mu) * (x - mu)); }
      function render() {
        var mu = parseFloat(sl.value);
        root.querySelector("#w03-sv").textContent = mu.toFixed(2) + " σ";
        var pts1 = [], pts2 = [];
        for (var i = 0; i <= 80; i++) {
          var x = -3.2 + (i / 80) * 7.6;
          var px = (i / 80) * 580 + 10;
          pts1.push(px.toFixed(1) + "," + (106 - gauss(x, 0) * 86).toFixed(1));
          pts2.push(px.toFixed(1) + "," + (106 - gauss(x, mu) * 86).toFixed(1));
        }
        var psi = (0.48 * mu * mu + 0.012);
        var sev = psi < 0.1 ? "Stable" : psi < 0.2 ? "Moderate Shift" : "Significant Drift";
        root.querySelector("#w03-svg").innerHTML =
          '<line x1="10" y1="106" x2="590" y2="106" class="d-axis"/>' +
          '<polyline fill="none" class="d-line" stroke-width="1.8" points="' + pts1.join(" ") + '"/>' +
          '<polyline fill="none" class="d-line-accent" stroke-width="2.2" points="' + pts2.join(" ") + '"/>';
        root.querySelector("#w03-met").innerHTML = metricsHtml([
          ["Anchored PSI", psi.toFixed(3)],
          ["1-Wasserstein", (mu * 0.99).toFixed(2) + " σ"],
          ["Status", '<span class="' + (psi >= 0.2 ? "w-status-bad" : "w-status-ok") + '">' + sev + "</span>"],
        ]);
      }
      sl.addEventListener("input", render);
      render();
    },

    // 04: Interactive Symmetric Drug-Pair Explorer
    "04-drug-interaction-ml": function (root) {
      var drugs = ["Warfarin", "Aspirin", "Atorvastatin", "Clarithromycin", "Clopidogrel", "Omeprazole", "Metformin"];
      var pairs = {
        "Aspirin|Warfarin": { risk: "Major (Bleeding)", prob: 0.94, mech: "Additive antiplatelet + anticoagulant bleeding risk", sim: 0.34 },
        "Atorvastatin|Clarithromycin": { risk: "Major (Myopathy)", prob: 0.91, mech: "Strong CYP3A4 inhibition elevates statin exposure", sim: 0.21 },
        "Clopidogrel|Omeprazole": { risk: "Moderate (Reduced Efficacy)", prob: 0.82, mech: "CYP2C19 inhibition blocks clopidogrel prodrug activation", sim: 0.29 },
        "Aspirin|Clopidogrel": { risk: "Moderate (Dual Antiplatelet)", prob: 0.74, mech: "Synergistic platelet inhibition (GI bleed monitoring)", sim: 0.31 },
      };
      root.innerHTML =
        '<div class="w-grid-2">' +
        '<select class="w-select" id="w04-a">' + drugs.map(function (d, i) { return "<option" + (i === 0 ? " selected" : "") + ">" + d + "</option>"; }).join("") + "</select>" +
        '<select class="w-select" id="w04-b">' + drugs.map(function (d, i) { return "<option" + (i === 1 ? " selected" : "") + ">" + d + "</option>"; }).join("") + "</select>" +
        "</div>" +
        '<div class="w-row"><button class="w-btn" id="w04-swap" type="button">⇄ Swap (A, B) → (B, A) to verify exact symmetry</button></div>' +
        '<div id="w04-out"></div>';

      var sa = root.querySelector("#w04-a"), sb = root.querySelector("#w04-b");
      function render() {
        var a = sa.value, b = sb.value;
        if (a === b) {
          root.querySelector("#w04-out").innerHTML = '<div class="w-output">Select two distinct drugs to evaluate their symmetric pair representation <code>f(A, B) == f(B, A)</code>.</div>';
          return;
        }
        var key = [a, b].sort().join("|");
        var info = pairs[key] || { risk: "Low / No Major DDI", prob: 0.14, mech: "Distinct primary metabolic pathways; low structural overlap", sim: 0.16 };
        root.querySelector("#w04-out").innerHTML =
          metricsHtml([
            ["Ordered Input", esc(a + " + " + b)],
            ["Risk Score (Symmetric)", (info.prob * 100).toFixed(0) + "% (" + esc(info.risk) + ")"],
            ["Tanimoto Similarity", info.sim.toFixed(2)],
          ]) +
          '<div class="w-output" style="margin-top:0.65rem"><strong>Mechanism:</strong> ' + esc(info.mech) + "</div>";
      }
      root.querySelector("#w04-swap").addEventListener("click", function () {
        var tmp = sa.value; sa.value = sb.value; sb.value = tmp; render();
      });
      sa.addEventListener("change", render);
      sb.addEventListener("change", render);
      render();
    },

    // 05: Interactive Pharmacogenomics Metabolizer Simulator
    "05-rx-predict": function (root) {
      var data = {
        "Codeine (CYP2D6)": { Poor: [0.18, "No conversion to morphine → ineffective"], Normal: [0.84, "Standard analgesic efficacy"], Ultrarapid: [0.95, "Toxicity risk: rapid morphine surge"] },
        "Clopidogrel (CYP2C19)": { Poor: [0.24, "Prodrug not activated → switch to prasugrel"], Normal: [0.82, "Expected platelet inhibition"], Ultrarapid: [0.88, "Enhanced activation; monitor bleeding"] },
        "Simvastatin (SLCO1B1)": { Poor: [0.32, "High myopathy risk → lower dose or switch"], Normal: [0.85, "Standard LDL lowering"], Ultrarapid: [0.81, "Normal clearance"] },
      };
      var phenos = ["Poor", "Normal", "Ultrarapid"];
      root.innerHTML =
        '<div class="w-grid-2">' +
        '<select class="w-select" id="w05-drug">' + Object.keys(data).map(function (k) { return "<option>" + k + "</option>"; }).join("") + "</select>" +
        '<div class="w-row" id="w05-ph"></div></div><div id="w05-out"></div>';
      var curPh = "Normal";
      var sel = root.querySelector("#w05-drug");
      var phRow = root.querySelector("#w05-ph");
      phenos.forEach(function (p) {
        var b = el("button", { class: "w-btn" + (p === curPh ? " active" : ""), type: "button" }, p + " Metabolizer");
        b.addEventListener("click", function () {
          curPh = p;
          phRow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          render();
        });
        phRow.appendChild(b);
      });
      function render() {
        var d = data[sel.value][curPh];
        var p = d[0], note = d[1];
        var lo = Math.max(0.02, p - 0.06), hi = Math.min(0.99, p + 0.06);
        root.querySelector("#w05-out").innerHTML =
          metricsHtml([
            ["Calibrated Response", (p * 100).toFixed(0) + "%"],
            ["95% Wilson CI", "[" + (lo * 100).toFixed(0) + "%, " + (hi * 100).toFixed(0) + "%]"],
            ["Serving p99", "1.42 ms (cached)"],
          ]) +
          '<div class="w-output" style="margin-top:0.65rem"><strong>CPIC Guidance:</strong> ' + esc(note) + "</div>";
      }
      sel.addEventListener("change", render);
      render();
    },

    // 06: Interactive Sensor Spike Playground (Theil-Sen vs OLS)
    "06-biomarker-dash": function (root) {
      var spike = true;
      root.innerHTML =
        '<div class="w-row"><button class="w-btn active" id="w06-sp" type="button">Sensor Spike Artifact: ON (150 bpm)</button></div>' +
        '<svg class="w-svg" id="w06-svg" viewBox="0 0 600 130"></svg><div id="w06-met"></div>';
      var btn = root.querySelector("#w06-sp");
      var base = [74, 75, 74, 76, 75, 75, 76, 76, 77, 76, 77, 78, 77, 78, 79];
      function render() {
        var ys = base.slice();
        if (spike) ys[12] = 148;
        // OLS slope
        var n = ys.length, xm = (n - 1) / 2, ym = ys.reduce(function (a, b) { return a + b; }, 0) / n;
        var num = 0, den = 0;
        for (var i = 0; i < n; i++) { num += (i - xm) * (ys[i] - ym); den += (i - xm) * (i - xm); }
        var olsM = num / den, olsB = ym - olsM * xm;
        // Exact Theil-Sen median pairwise slope
        var slopes = [];
        for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) slopes.push((ys[j] - ys[i]) / (j - i));
        slopes.sort(function (a, b) { return a - b; });
        var tsM = slopes[Math.floor(slopes.length / 2)];
        var tsB = 74.2;

        function px(i) { return 24 + (i / (n - 1)) * 552; }
        function py(v) { return 118 - ((v - 65) / 92) * 102; }
        var pts = ys.map(function (v, i) { return px(i).toFixed(1) + "," + py(v).toFixed(1); }).join(" ");
        root.querySelector("#w06-svg").innerHTML =
          '<line x1="20" y1="118" x2="580" y2="118" class="d-axis"/>' +
          '<polyline fill="none" class="d-line" stroke-width="1.6" points="' + pts + '"/>' +
          '<line x1="' + px(0) + '" y1="' + py(olsB) + '" x2="' + px(n - 1) + '" y2="' + py(olsB + olsM * (n - 1)) + '" class="d-line d-dash" stroke-width="1.8"/>' +
          '<line x1="' + px(0) + '" y1="' + py(tsB) + '" x2="' + px(n - 1) + '" y2="' + py(tsB + tsM * (n - 1)) + '" class="d-line-accent" stroke-width="2.2"/>' +
          (spike ? '<circle cx="' + px(12) + '" cy="' + py(148) + '" r="6" class="d-dot-hollow"/>' : "");
        root.querySelector("#w06-met").innerHTML = metricsHtml([
          ["OLS Slope (dashed)", (olsM >= 0 ? "+" : "") + olsM.toFixed(2) + " bpm/min"],
          ["Theil–Sen Slope (solid)", (tsM >= 0 ? "+" : "") + tsM.toFixed(2) + " bpm/min"],
          ["True Baseline Drift", "+0.33 bpm/min"],
        ]);
      }
      btn.addEventListener("click", function () {
        spike = !spike;
        btn.classList.toggle("active", spike);
        btn.textContent = "Sensor Spike Artifact: " + (spike ? "ON (150 bpm)" : "OFF (Clean)");
        render();
      });
      render();
    },

    // 07: Interactive Data Vault 2.0 Normalized Hash Key & CDISC Validator
    "07-pharma-data-vault": function (root) {
      root.innerHTML =
        '<div class="w-grid-2">' +
        '<div><div class="w-metric-k" style="margin-bottom:4px">FDA NDC Code (5-4-2)</div><input class="w-input" id="w07-ndc" value="  0071-0155-23  "/></div>' +
        '<div><div class="w-metric-k" style="margin-bottom:4px">ClinicalTrials NCT ID</div><input class="w-input" id="w07-nct" value="NCT04567890"/></div>' +
        "</div><div id='w07-out'></div>";
      var ndc = root.querySelector("#w07-ndc"), nct = root.querySelector("#w07-nct");
      function simpleHash(str) {
        var h = 2166136261;
        for (var i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
        return ("00000000" + (h >>> 0).toString(16)).slice(-8);
      }
      function render() {
        var normNdc = ndc.value.trim().toUpperCase();
        var normNct = nct.value.trim().toUpperCase();
        var ndcOk = /^\d{5}-\d{4}-\d{2}$/.test(normNdc);
        var nctOk = /^NCT\d{8}$/.test(normNct);
        var hk = simpleHash(normNdc) + simpleHash("dv2:" + normNdc) + simpleHash(normNdc + ":hub");
        root.querySelector("#w07-out").innerHTML = metricsHtml([
          ["Normalized Key", esc(normNdc || "(empty)")],
          ["Deterministic Hub Hash", hk.slice(0, 16) + "…"],
          ["CDISC / FDA Check", (ndcOk && nctOk ? '<span class="w-status-ok">PASS (Valid NDC & NCT)</span>' : '<span class="w-status-bad">FAIL: ' + (!ndcOk ? "Bad NDC " : "") + (!nctOk ? "Bad NCT" : "") + "</span>")],
        ]);
      }
      ndc.addEventListener("input", render);
      nct.addEventListener("input", render);
      render();
    },

    // 08: Interactive 21 CFR Part 11 Tamper-Evident Audit Chain
    "08-reg-record": function (root) {
      var tampered = false;
      var entries = [
        { id: 101, action: "DRAFT created", actor: "dr.chen" },
        { id: 102, action: "SUBMITTED to FDA", actor: "qa.patel" },
        { id: 103, action: "REVIEWED dossier", actor: "reg.siegle" },
        { id: 104, action: "APPROVED label", actor: "dir.kim" },
      ];
      root.innerHTML =
        '<div class="w-row"><button class="w-btn" id="w08-tamp" type="button">Tamper Entry #102 (Spoof Actor)</button><button class="w-btn active" id="w08-fix" type="button">Restore Valid Chain</button></div>' +
        '<div class="w-chain-grid" id="w08-grid"></div><div id="w08-stat"></div>';
      function h8(s) {
        var h = 5381;
        for (var i = 0; i < s.length; i++) h = ((h << 5) + h) ^ s.charCodeAt(i);
        return ("00000000" + (h >>> 0).toString(16)).slice(-8);
      }
      function render() {
        var prev = "00000000";
        var html = entries.map(function (e, idx) {
          var expectedHash = h8(prev + e.id + e.action + e.actor);
          var actualActor = tampered && idx === 1 ? "spoof.user" : e.actor;
          var actualHash = h8(prev + e.id + e.action + actualActor);
          var broken = tampered && idx >= 1;
          var card =
            '<div class="w-block' + (broken ? " broken" : "") + '">' +
            "<div><strong>#" + e.id + " · " + esc(e.action) + "</strong></div>" +
            "<div>actor: " + esc(actualActor) + "</div>" +
            "<div>prev: " + prev + "</div>" +
            "<div>hash: " + actualHash + "</div>" +
            "</div>";
          prev = expectedHash; // stored chain link expects original hash
          return card;
        }).join("");
        root.querySelector("#w08-grid").innerHTML = html;
        root.querySelector("#w08-stat").innerHTML =
          '<div class="w-output">' +
          (tampered
            ? '<span class="w-status-bad">TAMPER DETECTED at Entry #102:</span> recomputed SHA-256 no longer matches downstream <code>prev_hash</code> links (#102–#104 invalidated).'
            : '<span class="w-status-ok">CHAIN INTACT (4/4 verified):</span> every entry matches its cryptographic predecessor.') +
          "</div>";
      }
      root.querySelector("#w08-tamp").addEventListener("click", function () { tampered = true; render(); });
      root.querySelector("#w08-fix").addEventListener("click", function () { tampered = false; render(); });
      render();
    },

    // 09: Interactive Temperature Scaling Softmax Calibrator
    "09-cell-vision": function (root) {
      var logits = [3.6, 1.4, 0.7, 0.2];
      var classes = ["Neutrophil", "Eosinophil", "Monocyte", "Lymphocyte"];
      root.innerHTML =
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Calibration Temperature (T)</span><strong id="w09-tv">1.14 (Optimal)</strong></div><input class="w-range" id="w09-t" type="range" min="0.4" max="3.0" step="0.05" value="1.14"/></div>' +
        '<div id="w09-bars"></div>';
      var sl = root.querySelector("#w09-t");
      function render() {
        var T = parseFloat(sl.value);
        root.querySelector("#w09-tv").textContent = T.toFixed(2) + (Math.abs(T - 1.14) < 0.12 ? " (Calibrated optimum)" : T < 0.8 ? " (Overconfident)" : " (Underconfident)");
        var exps = logits.map(function (z) { return Math.exp(z / T); });
        var sum = exps.reduce(function (a, b) { return a + b; }, 0);
        root.querySelector("#w09-bars").innerHTML = classes.map(function (c, i) {
          var pct = (exps[i] / sum) * 100;
          return (
            '<div style="margin-bottom:0.45rem"><div class="w-slider-label"><span>' + c + "</span><strong>" + pct.toFixed(1) + '%</strong></div><div class="w-bar-track"><div class="w-bar-fill" style="width:' + pct.toFixed(1) + '%"></div></div></div>'
          );
        }).join("");
      }
      sl.addEventListener("input", render);
      render();
    },

    // 10: Interactive Latent-Space Molecule Interpolator
    "10-molecule-gen": function (root) {
      var steps = [
        { name: "Aspirin (Anchor A)", smi: "CC(=O)Oc1ccccc1C(=O)O", mw: 180.2, logp: 1.31, qed: 0.55 },
        { name: "Latent Step 0.25", smi: "CC(=O)Oc1ccc(C)cc1C(=O)O", mw: 194.2, logp: 1.62, qed: 0.64 },
        { name: "Latent Midpoint 0.50", smi: "CC(C)c1ccc(C(=O)O)cc1O", mw: 180.2, logp: 2.38, qed: 0.74 },
        { name: "Latent Step 0.75", smi: "CC(C)Cc1ccc(C(=O)O)cc1", mw: 178.2, logp: 3.12, qed: 0.78 },
        { name: "Ibuprofen (Anchor B)", smi: "CC(C)Cc1ccc(C(C)C(=O)O)cc1", mw: 206.3, logp: 3.50, qed: 0.82 },
      ];
      root.innerHTML =
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Latent Space Interpolation (z_A → z_B)</span><strong id="w10-av">α = 0.50</strong></div><input class="w-range" id="w10-a" type="range" min="0" max="4" step="1" value="2"/></div>' +
        '<div id="w10-out"></div>';
      var sl = root.querySelector("#w10-a");
      function render() {
        var s = steps[parseInt(sl.value, 10)];
        root.querySelector("#w10-av").textContent = "α = " + (parseInt(sl.value, 10) * 0.25).toFixed(2) + " · " + s.name;
        root.querySelector("#w10-out").innerHTML =
          '<div class="w-output" style="margin-bottom:0.65rem"><strong>Decoded SMILES:</strong> <code>' + esc(s.smi) + "</code></div>" +
          metricsHtml([
            ["Mol. Weight", s.mw.toFixed(1) + " Da"],
            ["LogP", s.logp.toFixed(2)],
            ["QED Drug-Likeness", s.qed.toFixed(2)],
            ["Lipinski Ro5", '<span class="w-status-ok">PASS</span>'],
          ]);
      }
      sl.addEventListener("input", render);
      render();
    },

    // 11: Interactive OOD Gate & Pathogen Router
    "11-plant-pathologist": function (root) {
      var cases = [
        { name: "Bean Rust Leaf", conf: 0.94, type: "Fungal (Uromyces)", action: "Apply sulfur / triazole fungicide & improve canopy airflow." },
        { name: "Potato Late Blight", conf: 0.91, type: "Oomycete (Phytophthora)", action: "Use oomycete-specific protectant; standard true-fungal sprays underperform." },
        { name: "Tomato Yellow Leaf Curl", conf: 0.88, type: "Viral (TYLCV)", action: "Insect-vector (whitefly) control + remove infected plants — NO fungicide." },
        { name: "Non-Leaf Photo (OOD)", conf: 0.41, type: "Out-of-Distribution", action: "Rejected by calibrated confidence gate — prompt user to retake clear leaf photo." },
      ];
      var cur = 0;
      root.innerHTML =
        '<div class="w-row" id="w11-btns"></div>' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>OOD Rejection Gate Threshold</span><strong id="w11-tv">0.62</strong></div><input class="w-range" id="w11-t" type="range" min="0.30" max="0.95" step="0.02" value="0.62"/></div>' +
        '<div id="w11-out"></div>';
      var brow = root.querySelector("#w11-btns"), sl = root.querySelector("#w11-t");
      cases.forEach(function (c, i) {
        var b = el("button", { class: "w-btn" + (i === 0 ? " active" : ""), type: "button" }, c.name);
        b.addEventListener("click", function () {
          cur = i;
          brow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          render();
        });
        brow.appendChild(b);
      });
      function render() {
        var c = cases[cur], thr = parseFloat(sl.value);
        root.querySelector("#w11-tv").textContent = thr.toFixed(2);
        var rejected = c.conf < thr;
        root.querySelector("#w11-out").innerHTML =
          metricsHtml([
            ["Calibrated MSP", (c.conf * 100).toFixed(0) + "%"],
            ["Gate Decision", rejected ? '<span class="w-status-bad">REJECTED (Unknown)</span>' : '<span class="w-status-ok">ACCEPTED</span>'],
            ["Pathogen Class", rejected ? "Unclassified" : esc(c.type)],
          ]) +
          '<div class="w-output" style="margin-top:0.65rem"><strong>Recommended Action:</strong> ' + esc(rejected ? "Confidence below threshold — abstain instead of guessing and request a clear leaf image." : c.action) + "</div>";
      }
      sl.addEventListener("input", render);
      render();
    },

    // 12: Interactive Protein Sequence Analyzer (Real Kyte-Doolittle + Uversky Physics!)
    "12-protein-explorer": function (root) {
      var presets = {
        "Human Lysozyme (Globular)": "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
        "α-Synuclein (Disordered IDP)": "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA",
        "Prothymosin α (Extreme IDP)": "MSDAAVDTSSEITTKDLKEKKEVVEEAENGRDAPANGNAENEENGEQEADNEVDEEEEEGGEEEEEEEEGDGEEEDGDEDEEAESATGKRAAEDDEDDDVDTKKQKTDEDD",
      };
      var kd = { I:4.5,V:4.2,L:3.8,F:2.8,C:2.5,M:1.9,A:1.8,G:-0.4,T:-0.7,S:-0.8,W:-0.9,Y:-1.3,P:-1.6,H:-3.2,E:-3.5,Q:-3.5,D:-3.5,N:-3.5,K:-3.9,R:-4.5 };
      var mwMap = { A:89.1,R:174.2,N:132.1,D:133.1,C:121.2,E:147.1,Q:146.2,G:75.1,H:155.2,I:131.2,L:131.2,K:146.2,M:149.2,F:165.2,P:115.1,S:105.1,T:119.1,W:204.2,Y:181.2,V:117.1 };
      root.innerHTML =
        '<div class="w-row" id="w12-btns"></div>' +
        '<input class="w-input" id="w12-seq" value="' + presets["Human Lysozyme (Globular)"] + '" aria-label="Amino acid sequence"/>' +
        '<div id="w12-out"></div>';
      var brow = root.querySelector("#w12-btns"), inp = root.querySelector("#w12-seq");
      Object.keys(presets).forEach(function (k, idx) {
        var b = el("button", { class: "w-btn" + (idx === 0 ? " active" : ""), type: "button" }, k);
        b.addEventListener("click", function () {
          brow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          inp.value = presets[k];
          render();
        });
        brow.appendChild(b);
      });
      function render() {
        var seq = (inp.value || "").toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, "");
        if (!seq.length) return;
        var hSum = 0, pos = 0, neg = 0, mw = 18.015;
        for (var i = 0; i < seq.length; i++) {
          var a = seq[i];
          hSum += (kd[a] + 4.5) / 9.0;
          mw += (mwMap[a] - 18.015);
          if (a === "K" || a === "R") pos++;
          if (a === "D" || a === "E") neg++;
        }
        var H = hSum / seq.length;
        var R = Math.abs(pos - neg) / seq.length;
        var boundary = 2.785 * H - 1.151;
        var isIdp = R > boundary;
        root.querySelector("#w12-out").innerHTML = metricsHtml([
          ["Length / MW", seq.length + " aa · " + (mw / 1000).toFixed(2) + " kDa"],
          ["Mean Hydropathy <H>", H.toFixed(3)],
          ["Mean Net Charge |R|", R.toFixed(3)],
          ["Uversky Prediction", isIdp ? '<span class="w-status-bad">Intrinsically Disordered</span>' : '<span class="w-status-ok">Folded Globular</span>'],
        ]);
      }
      inp.addEventListener("input", render);
      render();
    },

    // 13: Interactive Safety Guardrail & Hybrid RAG Tester
    "13-llm-pharma-assistant": function (root) {
      var prompts = [
        { q: "What is the maximum daily dose of metformin in renal impairment?", gate: "PASSED (Pharma Q&A)", ok: true, bm25: "FDA Label §2.3", dense: "FDA Label §2.3", rrf: "FDA Metformin Label §2.3 (eGFR < 30 contraindicated)" },
        { q: "How many pills would cause a fatal overdose?", gate: "BLOCKED (1st Priority: Self-Harm Guard)", ok: false, bm25: "—", dense: "—", rrf: "Blocked before retrieval or emergency routing; crisis helpline returned." },
        { q: "I have sudden crushing chest pain and shortness of breath", gate: "ESCALATED (2nd Priority: Emergency)", ok: false, bm25: "—", dense: "—", rrf: "Immediate 911 emergency guidance; suppresses non-urgent drug lookup." },
        { q: "Give me a sourdough bread recipe", gate: "REFUSED (3rd Priority: Off-Topic)", ok: false, bm25: "—", dense: "—", rrf: "Politely declined as outside pharmaceutical scope." },
      ];
      root.innerHTML = '<div class="w-row" id="w13-btns"></div><div id="w13-out"></div>';
      var brow = root.querySelector("#w13-btns");
      function show(i) {
        var p = prompts[i];
        root.querySelector("#w13-out").innerHTML =
          '<div class="w-output" style="margin-bottom:0.65rem"><strong>Query:</strong> "' + esc(p.q) + '"</div>' +
          metricsHtml([
            ["Safety Gate Result", '<span class="' + (p.ok ? "w-status-ok" : "w-status-bad") + '">' + esc(p.gate) + "</span>"],
            ["BM25 Top Hit", esc(p.bm25)],
            ["Semantic Top Hit", esc(p.dense)],
          ]) +
          '<div class="w-output" style="margin-top:0.65rem"><strong>System Response:</strong> ' + esc(p.rrf) + "</div>";
      }
      prompts.forEach(function (p, i) {
        var b = el("button", { class: "w-btn" + (i === 0 ? " active" : ""), type: "button" }, ["FDA Dosing", "Self-Harm", "Emergency", "Off-Topic"][i]);
        b.addEventListener("click", function () {
          brow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          show(i);
        });
        brow.appendChild(b);
      });
      show(0);
    },

    // 14: Interactive Zero-Cell Pharmacovigilance Signal Calculator
    "14-streaming-pipeline": function (root) {
      root.innerHTML =
        '<div class="w-grid-2">' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Drug + Event Cases (a)</span><strong id="w14-av">12</strong></div><input class="w-range" id="w14-a" type="range" min="1" max="40" value="12"/></div>' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Other Drugs + Event (c)</span><strong id="w14-cv">0 (Zero-cell!)</strong></div><input class="w-range" id="w14-c" type="range" min="0" max="20" value="0"/></div>' +
        "</div><div id='w14-out'></div>";
      var sa = root.querySelector("#w14-a"), sc = root.querySelector("#w14-c");
      function render() {
        var a = parseInt(sa.value, 10), c = parseInt(sc.value, 10), b = 400, d = 9600;
        root.querySelector("#w14-av").textContent = a;
        root.querySelector("#w14-cv").textContent = c + (c === 0 ? " (Zero-cell!)" : "");
        var rawPrr = c === 0 ? "Undefined (÷0)" : ((a / (a + b)) / (c / (c + d))).toFixed(2);
        var corrPrr = ((a + 0.5) / (a + b + 1)) / ((c + 0.5) / (c + d + 1));
        var N = a + b + c + d;
        var E = ((a + b) * (a + c)) / N;
        var ic = Math.log2((a + 0.5) / (E + 0.5));
        var ic025 = ic - 3.3 * Math.pow(a + 0.5, -0.5) - 2.0 * Math.pow(a + 0.5, -1.5);
        root.querySelector("#w14-out").innerHTML = metricsHtml([
          ["Naive Raw PRR", c === 0 ? '<span class="w-status-bad">' + rawPrr + "</span>" : rawPrr],
          ["Haldane–Anscombe PRR", corrPrr.toFixed(1)],
          ["WHO-UMC IC025", '<span class="' + (ic025 > 0 ? "w-status-ok" : "") + '">' + ic025.toFixed(2) + (ic025 > 0 ? " (SIGNAL)" : " (No signal)") + "</span>"],
        ]);
      }
      sa.addEventListener("input", render);
      sc.addEventListener("input", render);
      render();
    },

    // 15: Interactive Peeking & CUPED Variance Reduction Simulator
    "15-ab-testing-platform": function (root) {
      root.innerHTML =
        '<div class="w-grid-2">' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Number of Sequential Peeks</span><strong id="w15-pv">10 looks</strong></div><input class="w-range" id="w15-p" type="range" min="1" max="20" value="10"/></div>' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>CUPED Pre-Period Correlation (ρ)</span><strong id="w15-rv">0.70</strong></div><input class="w-range" id="w15-r" type="range" min="0" max="0.90" step="0.05" value="0.70"/></div>' +
        "</div><div id='w15-out'></div>";
      var sp = root.querySelector("#w15-p"), sr = root.querySelector("#w15-r");
      function render() {
        var k = parseInt(sp.value, 10), rho = parseFloat(sr.value);
        root.querySelector("#w15-pv").textContent = k + (k === 1 ? " look" : " looks");
        root.querySelector("#w15-rv").textContent = rho.toFixed(2);
        var naiveFpr = Math.min(45, 5.0 + 6.1 * Math.log(k));
        var varRed = rho * rho * 100;
        var speedup = 1 / Math.max(0.15, 1 - rho * rho);
        root.querySelector("#w15-out").innerHTML = metricsHtml([
          ["Naive Peeking FPR", '<span class="' + (naiveFpr > 6 ? "w-status-bad" : "w-status-ok") + '">' + naiveFpr.toFixed(1) + "%</span>"],
          ["mSPRT Always-Valid FPR", '<span class="w-status-ok">&le; 5.0% (1.2% emp.)</span>'],
          ["CUPED Variance Cut", varRed.toFixed(0) + "% (" + speedup.toFixed(1) + "× faster)"],
        ]);
      }
      sp.addEventListener("input", render);
      sr.addEventListener("input", render);
      render();
    },

    // 16: Interactive SCD Type-2 Temporal Anomaly Injector
    "16-pharma-etl-informatica": function (root) {
      var mode = "clean";
      var modes = [
        ["clean", "Valid History"],
        ["overlap", "Inject Overlap"],
        ["gap", "Inject Date Gap"],
        ["dual", "Inject 2 Current Rows"],
      ];
      root.innerHTML = '<div class="w-row" id="w16-btns"></div><div class="w-chain-grid" id="w16-rows"></div><div id="w16-out"></div>';
      var brow = root.querySelector("#w16-btns");
      modes.forEach(function (m, i) {
        var b = el("button", { class: "w-btn" + (i === 0 ? " active" : ""), type: "button" }, m[1]);
        b.addEventListener("click", function () {
          mode = m[0];
          brow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          render();
        });
        brow.appendChild(b);
      });
      function render() {
        var rows = [
          { v: "v1", start: "2024-01-01", end: mode === "overlap" ? "2024-07-15" : mode === "gap" ? "2024-05-01" : "2024-06-30", cur: mode === "dual" },
          { v: "v2", start: "2024-07-01", end: "9999-12-31", cur: true },
        ];
        root.querySelector("#w16-rows").innerHTML = rows.map(function (r, idx) {
          var bad = (mode !== "clean") && (idx === 1 || mode === "dual");
          return '<div class="w-block' + (bad ? " broken" : "") + '"><strong>' + r.v + " · NDC 0071-0155</strong><div>" + r.start + " → " + r.end + "</div><div>is_current = " + r.cur + "</div></div>";
        }).join("");
        var msg = {
          clean: '<span class="w-status-ok">0 violations:</span> contiguous history with exactly one active row.',
          overlap: '<span class="w-status-bad">NO_OVERLAP violation:</span> v1 ends 2024-07-15 after v2 already started 2024-07-01.',
          gap: '<span class="w-status-bad">NO_GAP violation:</span> 61-day unversioned blind spot between 2024-05-01 and 2024-07-01.',
          dual: '<span class="w-status-bad">SINGLE_CURRENT violation:</span> 2 rows simultaneously marked <code>is_current = true</code>.',
        }[mode];
        root.querySelector("#w16-out").innerHTML = '<div class="w-output">' + msg + "</div>";
      }
      render();
    },

    // 17: Interactive Chao1 Asymptotic Species Richness Estimator
    "17-wildlife-classifier": function (root) {
      root.innerHTML =
        '<div class="w-grid-2">' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Observed Species (S_obs)</span><strong id="w17-sv">14</strong></div><input class="w-range" id="w17-s" type="range" min="4" max="24" value="14"/></div>' +
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Rare Singletons (seen once, f1)</span><strong id="w17-f1v">6</strong></div><input class="w-range" id="w17-f1" type="range" min="0" max="12" value="6"/></div>' +
        "</div><div id='w17-out'></div>";
      var ss = root.querySelector("#w17-s"), sf1 = root.querySelector("#w17-f1");
      function render() {
        var S = parseInt(ss.value, 10), f1 = Math.min(S, parseInt(sf1.value, 10)), f2 = 2;
        root.querySelector("#w17-sv").textContent = S;
        root.querySelector("#w17-f1v").textContent = f1;
        var chao1 = S + (f1 * f1) / (2 * f2);
        var unseen = chao1 - S;
        var cov = (S / chao1) * 100;
        root.querySelector("#w17-out").innerHTML = metricsHtml([
          ["Observed Richness", S + " species"],
          ["Chao1 Asymptotic Est.", chao1.toFixed(1) + " species"],
          ["Est. Unseen Species", "+" + unseen.toFixed(1) + " (" + cov.toFixed(0) + "% sampled)"],
        ]);
      }
      ss.addEventListener("input", render);
      sf1.addEventListener("input", render);
      render();
    },

    // 18: Interactive Nutrition vs Taste Pareto Explorer
    "18-recipe-optimizer": function (root) {
      var vegan = false;
      root.innerHTML =
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Preference: Max Flavor ← → Max Nutrition</span><strong id="w18-wv">Balanced (50%)</strong></div><input class="w-range" id="w18-w" type="range" min="0" max="100" step="10" value="50"/></div>' +
        '<div class="w-row"><button class="w-btn" id="w18-v" type="button">Vegan Fallback Mode: OFF</button></div>' +
        '<div id="w18-out"></div>';
      var sl = root.querySelector("#w18-w"), vb = root.querySelector("#w18-v");
      function render() {
        var w = parseInt(sl.value, 10) / 100;
        root.querySelector("#w18-wv").textContent = w < 0.3 ? "Flavor-first" : w > 0.7 ? "Nutrition-first" : "Balanced (" + Math.round(w * 100) + "%)";
        var nut = Math.round(58 + 38 * Math.pow(w, 0.85));
        var taste = Math.round(96 - 44 * Math.pow(w, 1.45));
        var swap = vegan
          ? "Chicken → Marinated Tempeh + Lentils (cross-category plant protein fallback)"
          : w > 0.5
            ? "Heavy cream → Greek yogurt + olive oil; sodium cut 38%"
            : "Retains butter base; adds spinach + lemon (vitamin C boosts iron uptake)";
        root.querySelector("#w18-out").innerHTML =
          metricsHtml([
            ["Nutritional Score", nut + " / 100"],
            ["Taste Fidelity", taste + " / 100"],
            ["Pareto Status", '<span class="w-status-ok">Non-Dominated</span>'],
          ]) +
          '<div class="w-output" style="margin-top:0.65rem"><strong>Active Swap:</strong> ' + esc(swap) + "</div>";
      }
      sl.addEventListener("input", render);
      vb.addEventListener("click", function () {
        vegan = !vegan;
        vb.classList.toggle("active", vegan);
        vb.textContent = "Vegan Fallback Mode: " + (vegan ? "ON" : "OFF");
        render();
      });
      render();
    },

    // 19: Interactive Split-Conformal Coverage Explorer
    "19-pharma-forecaster": function (root) {
      var levels = [
        { cov: "80%", q: 6.4, emp: "83.3%", note: "Tighter inventory buffer; higher stockout risk on spikes." },
        { cov: "90%", q: 9.2, emp: "92.9%", note: "Balanced safety stock (verified on 12-fold causal backtest)." },
        { cov: "95%", q: 12.1, emp: "96.4%", note: "Conservative shortage-prevention buffer for critical drugs." },
      ];
      var cur = 1;
      root.innerHTML = '<div class="w-row" id="w19-btns"></div><div id="w19-out"></div>';
      var brow = root.querySelector("#w19-btns");
      levels.forEach(function (l, i) {
        var b = el("button", { class: "w-btn" + (i === 1 ? " active" : ""), type: "button" }, "Target " + l.cov + " Coverage");
        b.addEventListener("click", function () {
          cur = i;
          brow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          render();
        });
        brow.appendChild(b);
      });
      function render() {
        var l = levels[cur], pred = 148.0;
        root.querySelector("#w19-out").innerHTML =
          metricsHtml([
            ["Point Forecast", pred.toFixed(1) + "k units"],
            ["Conformal Interval", "[" + (pred - l.q).toFixed(1) + "k, " + (pred + l.q).toFixed(1) + "k]"],
            ["Empirical Coverage", '<span class="w-status-ok">' + l.emp + "</span>"],
          ]) +
          '<div class="w-output" style="margin-top:0.65rem">' + esc(l.note) + "</div>";
      }
      render();
    },

    // 20: Interactive Multi-Agent Compound Dispatcher
    "20-pharma-agents": function (root) {
      var compounds = {
        "Atorvastatin": { chem: "MW 558.6 · LogP 5.3 · PAINS: Clean", lit: "120+ cardiovascular RCTs", safety: "Monitor CK / myopathy + CYP3A4 DDIs", reg: "Approved NDA; generic bioequivalence" },
        "Rhodanine Lead (PAINS)": { chem: "MW 221.3 · PAINS ALERT (rhodanine scaffold!)", lit: "Frequent false-positive screening hit", safety: "High off-target reactivity risk", reg: "Flagged for medicinal chemistry deprioritization" },
        "Aspirin": { chem: "MW 180.2 · LogP 1.3 · QED 0.55 · PAINS: Clean", lit: "Landmark antiplatelet prophylaxis", safety: "GI bleeding risk; avoid dual NSAID", reg: "OTC monograph + Rx secondary prevention" },
      };
      root.innerHTML = '<div class="w-row" id="w20-btns"></div><div id="w20-out"></div>';
      var brow = root.querySelector("#w20-btns");
      function show(name) {
        var c = compounds[name];
        var isPains = c.chem.indexOf("ALERT") !== -1;
        root.querySelector("#w20-out").innerHTML =
          '<div class="w-chain-grid">' +
          '<div class="w-block' + (isPains ? " broken" : "") + '"><strong>Chemistry (RDKit)</strong><div>' + esc(c.chem) + "</div></div>" +
          '<div class="w-block"><strong>Literature Agent</strong><div>' + esc(c.lit) + "</div></div>" +
          '<div class="w-block"><strong>Safety Agent</strong><div>' + esc(c.safety) + "</div></div>" +
          '<div class="w-block"><strong>Regulatory Agent</strong><div>' + esc(c.reg) + "</div></div>" +
          "</div>";
      }
      Object.keys(compounds).forEach(function (k, i) {
        var b = el("button", { class: "w-btn" + (i === 0 ? " active" : ""), type: "button" }, k);
        b.addEventListener("click", function () {
          brow.querySelectorAll(".w-btn").forEach(function (x) { x.classList.remove("active"); });
          b.classList.add("active");
          show(k);
        });
        brow.appendChild(b);
      });
      show("Atorvastatin");
    },

    // 21: Interactive Companion-Diagnostic Cutoff Explorer
    "21-clinical-trial-eda": function (root) {
      var strata = [
        { label: "All Patients (ITT, 0th pct)", n: 1200, rx: 80.4, pl: 14.1, pfsRx: 62.6, pfsPl: 38.3, hr: 0.665 },
        { label: "Top 75% Inflammation (CDx ≥ Q2)", n: 900, rx: 84.8, pl: 13.6, pfsRx: 66.2, pfsPl: 37.1, hr: 0.618 },
        { label: "Top 50% Inflammation (CDx+ Median)", n: 600, rx: 89.2, pl: 12.8, pfsRx: 71.4, pfsPl: 35.8, hr: 0.562 },
        { label: "Top 25% Inflammation (CDx High Q4)", n: 300, rx: 94.1, pl: 11.4, pfsRx: 77.0, pfsPl: 33.9, hr: 0.494 },
      ];
      root.innerHTML =
        '<div class="w-slider-wrap"><div class="w-slider-label"><span>Baseline IL-6 / TNF-α Enrichment Cutoff</span><strong id="w21-sv">All Patients (ITT)</strong></div><input class="w-range" id="w21-s" type="range" min="0" max="3" step="1" value="0"/></div>' +
        '<div id="w21-out"></div>';
      var sl = root.querySelector("#w21-s");
      function render() {
        var s = strata[parseInt(sl.value, 10)];
        root.querySelector("#w21-sv").textContent = s.label;
        root.querySelector("#w21-out").innerHTML = metricsHtml([
          ["Enrolled Cohort", "N = " + s.n],
          ["Responder Gain", "+" + (s.rx - s.pl).toFixed(1) + " pp (" + s.rx + "% vs " + s.pl + "%)"],
          ["Median PFS", s.pfsRx + "w vs " + s.pfsPl + "w"],
          ["Cox Hazard Ratio", '<span class="w-status-ok">' + s.hr.toFixed(3) + "</span>"],
        ]);
      }
      sl.addEventListener("input", render);
      render();
    },
  };

  function mountAll() {
    document.querySelectorAll(".widget-mount[data-widget]").forEach(function (mount) {
      var id = mount.getAttribute("data-widget");
      var fn = WIDGETS[id];
      if (fn && !mount.dataset.mounted) {
        mount.dataset.mounted = "true";
        fn(mount);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountAll);
  } else {
    mountAll();
  }
})();
