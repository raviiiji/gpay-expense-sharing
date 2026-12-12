const DEFAULT_USERS = ["Aarav", "Bhavna", "Chirag", "Diya", "Eshan"];

const state = {
  ledger: [],
  netBalancesPaise: {},
  cumulativeBiasMillipaise: {},
};

function toPaise(val) {
  return Math.round(Number(val) * 100);
}

function fromPaise(p) {
  return (p / 100).toFixed(2);
}

function fmtINR(val) {
  return "₹" + Number(val).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

// Exact Hamilton Largest Remainder Method with cumulative millipaise fairness tie-breaker
function allocateWeightsPaise(totalPaise, participants, weightsMap) {
  const weights = participants.map((u) => Number(weightsMap[u] ?? 1));
  const sumW = weights.reduce((a, b) => a + b, 0);
  if (sumW <= 0) throw new Error("Weights must sum to > 0");

  const exact = weights.map((w) => (totalPaise * w) / sumW);
  const floors = exact.map((e) => Math.floor(e));
  const remainders = exact.map((e, i) => e - floors[i]);
  const leftover = totalPaise - floors.reduce((a, b) => a + b, 0);

  const order = participants.map((_, i) => i).sort((a, b) => {
    const rDiff = Math.round(remainders[b] * 1e9) - Math.round(remainders[a] * 1e9);
    if (rDiff !== 0) return rDiff;
    const biasA = state.cumulativeBiasMillipaise[participants[a]] || 0;
    const biasB = state.cumulativeBiasMillipaise[participants[b]] || 0;
    if (biasA !== biasB) return biasA - biasB;
    return participants[a].localeCompare(participants[b]);
  });

  const allocated = [...floors];
  for (let k = 0; k < leftover; k++) {
    allocated[order[k]] += 1;
  }

  const sharesPaise = {};
  const adjPaise = {};
  participants.forEach((u, i) => {
    sharesPaise[u] = allocated[i];
    adjPaise[u] = allocated[i] - floors[i];
    if (leftover > 0) {
      state.cumulativeBiasMillipaise[u] =
        (state.cumulativeBiasMillipaise[u] || 0) + Math.round((allocated[i] - exact[i]) * 1000);
    }
  });
  return { sharesPaise, adjPaise };
}

function addTransaction({ description, txType, totalInr, paidByInr, participants, splitMode, splitParams }) {
  const totalPaise = toPaise(totalInr);
  const allUsers = Array.from(new Set([...participants, ...Object.keys(paidByInr)]));

  const paidPaise = {};
  allUsers.forEach((u) => {
    paidPaise[u] = toPaise(paidByInr[u] || 0);
  });
  const paidSum = Object.values(paidPaise).reduce((a, b) => a + b, 0);
  if (paidSum !== totalPaise) {
    // Adjust largest/first payer by rounding cent difference if any
    const lead = participants[0] || allUsers[0];
    paidPaise[lead] = (paidPaise[lead] || 0) + (totalPaise - paidSum);
  }

  let shares;
  if (splitMode === "equal") {
    const w = Object.fromEntries(participants.map((u) => [u, 1]));
    shares = allocateWeightsPaise(totalPaise, participants, w);
  } else if (splitMode === "weighted" || splitMode === "percentage") {
    shares = allocateWeightsPaise(totalPaise, participants, splitParams);
  } else if (splitMode === "exact") {
    const raw = {};
    participants.forEach((u) => {
      raw[u] = toPaise(splitParams[u] || 0);
    });
    const diff = totalPaise - Object.values(raw).reduce((a, b) => a + b, 0);
    if (Math.abs(diff) > participants.length) {
      throw new Error(`Exact shares must sum to ₹${fromPaise(totalPaise)}`);
    }
    if (diff !== 0) raw[participants[0]] += diff;
    shares = { sharesPaise: raw, adjPaise: Object.fromEntries(participants.map((u) => [u, 0])) };
  }

  const netDeltaPaise = {};
  allUsers.forEach((u) => {
    const pEff = txType === "refund" ? -paidPaise[u] : paidPaise[u];
    const oEff = txType === "refund" ? -(shares.sharesPaise[u] || 0) : (shares.sharesPaise[u] || 0);
    netDeltaPaise[u] = pEff - oEff;
    state.netBalancesPaise[u] = (state.netBalancesPaise[u] || 0) + netDeltaPaise[u];
  });

  state.ledger.unshift({
    id: `LIVE-${state.ledger.length + 1}`,
    description,
    txType,
    totalPaise,
    splitMode,
    owedPaise: shares.sharesPaise,
    adjPaise: shares.adjPaise,
    netDeltaPaise,
  });

  renderLiveState();
}

// Greedy Min-Cash-Flow + Exact Pair Matching Debt Simplifier
function simplifyBalances(netMap) {
  const balances = {};
  Object.entries(netMap).forEach(([u, b]) => {
    if (b !== 0) balances[u] = b;
  });

  const transfers = [];
  // Phase 1: Exact-amount 1-to-1 pair cancellation
  const debtors = Object.entries(balances).filter(([, b]) => b < 0);
  const creditors = Object.entries(balances).filter(([, b]) => b > 0);
  debtors.forEach(([du, db]) => {
    const match = creditors.find(([cu, cb]) => balances[cu] > 0 && cb === -db);
    if (match && balances[du] !== 0) {
      transfers.push({ from: du, to: match[0], paise: -db, tag: "Exact Pair Match" });
      balances[du] = 0;
      balances[match[0]] = 0;
    }
  });

  // Phase 2: Greedy largest debtor -> largest creditor
  while (true) {
    const remCred = Object.entries(balances).filter(([, b]) => b > 0).sort((a, b) => b[1] - a[1]);
    const remDebt = Object.entries(balances).filter(([, b]) => b < 0).sort((a, b) => a[1] - b[1]);
    if (!remCred.length || !remDebt.length) break;

    const [cUser, cAmt] = remCred[0];
    const [dUser, dNeg] = remDebt[0];
    const settle = Math.min(cAmt, -dNeg);
    transfers.push({ from: dUser, to: cUser, paise: settle, tag: "Min-Cash-Flow" });
    balances[cUser] -= settle;
    balances[dUser] += settle;
  }
  return transfers;
}

function renderLiveState() {
  const transfers = simplifyBalances(state.netBalancesPaise);
  const tList = document.getElementById("simplifiedTransfersList");
  const tPill = document.getElementById("transferSavingsPill");
  tPill.textContent = `${transfers.length} UPI transfer${transfers.length === 1 ? "" : "s"}`;

  if (!transfers.length) {
    tList.innerHTML = `<p class="hint">All settled! Zero pending UPI transfers.</p>`;
  } else {
    tList.innerHTML = transfers
      .map(
        (t) => `
      <div class="transfer-item">
        <div>
          <strong>${t.from}</strong> → <strong>${t.to}</strong>
          <span class="pill pill-blue" style="margin-left:8px;">${t.tag}</span>
        </div>
        <div class="transfer-amt">${fmtINR(t.paise / 100)}</div>
      </div>`
      )
      .join("");
  }

  const allUsers = Array.from(new Set([...DEFAULT_USERS, ...Object.keys(state.netBalancesPaise)]));
  const sumPaise = allUsers.reduce((acc, u) => acc + (state.netBalancesPaise[u] || 0), 0);
  document.getElementById("zeroSumBadge").textContent =
    sumPaise === 0 ? "Zero-Sum Verified (Δ = 0p)" : `Drift: ${sumPaise}p`;

  document.getElementById("netBalancesGrid").innerHTML = allUsers
    .map((u) => {
      const bal = (state.netBalancesPaise[u] || 0) / 100;
      const bias = ((state.cumulativeBiasMillipaise[u] || 0) / 1000).toFixed(3);
      const cls = bal > 0 ? "pos" : bal < 0 ? "neg" : "";
      const sign = bal > 0 ? "+" : "";
      return `
      <div class="balance-tile">
        <div class="balance-name">${u}</div>
        <div class="balance-val ${cls}">${sign}${fmtINR(bal)}</div>
        <div class="balance-bias">Rounding bias: ${bias}p</div>
      </div>`;
    })
    .join("");

  document.getElementById("ledgerCount").textContent = String(state.ledger.length);
  document.getElementById("liveLedgerList").innerHTML = state.ledger.length
    ? state.ledger
        .map((tx) => {
          const sharesSummary = Object.entries(tx.owedPaise)
            .map(([u, p]) => `${u}: ${fmtINR(p / 100)}${tx.adjPaise[u] ? ` (+${tx.adjPaise[u]}p)` : ""}`)
            .join(" · ");
          const typeBadge =
            tx.txType === "refund"
              ? `<span class="pill pill-amber">REFUND</span>`
              : `<span class="pill pill-green">${tx.splitMode.toUpperCase()}</span>`;
          return `
        <div class="ledger-item">
          <div class="ledger-head">
            <span>${tx.description} ${typeBadge}</span>
            <span>${fmtINR(tx.totalPaise / 100)}</span>
          </div>
          <div class="hint">${sharesSummary}</div>
        </div>`;
        })
        .join("")
    : `<p class="hint">No transactions yet. Add one on the left or click an Edge-Case Preset above.</p>`;
}

function buildInputRows(config = null) {
  const tbody = document.getElementById("participantsInputBody");
  const mode = document.getElementById("splitMode").value;
  const users = config?.users || DEFAULT_USERS;
  tbody.innerHTML = users
    .map((u, idx) => {
      const included = config ? config.included.includes(u) : idx < 3;
      const paid = config ? config.paid[u] || 0 : idx === 0 ? 1000 : 0;
      const param = config ? config.params[u] ?? 1 : mode === "percentage" ? (idx < 3 ? 33.3 : 0) : 1;
      return `
      <tr data-user="${u}">
        <td><input type="checkbox" class="inc-box" ${included ? "checked" : ""} /></td>
        <td><strong>${u}</strong></td>
        <td><input type="number" step="0.01" min="0" class="paid-input" value="${paid}" /></td>
        <td><input type="number" step="0.01" min="0" class="param-input" value="${param}" ${mode === "equal" ? "disabled" : ""} /></td>
      </tr>`;
    })
    .join("");
}

function resetLedger() {
  state.ledger = [];
  state.netBalancesPaise = {};
  state.cumulativeBiasMillipaise = {};
  renderLiveState();
}

function applyPreset(name) {
  if (name === "reset") {
    resetLedger();
    return;
  }
  if (name === "equal_3x") {
    resetLedger();
    for (let i = 1; i <= 3; i++) {
      addTransaction({
        description: `Office Lunch #${i} (Rotating 1p)`,
        txType: "expense",
        totalInr: 1000.0,
        paidByInr: { Aarav: 1000.0 },
        participants: ["Aarav", "Bhavna", "Chirag"],
        splitMode: "equal",
        splitParams: {},
      });
    }
  } else if (name === "weighted_rent") {
    resetLedger();
    addTransaction({
      description: "Monthly Apartment Rent (Weighted Rooms)",
      txType: "expense",
      totalInr: 46000.0,
      paidByInr: { Aarav: 46000.0 },
      participants: ["Aarav", "Bhavna", "Chirag", "Diya"],
      splitMode: "weighted",
      splitParams: { Aarav: 1.3, Bhavna: 1.3, Chirag: 1.0, Diya: 1.0 },
    });
  } else if (name === "multi_payer") {
    resetLedger();
    addTransaction({
      description: "Goa Villa Booking (Multi-Payer)",
      txType: "expense",
      totalInr: 12000.0,
      paidByInr: { Aarav: 8500.0, Bhavna: 3500.0 },
      participants: ["Aarav", "Bhavna", "Chirag", "Diya"],
      splitMode: "percentage",
      splitParams: { Aarav: 25, Bhavna: 25, Chirag: 30, Diya: 20 },
    });
  } else if (name === "partial_refund") {
    if (!state.ledger.length) applyPreset("multi_payer");
    addTransaction({
      description: "Partial Merchant Cancellation Refund",
      txType: "refund",
      totalInr: 4000.0,
      paidByInr: { Aarav: 4000.0 },
      participants: ["Aarav", "Bhavna", "Chirag", "Diya"],
      splitMode: "percentage",
      splitParams: { Aarav: 25, Bhavna: 25, Chirag: 30, Diya: 20 },
    });
  }
}

async function loadDashboardData() {
  const res = await fetch("data/dashboard_data.json");
  const data = await res.json();
  const m = data.metrics;
  const prep = m.preprocessing;
  const rb = m.rounding_benchmark;

  // Render KPIs
  const kpis = [
    { label: "Validated Records", value: `${prep.cleaned_row_count}`, sub: `${prep.duplicates_removed} duplicates removed` },
    { label: "UPI Transfers Saved", value: `${m.total_raw_transfers} → ${m.total_simplified_transfers}`, sub: "-62.5% via Min-Cash-Flow" },
    { label: "Rounding Bias Std Dev", value: `${rb.fair_std_paise}p`, sub: `vs ${rb.naive_std_paise}p naive (-98.1%)` },
    { label: "Jain's Parity Index", value: `${m.parity_jains_index}`, sub: "1.0 = perfect parity" },
    { label: "Risk Classifier AUC", value: `${m.risk_model_metrics.roc_auc_cv_mean}`, sub: "5-fold CV Logistic Regression" },
    { label: "Anomalies Flagged", value: `${m.total_anomalies_flagged}`, sub: "Isolation Forest + IQR" },
  ];
  document.getElementById("kpiGrid").innerHTML = kpis
    .map(
      (k) => `
    <div class="kpi-card">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-value">${k.value}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>`
    )
    .join("");

  // Group Analytics Table
  document.querySelector("#groupAnalyticsTable tbody").innerHTML = data.groups
    .map(
      (g) => `
    <tr>
      <td><strong>${g.group_id}</strong></td>
      <td>${g.expense_count}</td>
      <td>${g.refund_count}</td>
      <td>${fmtINR(g.net_spend_inr)}</td>
      <td>${fmtINR(g.avg_expense_inr)}</td>
      <td>${g.top_category}</td>
      <td>${fmtINR(g.missed_tx_volume_inr)}</td>
      <td><span class="pill pill-green">${g.raw_transfers} → ${g.simplified_transfers} (-${g.transfer_reduction_pct}%)</span></td>
    </tr>`
    )
    .join("");

  // User Analytics Table
  document.querySelector("#userAnalyticsTable tbody").innerHTML = data.users
    .map((u) => {
      const scoreCls = u.reliability_score >= 85 ? "pill-green" : u.reliability_score >= 65 ? "pill-amber" : "pill-red";
      const netColor = u.net_balance_inr >= 0 ? "var(--green)" : "var(--red)";
      return `
      <tr>
        <td><strong>${u.user}</strong></td>
        <td>${fmtINR(u.total_paid_inr)}</td>
        <td>${fmtINR(u.total_consumed_inr)}</td>
        <td style="color:${netColor};font-weight:700">${u.net_balance_inr >= 0 ? "+" : ""}${fmtINR(u.net_balance_inr)}</td>
        <td>${u.paid_to_consumed_ratio}×</td>
        <td>${(u.on_time_rate * 100).toFixed(1)}%</td>
        <td>${u.missed_count}</td>
        <td><span class="pill ${scoreCls}">${u.reliability_score} (${u.reliability_tier})</span></td>
        <td>${u.persona}</td>
      </tr>`;
    })
    .join("");

  // Anomalies Table
  document.querySelector("#anomaliesTable tbody").innerHTML = data.anomalies
    .map(
      (a) => `
    <tr>
      <td><code>${a.tx_id}</code></td>
      <td>${a.group_id}</td>
      <td>${a.description}</td>
      <td><strong>${fmtINR(a.amount_inr)}</strong></td>
      <td>${a.group_zscore}</td>
      <td>${a.anomaly_score}</td>
    </tr>`
    )
    .join("");

  // Settlements Table
  document.querySelector("#settlementsTable tbody").innerHTML = data.settlements
    .map(
      (s) => `
    <tr>
      <td>${s.group_id}</td>
      <td><strong>${s.from_user}</strong> → <strong>${s.to_user}</strong></td>
      <td><strong>${fmtINR(s.amount_inr)}</strong></td>
      <td><span class="pill ${s.is_overdue_risk ? "pill-red" : "pill-green"}">${s.reliability_note}</span></td>
    </tr>`
    )
    .join("");

  // Charts Gallery
  const chartMeta = [
    { file: "01_spending_by_category_and_group.png", title: "1. Spending by Group & Category", desc: "Rent & Utilities (43.0%) and Accommodation (21.7%) dominate total expense volume across the 4 groups." },
    { file: "02_user_cashflow_and_balances.png", title: "2. User Cashflow Parity & Net Balances", desc: "Compares upfront payments against fair consumed shares, identifying Anchor Payers (Bhavna, Aarav) and net debtors." },
    { file: "03_monthly_spending_trends.png", title: "3. Monthly Expense Trajectories & Anomaly Detection", desc: "Time-series spending spikes (August Goa Trip, October Roadtrip) alongside Isolation Forest + IQR outlier markers." },
    { file: "04_debt_simplification_network.png", title: "4. Graph-Based Debt Simplification (Before vs. After)", desc: "Visualizes elimination of redundant debt cycles in Goa_Trip_2026 (15 pairwise transfers reduced to 5 Min-Cash-Flow transfers)." },
    { file: "05_fairness_and_reliability_dashboard.png", title: "5. Rounding Fairness & Payment Reliability Dashboard", desc: "Demonstrates 98.1% reduction in rounding dispersion via Hamilton tie-breaking and user 0-100 reliability tiers." },
    { file: "06_user_clustering_pca.png", title: "6. K-Means User Personas (PCA Projection)", desc: "Segments users into Anchor Payers, Balanced Settlers, and Late / High-Risk Settlers explaining 84.9% variance in 2 components." },
  ];
  document.getElementById("chartsGrid").innerHTML = chartMeta
    .map(
      (c) => `
    <div class="chart-card">
      <h3>${c.title}</h3>
      <p>${c.desc}</p>
      <img src="charts/${c.file}" alt="${c.title}" loading="lazy" />
    </div>`
    )
    .join("");

  // Prep Audit & ML Box
  document.getElementById("prepAuditList").innerHTML = prep.notes.map((n) => `<li>${n}</li>`).join("");
  const coefs = Object.entries(m.risk_model_metrics.feature_coefficients)
    .map(([k, v]) => `<li><code>${k}</code>: <strong>${v > 0 ? "+" : ""}${v}</strong></li>`)
    .join("");
  document.getElementById("mlBenchmarksBox").innerHTML = `
    <p class="hint" style="margin-bottom:10px;"><strong>Logistic Regression Missed-Payment Classifier (n = ${m.risk_model_metrics.n_samples})</strong></p>
    <ul class="bullet-list">
      <li>5-Fold Stratified CV ROC-AUC: <strong>${m.risk_model_metrics.roc_auc_cv_mean} ± ${m.risk_model_metrics.roc_auc_cv_std}</strong></li>
      <li>Positive Delinquency Rate: <strong>${(m.risk_model_metrics.positive_rate * 100).toFixed(1)}%</strong></li>
      ${coefs}
    </ul>`;
}

// Wire UI Events
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
});

document.getElementById("splitMode").addEventListener("change", (e) => {
  const mode = e.target.value;
  document.querySelectorAll(".param-input").forEach((inp) => {
    inp.disabled = mode === "equal";
  });
  document.getElementById("paramColHeader").textContent =
    mode === "percentage" ? "Share (%)" : mode === "exact" ? "Exact (₹)" : "Weight";
});

document.getElementById("autoBalancePayerBtn").addEventListener("click", () => {
  const amt = Number(document.getElementById("txAmount").value) || 0;
  document.querySelectorAll("#participantsInputBody tr").forEach((tr) => {
    tr.querySelector(".paid-input").value = tr.dataset.user === "Aarav" ? amt.toFixed(2) : "0";
  });
});

document.getElementById("splitForm").addEventListener("submit", (e) => {
  e.preventDefault();
  try {
    const description = document.getElementById("txDesc").value.trim();
    const txType = document.getElementById("txType").value;
    const totalInr = Number(document.getElementById("txAmount").value);
    const splitMode = document.getElementById("splitMode").value;

    const participants = [];
    const paidByInr = {};
    const splitParams = {};

    document.querySelectorAll("#participantsInputBody tr").forEach((tr) => {
      const u = tr.dataset.user;
      const paid = Number(tr.querySelector(".paid-input").value) || 0;
      const param = Number(tr.querySelector(".param-input").value) || 0;
      if (paid > 0) paidByInr[u] = paid;
      if (tr.querySelector(".inc-box").checked) {
        participants.push(u);
        splitParams[u] = param;
      }
    });

    if (!participants.length) throw new Error("Select at least one participant.");
    if (Object.values(paidByInr).reduce((a, b) => a + b, 0) <= 0) {
      paidByInr[participants[0]] = totalInr;
    }

    addTransaction({ description, txType, totalInr, paidByInr, participants, splitMode, splitParams });
  } catch (err) {
    alert(err.message);
  }
});

buildInputRows();
applyPreset("equal_3x");
loadDashboardData();
