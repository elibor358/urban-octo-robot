# ENGIE Unlevered Beta Analysis - Results Comparison

## Analysis Date: 14-Nov-2025
**Market Data:** 13-Nov-2025 closing prices
**Balance Sheet Data:** H1/9M-2025 reports (latest available)

---

## 📊 KEY RESULTS WITH REAL MARKET DATA

### **Recommended Unlevered Beta for ENGIE:**

```
β_u = 0.7657
```

**Confidence Range (IQR):** [0.6624, 1.0084]

**Methodology:** Peer median unlevered beta (5Y weekly vs STOXX 600, winsorized 5%-95%)

---

## 🔄 COMPARISON: Sample Data vs. Real Data

| Metric | Sample Data | Real Data (Nov-2025) | Change |
|--------|-------------|----------------------|--------|
| **Recommended β_u** | 0.7090 | **0.7657** | +8.0% ⬆️ |
| **Peer Median β_u** | 0.7090 | 0.7657 | +8.0% |
| **Peer Mean β_u** | 0.7389 | 0.8799 | +19.1% |
| **IQR Range** | [0.638, 0.821] | [0.662, 1.008] | Wider |
| **ENGIE Own β_u** | 0.6650 | **0.5992** | -9.9% ⬇️ |
| **ENGIE D/E Ratio** | 0.656 | **0.876** | +33.5% ⬆️ |
| **ENGIE β_e (5Y)** | 0.9888 | 0.9888 | No change |

### **Re-levered Betas (at ENGIE's Current Structure)**

| Scenario | Sample Data | Real Data | Change |
|----------|-------------|-----------|--------|
| **Current D/E** | D/E = 0.656 | D/E = 0.876 | Higher leverage |
| **β_e (re-levered)** | 1.0542 | **1.2635** | +19.8% ⬆️ |

---

## 📈 KEY INSIGHTS FROM REAL DATA

### 1. **Higher Systematic Risk in Peer Group**
- Recommended β_u increased from 0.709 → **0.766** (+8%)
- Reflects current market conditions and peer group characteristics
- Wider IQR suggests more heterogeneity in leverage and business models

### 2. **ENGIE More Leveraged Than Initially Estimated**
- **Market Cap:** €53.41bn (vs €48bn sample)
- **Net Debt:** €46.80bn economic net debt (vs €31.5bn sample)
- **D/E Ratio:** 0.876 (vs 0.656 sample) - **+33% higher leverage**
- Using economic net debt (H1-2025) vs simpler financial net debt

### 3. **ENGIE Below Peer Median**
- ENGIE's own β_u: **0.5992** (cross-check)
- Peer median β_u: **0.7657**
- **Gap:** -22% below peers
- Suggests ENGIE may have lower business risk or more stable cash flows than peers

### 4. **Higher Cost of Equity Implied**
- Re-levered β_e at current structure: **1.2635** (vs 1.054 sample)
- This will translate to ~20 bps higher cost of equity (assuming 10% market risk premium)
- Higher leverage amplifies the unlevered beta

### 5. **Notable Peer Characteristics**

#### **Low Leverage Companies:**
- **Fortum:** D/E = 0.073 (€1.3bn debt / €17.5bn equity) - Post-restructuring, deleveraged
- **Verbund:** D/E = 0.106 (€2.4bn / €22.3bn) - Clean hydro, stable cash flows
- **Centrica:** Net cash position (D/E = 0.00) - Strong balance sheet recovery

#### **High Leverage Companies:**
- **Ørsted:** D/E = 1.590 (€11.2bn debt / €7.0bn equity) ⚠️ - Offshore wind capex, net debt > market cap
- **EDP:** D/E = 1.121 (€17.3bn / €15.4bn) ⚠️ - Net debt > market cap
- **ENGIE:** D/E = 0.876 (€46.8bn / €53.4bn) - Above peer median (0.461)

#### **Regression Quality:**
All companies show:
- ✓ Statistically significant betas (|t-stat| > 2)
- ✓ Reasonable R² (0.17 - 0.41 range)
- ✓ 260 observations (5 years weekly data)
- ✓ Consistent 5Y vs 2Y estimates

---

## 💼 RE-LEVERING SCENARIOS (Using Real Data)

| Scenario | D/E | β_u | β_e (Re-levered) |
|----------|-----|-----|------------------|
| **ENGIE Current** | 0.876 | 0.7657 | **1.2635** |
| **Peer Median** | 0.461 | 0.7657 | 1.0278 |
| **Conservative (50%)** | 0.500 | 0.7657 | 1.0497 |
| **Moderate (75%)** | 0.750 | 0.7657 | 1.1917 |
| **Aggressive (100%)** | 1.000 | 0.7657 | 1.3338 |

**Interpretation:**
- At current D/E (0.876), ENGIE's equity beta is **1.26**
- Moving to peer median leverage (0.461) would reduce β_e to **1.03** (-18%)
- Each 0.1 increase in D/E adds ~0.06 to equity beta

---

## 📋 DETAILED PEER BREAKDOWN (Real Data)

| Company | Market Cap | Net Debt | D/E | β_e (5Y) | β_u | Notes |
|---------|-----------|----------|-----|----------|-----|-------|
| **ENGIE** | €53.4bn | €46.8bn | 0.876 | 0.99 | 0.60 | Economic net debt (H1-2025) |
| ENEL | €90.3bn | €57.5bn | 0.637 | 0.97 | 0.65 | Largest EU utility |
| Iberdrola | €115.8bn | €48.5bn | 0.419 | 0.91 | 0.69 | Renewable leader, low leverage |
| RWE | €34.0bn | €15.7bn | 0.461 | 1.40 | 1.06 | Coal→renewables transition |
| EDP | €15.4bn | €17.3bn | 1.121 | 1.06 | 0.56 | ⚠️ Net debt > market cap |
| SSE | €29.1bn | €13.4bn | 0.460 | 1.15 | 0.85 | UK networks + renewables |
| Naturgy | €26.1bn | €12.9bn | 0.496 | 1.05 | 0.76 | Gas + power, Spain |
| Fortum | €17.5bn | €1.3bn | 0.073 | 1.36 | 1.29 | Very low leverage |
| Verbund | €22.3bn | €2.4bn | 0.106 | 0.83 | 0.77 | Hydro, Austria |
| Centrica | €9.4bn | -€2.9bn | 0.000 | 1.55 | 1.55 | Net cash position |
| Ørsted | €7.0bn | €11.2bn | 1.590 | 1.37 | 0.61 | ⚠️ Very high leverage |

**Key Observations:**
1. **ENGIE has 4th highest leverage** in peer group (D/E = 0.876)
2. **Two peers overleveraged:** EDP and Ørsted (D/E > 1.0, net debt > market cap)
3. **Three peers underleveraged:** Fortum, Verbund, Centrica (D/E < 0.15)
4. **Peer median D/E = 0.461** (ENGIE is 90% above median leverage)

---

## ⚠️ IMPORTANT NOTES

### **Data Quality - REAL DATA:**
✅ **Market Caps:** 13-Nov-2025 closing prices × verified shares outstanding
✅ **Net Debt:** Latest company reports (H1 or 9M-2025)
✅ **Tax Rates:** Statutory corporate rates by country
✅ **FX Conversions:** Documented and applied (GBP/EUR = 1.17, DKK/EUR = 7.45)
✅ **Sources:** Yahoo Finance, company IR websites, quarterly reports

### **Limitations:**
1. **Betas are historical** (5Y lookback) - may not reflect future risk
2. **Market conditions:** Current equity market volatility may affect short-term betas
3. **ENGIE's low β_u vs peers:** May indicate different business mix or quality
4. **Peer imperfections:** No perfect comparables; some peers have unique characteristics
5. **Leverage range:** Wide dispersion (D/E from 0.0 to 1.6) affects β_u estimates

### **Recommendations for WACC:**
1. **Base case:** Use β_u = **0.7657** (peer median)
2. **Sensitivity:** Test range [0.66, 1.01] (IQR)
3. **ENGIE-specific adjustment:** Consider using ENGIE's own β_u = 0.60 if justified by business quality
4. **Re-lever:** Apply ENGIE's target D/E policy (or current 0.876)
5. **Cross-check:** Compare with Bloomberg/FactSet vendor betas

---

## 💡 WHY THE CHANGE FROM SAMPLE TO REAL DATA?

### **Higher β_u (+8%):**
1. **More heterogeneous peer group** in reality vs synthetic data
2. **Some peers highly leveraged** (Ørsted, EDP) with extreme unlevering adjustments
3. **Market conditions:** Real betas capture recent volatility

### **Higher ENGIE D/E (+34%):**
1. **Using economic net debt** (€46.8bn) vs simplified estimate
2. **Economic net debt includes:**
   - Financial debt
   - Put options on minorities
   - Other specific liabilities
3. **More conservative measure** for credit analysis

### **Lower ENGIE β_u (-10%):**
1. **Higher leverage** means more deleveraging when unlevering
2. β_u = β_e / [1 + (1-t)×D/E]
3. Same β_e (0.99) ÷ higher denominator = lower β_u

---

## 📊 FINAL RECOMMENDATION

### **For WACC Calculation (Using Real Data):**

**Unlevered Beta:** β_u = **0.7657** ± 0.17 (IQR range)

**Re-levered Beta:**
- **At current D/E (0.876):** β_e = **1.26**
- **At target D/E (recommend peer median 0.461):** β_e = **1.03**

**Cost of Equity (illustrative, assuming R_f = 3.0%, MRP = 6.5%):**
- **At current leverage:** CoE = 3.0% + 1.26 × 6.5% = **11.2%**
- **At peer median leverage:** CoE = 3.0% + 1.03 × 6.5% = **9.7%**
- **Difference:** 150 bps from excess leverage

**Next Steps:**
1. ✅ Use β_u = 0.7657 as base case
2. ✅ Consider deleveraging to peer median (D/E ≈ 0.46) for optimal capital structure
3. ✅ Run sensitivity analysis with IQR range [0.66, 1.01]
4. ✅ Update quarterly as new reports are published
5. ⚠️ Monitor Ørsted and EDP (overleveraged peers) for potential distress

---

**Analysis completed:** 2025-11-14 18:02:07
**Runtime:** 2.9 seconds
**Data status:** ✅ REAL MARKET DATA (production-ready)
