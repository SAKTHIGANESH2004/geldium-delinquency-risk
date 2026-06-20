# Task 3 — Business Summary Report

**Prepared for:** Head of Collections, Geldium

## Executive Summary

Geldium asked which customers are most likely to fall behind on payments, and what the Collections team should do about it. We analyzed 500 customer accounts to answer this. We found a small set of useful, actionable warning signs — but also found the current dataset is not yet strong enough to support a fully automated risk score. Both findings are reported here honestly.

## Top 3 Risk Factors

1. **High Debt-to-Income Ratio (DTI)** — customers above 43% DTI default at 21.7%, vs. 15.4% for everyone else. The clearest, most actionable signal in the data.
2. **Employment Status** — unemployed customers default at 19.4%, vs. 16.3% (employed/self-employed) and 11.5% (retired).
3. **Recent payment history** — a moderate watch-list signal; multiple missed/late months in the last 6 months warrant review.

**Note:** Credit Score and Credit Utilization did *not* show a reliable link to delinquency in this dataset and should not be over-relied upon by the Collections team.

## SMART Recommendation

> **Launch a proactive outreach program for all customers with Debt-to-Income Ratio above 43%, offering a payment plan review before they miss a payment.**

- **Specific:** Identify and contact customers with DTI > 43%
- **Measurable:** Track delinquency rate of this segment over the next quarter, targeting movement from 21.7% toward the 15.4% baseline
- **Actionable:** Generated directly from existing account data, no new data collection needed
- **Relevant:** Supports Geldium's goal of proactive, targeted Collections outreach
- **Time-bound:** Begin within 30 days; review impact after 90 days

## Ethical & Responsible AI Considerations

**Bias risk #1 — Employment status as a proxy:** Could disproportionately affect regions/groups with structurally higher unemployment. *Mitigation:* review by Location/Age before scaling; combine with DTI rather than using alone.

**Bias risk #2 — Over-reliance on one ratio:** Could miss risk from sudden events or over-target customers with high but well-managed debt. *Mitigation:* use DTI to prioritize human review, not as an automatic flag.

**Explainability:** Recommendations are based on one plain-language metric (DTI), not a complex model score — any Collections agent can explain in one sentence why a customer was contacted.

**Responsible use:** This supports proactive financial counseling, not penalization. A human reviewer should stay in the loop rather than fully automating outreach decisions.

---
*See `src/eda.py` for the segment-level analysis code behind these findings.*
