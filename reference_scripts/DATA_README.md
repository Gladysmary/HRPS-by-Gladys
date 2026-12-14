# Synthetic Nigerian Hospital Revenue Dataset

**Project:** Development of a Hospital Revenue Prediction System using Machine Learning  
**Generator:** `generate_synthetic_data.py` (Python, fixed seed = reproducible)  
**Period:** Jan 2016 – Dec 2025 (120 months) · **Currency:** Naira (₦, nominal)

## Why synthetic data
No public source in Nigeria publishes monthly, department-level hospital revenue. The NBS IGR reports cover state *tax* revenue, and FG budget documents cover hospital *spending* allocations. This dataset is generated from documented assumptions anchored on public Nigerian figures, so the system can be built and tested now. Real hospital data can then be uploaded through the retraining pipeline (layer 3).

## Files
| File | Rows | Description |
|---|---|---|
| `hospital_revenue_clean.csv` | 8,640 | Full detail: month × hospital × department × payer type |
| `hospital_revenue_raw.csv` | 8,655 | Same data with planted problems: ~1% missing values, 15 duplicate rows, 6 data-entry outliers. Use it to demonstrate the cleaning step. |
| `department_monthly.csv` | 2,880 | Monthly revenue per department per hospital |
| `hospital_monthly_total.csv` | 360 | Monthly total revenue per hospital |
| `sanity_check.png` | – | Visual check of trends, seasonality and shocks |
| `nigeria_inflation_monthly.csv`, `nigeria_inflation_annual.csv`, `nigeria_oop_share_annual.csv`, `cleaning_log.txt` | – | Cleaned real Nigerian data (see "Cleaning the external data") |

## Data dictionary
| Column | Meaning |
|---|---|
| `date`, `year`, `month`, `quarter` | Period (first day of the month) |
| `hospital_id`, `hospital_type` | TH01 = Teaching, FMC01 = Federal Medical Centre, PVT01 = Private |
| `department` | Pharmacy, Laboratory, Surgery/Theatre, Inpatient/Wards, Maternity/O&G, Outpatient/Consult, Radiology/Imaging, Emergency (A&E) |
| `payer_type` | Out-of-pocket, NHIA/HMO, Retainership/Other |
| `patient_volume` | Number of patient-services in the month |
| `avg_tariff_ngn` | Average price per service (₦) |
| `revenue_ngn` | Revenue (₦) = volume × tariff × payer share (NHIA/HMO paid at 85%) |
| `inflation_rate_pct` | Official NBS headline inflation for that month, year-on-year (input feature for models) |

## Generation logic
**Revenue = Volume × Price**
- **Volume** = base × yearly growth × seasonality × shocks × random noise (~6%)
- **Price** = base tariff × tariff index. Tariffs are reviewed every January and pass through 70–95% of the previous year's inflation, which is why revenue steps up each January.

## Assumptions and their basis (for Chapter 3)
| Assumption | Value | Basis / source to cite |
|---|---|---|
| Hospital scale (teaching) | ~₦45m/month in 2016 → ~₦137m/month in 2024 | OOUTH reported ~₦1.6bn IGR for Jan–Oct 2024 (Nairametrics, Dec 2024) |
| FMC and private scale | ~40% and ~15% of teaching hospital | Relative size from FG budget allocations (2013 FMoH budget) — **assumption** |
| Payer mix | Out-of-pocket share = **real national value each year** (WHO GHED via World Bank, 2016–2023; 2023 value carried to 2025) + hospital offset (Teaching −1.5, FMC 0, Private −9 points); the remainder is split between NHIA/HMO and retainership | Offsets and split are **assumptions** |
| NHIA/HMO discount | Paid at 85% of tariff | **Assumption** — capitation and fee-for-service tariffs sit below cash prices |
| Department shares | Pharmacy 27%, Lab 15%, Surgery 14% … | **Assumption** — revise if a hospital shares a breakdown |
| Malaria season | Volume peak Jun–Sep (OPD, lab, pharmacy, wards) | Rainy-season malaria transmission (NMEP / WHO World Malaria Report) |
| Holiday dip | December and January lower, elective surgery −20% in Dec | **Assumption** — festive-season travel |
| Harmattan | Small respiratory bump Nov–Feb | **Assumption** |
| COVID-19 | −40% Apr–May 2020, −18% Jun–Aug 2020 | Lockdown period (NCDC / federal directives) |
| Resident doctors' strike | −30% Aug–Oct 2021, public hospitals only | NARD strike, 2021 (news reports) — verify dates |
| Fuel subsidy removal / FX | −8% Jun–Sep 2023 | Subsidy removal and Naira unification, June 2023 |
| Inflation | **Real NBS monthly headline inflation**, Jan 2016 – Dec 2025 (complete) | NBS CPI workbooks (Nov 2024, Dec 2024, Mar/Apr/Jun 2025, Dec 2025). 2025 rates are NBS's revised figures from the Dec 2025 report. |

## Limitations (state these honestly)
- The data is synthetic. It reflects assumed patterns, not observed hospital behaviour, so model accuracy on it is not proof of accuracy on real hospitals.
- Models are therefore also validated on **real foreign data** (California hospital quarterly financials), and the system supports retraining on real Nigerian data.
- Department shares, discounts and holiday effects are assumptions. They should be confirmed with a hospital finance officer if possible.

## Cleaning the external data (`clean_external_data.py`)
Raw inputs go in `raw_external/`. Every action is written to `data/cleaning_log.txt`.

**NBS CPI workbooks (6 files → 1 monthly series)**
1. **Selected the right table:** Table1 (composite, all-items index, year-on-year % change). The other tables are urban, rural and sub-indices.
2. **Removed header and note rows** (titles, weights row, blank rows).
3. **Rebuilt the year column.** The year is printed only on January rows. NBS also left it off the **January 2024** row, so a simple fill-down labelled all of 2024 as 2023. The year was instead rebuilt from the month sequence (a new year starts when the month goes back to January) and checked against every printed year.
4. **Standardised month labels.** Months appeared as "January", "Feb", "June", and once as an Excel date (2025-01-12, which actually means January 2025). All were converted to numbers 1–12.
5. **Removed overlapping rows and applied official revisions.** The files overlap: Nov-2024 repeats Dec-2024, the Mar/Apr/Jun-2025 files repeat each other, and the Dec-2025 file covers all of 2024–2025. Where months overlapped, the latest release was kept. A check found 8 months whose values changed between releases. The Dec-2025 report explains why: NBS re-referenced the CPI to the average of 2024 = 100 instead of Dec 2024 = 100, following IMF CPI Manual §9.125, and officially revised the Jan–Nov 2025 year-on-year rates. For example, Jan 2025 went from 24.48% to 27.61%. The revised rates are used.
6. **Handled the CPI rebasing.** In January 2025 NBS changed the base from Nov 2009 = 100 to 2024 = 100, so index levels from the two bases can't be joined. The cleaned series uses the **year-on-year inflation rate**, which NBS publishes on both bases. Month-on-month change for Jan 2025 is distorted by the rebasing and is not used.
7. **Filtered** to Jan 2016 onward and **checked for gaps.** All 120 months are present; nothing is imputed. (Before the Dec-2025 file was added, Jul–Dec 2025 were missing; the script carries the last value forward and flags it `imputed` if a gap ever appears.)
8. **Validated** against figures NBS published in its press releases (e.g. Oct 2024 = 33.88%, Feb 2024 = 31.70%).
9. **Aggregated** to annual averages (mean of the 12 monthly rates) for the tariff calculation.

**World Bank out-of-pocket file (266 countries → Nigeria series)**
1. Skipped the 4 metadata lines at the top of the CSV and ignored the two metadata files.
2. Kept Nigeria only (country code NGA).
3. Reshaped the data from one column per year to one row per year.
4. Dropped empty years. Data exists for 2000–2023.
5. Carried the 2023 value (71.90%) forward to 2024–2025 and flagged it `imputed`.

| Output | Content |
|---|---|
| `nigeria_inflation_monthly.csv` | date, year, month, inflation_yoy_pct, cpi_index, base, imputed |
| `nigeria_inflation_annual.csv` | year, inflation_avg_pct, months_imputed |
| `nigeria_oop_share_annual.csv` | year, oop_share_pct, imputed |
| `cleaning_log.txt` | Every cleaning action and its effect |

**Run order:** `python clean_external_data.py`, then `python generate_synthetic_data.py`.

## How to change it
Edit the `CONFIG` section at the top of the script (inflation, hospitals, departments, payer mix, shocks), then run:
```
pip install numpy pandas
python generate_synthetic_data.py
```
