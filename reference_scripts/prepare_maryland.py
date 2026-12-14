"""
Extract one Maryland hospital (real data) in the SAME upload format the system
uses, so it can be run through the same cleaning + forecasting pipeline.

Source: Ahmadi, F. (2026). Maryland Hospital Global Budget Revenue Dataset,
v0.1.2, Towson University, CC BY 4.0, doi:10.5281/zenodo.22947753.

Rate centers (HSCRC cost centers) are grouped into the same eight departments
used for the Nigerian synthetic data, plus "Other Services".
Output: data/processed/maryland_H09_upload.csv  (date, department, revenue)
Revenue is in US dollars. Negative rows (late adjustments) are kept, exactly
as published, so the cleaning step has to deal with them.
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
HOSP = 9  # largest hospital by total revenue in the dataset (anonymised as MD-H09)

d = pd.read_csv(os.path.join(RAW, "revenue_volume_monthly.csv.gz"), parse_dates=["report_date"])
ref = pd.read_csv(os.path.join(RAW, "rate_center_reference.csv"))
cat = dict(zip(ref.rate_center, ref.category))
name = dict(zip(ref.rate_center, ref.center_name))

CODE_MAP = {
    "Pharmacy": ["CDS"],
    "Laboratory": ["LAB", "EKG", "EEG", "BB", "BLD"],
    "Surgery/Theatre": ["OR", "ORC", "ANS", "AMS", "LIT", "IRC", "SDS"],
    "Maternity/O&G": ["DEL", "OBS", "NUR", "NEO", "PRE"],
    "Radiology/Imaging": ["RAD", "CAT", "MRI", "NUC", "RAT", "ULT", "PET"],
    "Emergency (A&E)": ["EMG", "FSE", "AMR", "OBV"],
}


def department(rc):
    base = rc.split("-")[0]
    for dept, codes in CODE_MAP.items():
        if base in codes:
            return dept
    c = cat.get(rc, cat.get(base))
    if c == "Daily service":
        return "Inpatient/Wards"
    if c == "Ambulatory":
        return "Outpatient/Consult"
    return "Other Services"


h = d[d.hosp_num == HOSP].copy()
h["department"] = h.rate_center.map(department)
mapping = (h.groupby(["rate_center", "department"]).revenue.sum().reset_index()
           .assign(center_name=lambda x: x.rate_center.map(name)))
up = (h.groupby(["report_date", "department"]).revenue.sum().reset_index()
        .rename(columns={"report_date": "date"}))
up["date"] = up.date.dt.strftime("%Y-%m-%d")
up["hospital_id"] = "MD-H09"
up.to_csv(os.path.join(ROOT, "data", "processed", "maryland_H09_upload.csv"), index=False)
mapping.to_csv(os.path.join(ROOT, "data", "processed", "maryland_H09_rate_center_mapping.csv"), index=False)
print("rows:", len(up), "| months:", up.date.nunique(), "| negative raw rows:", int((h.revenue < 0).sum()))
print(up.groupby("department").revenue.sum().div(1e6).round(1).sort_values(ascending=False))
