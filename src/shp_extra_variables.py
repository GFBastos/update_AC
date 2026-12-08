"""Extra job and person characteristics from the Swiss Household Panel (SHP).

The clean analysis dataset (``shp_analysis_2004_2024.pkl``) only holds the
demographic variables and the satisfaction items. This module reads a second
set of variables (working hours, contract, supervision, income, education,
health, ...) from the raw annual person files and merges them onto the
analysis dataset by person and year.

SHP variable names carry the two-digit survey year (``p14w77`` = hours worked
in 2014), so every variable is described by a pattern with ``{yy}``.
Negative values are SHP missing codes (-1 does not know, -2 no answer,
-3 inapplicable, ...). "Inapplicable" is not random missingness: the contract
question, for example, is not asked to the self-employed, so they get their
own category instead of being dropped.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# New name -> SHP variable pattern in the annual person file.
# Checked wave by wave (2004-2024). Two candidates were left out on purpose:
#   p{yy}w34a (position) changed its categories in 2007 (2004-2006: management /
#             training / no), so it is not comparable over the period;
#   p{yy}w32  (public or private employer) was skipped for a varying share of
#             employees (about 22% in 2004, 4% in 2009, 12% in 2020).
EXTRA_VARS = {
    "employment_type": "p{yy}w29",     # 3 self-employed, 4 partner in relative's firm, 5 employee, ...
    "limited_contract": "p{yy}w36",    # job limited in time: 1 yes, 2 no (not asked to the self-employed)
    "full_time": "p{yy}w39",           # 1 part-time, 2 full-time (100%)
    "hours_week": "p{yy}w77",          # hours actually worked per week
    "commute_min": "p{yy}w84",         # commuting, minutes per day
    "supervises": "p{yy}w87",          # job with supervisory tasks: 1 yes, 2 no
    "unemployment_risk": "p{yy}w101",  # 0 no risk at all ... 10
    "work_stress": "p{yy}w604",        # work conditions: stress, 1 yes, 2 no
    "exhausted": "p{yy}f51",           # too exhausted after work, 0 not at all ... 10
    "health": "p{yy}c01",              # 1 very well ... 5 not well at all
    "education_years": "edyear{yy}",   # years of education (ISCED based)
    "work_income": "i{yy}wyg",         # yearly gross work income (CHF)
}


def person_files(raw_dir: Path) -> dict[int, Path]:
    """Return {survey year: path of the annual person file} for all waves."""
    files = {}
    for path in Path(raw_dir).rglob("shp??_p_user.dta"):
        yy = re.search(r"shp(\d\d)_p_user", path.name).group(1)
        files[1999 if yy == "99" else 2000 + int(yy)] = path
    return dict(sorted(files.items()))


def load_raw_codes(raw_dir: Path, years: list[int]) -> pd.DataFrame:
    """Read the extra variables for the given years, keeping the raw SHP codes.

    Returns one row per person and year with the original numeric codes, so
    that the codes can be checked wave by wave before any recoding.
    """
    files = person_files(raw_dir)
    waves = []
    for year in years:
        yy = str(year)[-2:]
        with pd.io.stata.StataReader(files[year]) as reader:
            available = set(reader.variable_labels())
        columns = {"idpers": "person_id"}
        columns.update({pattern.format(yy=yy): name for name, pattern in EXTRA_VARS.items()
                        if pattern.format(yy=yy) in available})
        wave = (pd.read_stata(files[year], columns=list(columns), convert_categoricals=False)
                  .rename(columns=columns))
        wave["year"] = year
        waves.append(wave)
    raw = pd.concat(waves, ignore_index=True)
    raw["person_id"] = raw["person_id"].astype("int32")
    return raw


def value_labels(raw_dir: Path, year: int) -> dict[str, dict[int, str]]:
    """Return the SHP value labels of the extra variables for one wave."""
    yy = str(year)[-2:]
    with pd.io.stata.StataReader(person_files(raw_dir)[year]) as reader:
        labels = reader.value_labels()  # keyed by the label-set name (upper-case variable name)
    out = {}
    for name, pattern in EXTRA_VARS.items():
        key = pattern.format(yy=yy).upper()
        if key in labels:
            out[name] = {code: text for code, text in sorted(labels[key].items()) if code >= 0}
    return out


def recode(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw SHP codes into analysis variables.

    * the contract question is not asked to the self-employed, so instead of
      losing them (73% of Agriculture) ``contract`` gets its own
      "Self-employed" level next to "Permanent" and "Fixed-term";
    * yes/no items become 0/1 (1 = yes);
    * health is reversed so that higher = better (1 not well at all ... 5 very well);
    * hours and commuting are capped at the 99.5th percentile (a few extreme
      answers such as 887 minutes of commuting per day); "working at home"
      becomes 0 minutes of commuting and "number of hours vary" gets a flag;
    * income <= 0 is set to missing, and income is capped at its 0.5th and
      99.5th percentiles (e.g. 10 CHF or 3 million CHF a year) before the log.
    """
    df = raw[["person_id", "year"]].copy()
    clean = raw.drop(columns=["person_id", "year"]).where(lambda x: x >= 0)

    yes_no = {1: 1.0, 2: 0.0}
    self_employed = raw["employment_type"].isin([3, 4])
    contract = clean["limited_contract"].map({1: "Fixed-term", 2: "Permanent"})
    contract = contract.mask(self_employed, "Self-employed")
    df["contract"] = pd.Categorical(contract, categories=["Permanent", "Fixed-term", "Self-employed"])
    df["full_time"] = clean["full_time"].map({1: 0.0, 2: 1.0})
    df["supervises"] = clean["supervises"].map(yes_no)
    df["work_stress"] = clean["work_stress"].map(yes_no)
    df["unemployment_risk"] = clean["unemployment_risk"]
    df["exhausted"] = clean["exhausted"]
    df["health"] = 6 - clean["health"]
    df["education_years"] = clean["education_years"]

    # Two missing codes carry information and are recoded instead of dropped:
    # commuting -4 = "working at home" (56% of Agriculture) -> 0 minutes;
    # hours -5 = "number of hours vary" -> flag + median hours, so people with
    # irregular schedules stay in the models.
    commute = clean["commute_min"].mask(raw["commute_min"] == -4, 0)
    df["commute_min"] = commute.clip(upper=commute.quantile(0.995))
    hours = clean["hours_week"].clip(upper=clean["hours_week"].quantile(0.995))
    df["hours_irregular"] = (raw["hours_week"] == -5).astype(float)
    df["hours_week"] = hours.mask(raw["hours_week"] == -5, hours.median())

    income = clean["work_income"].where(clean["work_income"] > 0)
    income = income.clip(income.quantile(0.005), income.quantile(0.995))
    df["work_income"] = income
    df["log_income"] = np.log(income)
    return df


def build_extended_dataset(analysis: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Merge the recoded extra variables onto the analysis dataset (1:1 on person, year)."""
    years = sorted(analysis["year"].unique().tolist())
    extra = recode(load_raw_codes(raw_dir, years))
    extended = analysis.merge(extra, on=["person_id", "year"], how="left", validate="1:1")
    assert len(extended) == len(analysis), "merge changed the number of rows"
    return extended
