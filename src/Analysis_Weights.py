#!/usr/bin/env python
# coding: utf-8

# # Variable weights: what explains job satisfaction?
# 
# **Data Science Methods for Management, Groupe AC.** Analysis notebook, run after the data preparation notebook (`Group Project Data Science  (1).ipynb`).
# 
# This notebook measures how much each variable *weighs* in explaining overall job satisfaction (0–10). It answers the feedback on the project update: the earlier plan regressed satisfaction on occupation, age, sex and region only, which explains very little of the variation, and the feedback suggested using more variables from the household panel. Here, job characteristics from the Swiss Household Panel (SHP) are added, and the explained variance is split between the variables with a **dominance analysis**.
# 
# **Contents**
# 
# 1. Extra variables from the SHP
# 2. Model and samples
# 3. Regression with standard errors clustered by person
# 4. Variable weights (dominance analysis)
# 5. Weights of the satisfaction facets (income, conditions, atmosphere, interest, ...)
# 6. Model checks (residuals, multicollinearity, ordered logit)
# 7. Summary and limitations
# 
# **Key results**
# 
# - Demographics, occupation and survey year together explain only **3.3%** of the variation in job satisfaction (R² = 0.033). Adding the objective job characteristics (contract, hours, income, education, ...) raises this only to **4.3%**; adding the subjective working conditions and health raises it to **15.3%**.
# - **Variable weights** (share of the explained variance, one observation per person, R² = 0.152):
#   - **Subjective working conditions and health: 68%.** Perceived unemployment risk 27%, exhaustion after work 19%, work stress 11%, self-rated health 11%.
#   - **Demographics: 16%.** Almost all of it from age (13%); region 2%, sex 1%.
#   - **Objective job characteristics: 8%.** Mainly contract type (4%, driven by the self-employed). Income, weekly hours and education each weigh 0.4% or less.
#   - **Survey year: 5%. Occupation: 3%.**
# - **Satisfaction facets** (R² = 0.58): interest in tasks weighs most (49%), then working conditions (26%), work atmosphere (15%) and income (10%).
# - The weights are stable: same ranking on the full panel (rank correlation 0.97) and without the income variable. An ordered logit gives the same signs for all non-negligible effects.

# In[1]:


import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)

# Project modules (src/): extraction of the extra SHP variables and the dominance analysis
sys.path.insert(0, str(Path("..", "src").resolve()))
import shp_extra_variables as sx
import variable_weights as vw

RAW_DIR = Path("../data/raw/swissubase_932_12_0/Data_STATA/Data_STATA/SHP-Data-W1-W26-STATA")
PROCESSED = Path("../data/processed")
IMAGES = Path("images")

# Same colourblind-safe style as the EDA figures
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK_2, GRID, SHADE = '#0b0b0b', '#52514e', '#e4e3df', '#f0efec'
plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 200, 'font.size': 10, 'text.color': INK,
    'axes.edgecolor': INK_2, 'axes.labelcolor': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
})
pd.set_option("display.width", 140)
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| statsmodels", sm.__version__)


# ## Extra variables from the SHP
# 
# The clean analysis dataset only contains demographic variables and the satisfaction items. The function `build_extended_dataset` (in `src/shp_extra_variables.py`) reads twelve additional variables from the raw annual person files for 2004–2024, recodes the SHP missing codes and merges them onto the analysis dataset by person and year (one-to-one merge, the number of rows is checked).
# 
# Before recoding, the value labels of every variable were compared across all 21 waves:
# 
# - Two candidate variables were **left out** because they are not comparable over the period: the *position* question (management / supervision / production) changed its categories in 2007, and the *public or private employer* question was skipped for a share of employees that varies strongly between years (about 22% in 2004, 4% in 2009, 12% in 2020).
# - **"Inapplicable" is not random missingness.** The contract question is not asked to the self-employed, who represent 73% of Agriculture. Dropping them would remove most of the most satisfied occupational group, so the contract variable gets its own *Self-employed* category next to *Permanent* and *Fixed-term*.
# - Two missing codes carry information and are recoded: commuting time "working at home" becomes 0 minutes (56% of agricultural workers), and working hours "number of hours vary" keeps the median value plus an indicator `hours_irregular`.
# - Hours and commuting time are capped at their 99.5th percentile (for example, one answer reports 887 minutes of commuting per day), income at its 0.5th and 99.5th percentiles. Income is used on a log scale.

# In[2]:


analysis = pd.read_pickle(PROCESSED / "shp_analysis_2004_2024.pkl")
extended = sx.build_extended_dataset(analysis, RAW_DIR)
extended.to_pickle(PROCESSED / "shp_analysis_extended_2004_2024.pkl")
print(f"Extended dataset: {extended.shape[0]:,} rows, {extended.shape[1]} columns "
      f"(analysis dataset: {analysis.shape[0]:,} rows)")


# In[3]:


DESCRIPTION = {
    'contract': 'Contract: permanent, fixed-term or self-employed',
    'supervises': 'Job with supervisory tasks (1 = yes)',
    'hours_week': 'Hours worked per week',
    'hours_irregular': 'Number of hours varies (1 = yes)',
    'commute_min': 'Commuting time, minutes per day (0 = works at home)',
    'log_income': 'Yearly gross work income (log CHF)',
    'education_years': 'Years of education',
    'work_stress': 'Work conditions: stress (1 = yes)',
    'exhausted': 'Too exhausted after work to do other things (0-10)',
    'unemployment_risk': 'Perceived risk of unemployment in the next 12 months (0-10)',
    'health': 'Self-rated health (1 = not well at all, 5 = very well)',
    'full_time': 'Works full time (1 = yes), not used in the model (redundant with hours)',
}
rows = []
for var, text in DESCRIPTION.items():
    col = extended[var]
    summary = (col.value_counts(normalize=True).mul(100).round(1).to_dict()
               if isinstance(col.dtype, pd.CategoricalDtype) else round(col.mean(), 2))
    rows.append({'Variable': var, 'Description': text, 'Mean or shares (%)': summary,
                 'Missing (%)': round(col.isna().mean() * 100, 1)})
pd.DataFrame(rows).set_index('Variable')


# ## Model and samples
# 
# Job satisfaction is modelled with **16 variables in five blocks**. Categorical variables are dummy coded against a reference category: the largest occupational group (Professionals), the age group 35–44, men, Zurich, permanent contracts and the year 2004.
# 
# | Block | Variables |
# |:---|:---|
# | Demographics | age group, sex, region |
# | Occupation | ISCO-08 major group (Armed Forces included) |
# | Objective job characteristics | contract, supervisory tasks, weekly hours (+ irregular-hours flag), commuting time, log income, years of education |
# | Subjective working conditions and health | work stress, exhaustion after work, perceived unemployment risk, self-rated health |
# | Survey year | one dummy per year (captures the general trend and the entry of new samples in 2014 and 2020) |
# 
# The subjective variables are kept in a separate block from the objective job characteristics: they are themselves answers about how the job is experienced, so their link with satisfaction is partly mechanical, and the two blocks are reported separately.
# 
# **Armed Forces** (109 observations) were excluded from the group comparisons in the EDA only because the group is too small for a reliable mean; in a regression they can stay, with a wide confidence interval. The single respondent with sex "other" is excluded.
# 
# **Samples.** Every model is fitted on complete cases (all 16 variables observed), so that all models are compared on the same respondents:
# 
# - **One observation per person** (from the data preparation notebook): the main sample for the dominance analysis, since repeated answers of the same person are not independent.
# - **Full panel** (all person-years): used for the regression, with standard errors **clustered by person**, and as a check of the weights.

# In[4]:


BLOCKS = {
    'Demographics': ['age_group', 'sex_name', 'region_name'],
    'Occupation': ['occupation_name'],
    'Objective job characteristics': ['contract', 'supervises', 'hours_week', 'hours_irregular',
                                      'commute_min', 'log_income', 'education_years'],
    'Subjective conditions and health': ['work_stress', 'exhausted', 'unemployment_risk', 'health'],
    'Survey year': ['year_cat'],
}
VARIABLES = [v for block in BLOCKS.values() for v in block]
BLOCK_OF = {v: block for block, block_vars in BLOCKS.items() for v in block_vars}
REFERENCES = {'age_group': '35-44', 'sex_name': 'Man', 'region_name': 'Zurich',
              'occupation_name': 'Professionals', 'contract': 'Permanent', 'year_cat': '2004'}
LABEL = {
    'age_group': 'Age group', 'sex_name': 'Sex', 'region_name': 'Region', 'occupation_name': 'Occupation',
    'contract': 'Contract type', 'supervises': 'Supervisory tasks', 'hours_week': 'Hours per week',
    'hours_irregular': 'Irregular hours', 'commute_min': 'Commuting time', 'log_income': 'Income (log)',
    'education_years': 'Years of education', 'work_stress': 'Work stress', 'exhausted': 'Exhaustion after work',
    'unemployment_risk': 'Perceived unemployment risk', 'health': 'Self-rated health', 'year_cat': 'Survey year',
}

data = extended.loc[extended['sex_name'] != 'Other'].copy()
data['sex_name'] = data['sex_name'].cat.remove_unused_categories()
data['year_cat'] = data['year'].astype(str)
complete = data[VARIABLES + ['job_satisfaction']].notna().all(axis=1)

panel = data.loc[complete].copy()
one_ids = pd.read_csv(PROCESSED / "shp_one_per_person_2004_2024.csv", usecols=['person_id', 'year'])
one = panel.merge(one_ids, on=['person_id', 'year'], validate='1:1')

pd.DataFrame({
    'Observations': [len(data), len(panel), len(one)],
    'Persons': [data['person_id'].nunique(), panel['person_id'].nunique(), one['person_id'].nunique()],
    'Mean job satisfaction': [data['job_satisfaction'].mean(), panel['job_satisfaction'].mean(),
                              one['job_satisfaction'].mean()],
}, index=['Analysis sample', 'Full panel, complete cases', 'One per person, complete cases']).round(2)


# In[5]:


# Who is lost by the complete-case restriction?
kept = (data.assign(kept=complete)
            .groupby('occupation_name', observed=True)['kept'].mean().mul(100).round(1))
print(f"Complete cases: {complete.mean():.1%} of the analysis sample.")
print(f"Mean satisfaction: {data.loc[complete, 'job_satisfaction'].mean():.2f} (kept) vs "
      f"{data.loc[~complete, 'job_satisfaction'].mean():.2f} (dropped)")
print("\nShare of observations kept, by occupation (%):")
print(kept.sort_values().to_string())
print("\nMissing values responsible for the drop (% of the analysis sample):")
print(data[VARIABLES].isna().mean().mul(100).round(1).loc[lambda s: s > 0].sort_values(ascending=False).to_string())


# **Complete cases.** 83% of the observations have all 15 variables. Most of the loss comes from income (8.8% missing), which is missing much more often for self-employed workers (about 18%); this is why Agriculture keeps only 65% of its observations, against 81–86% for most groups. The dropped observations are slightly more satisfied on average (8.08 vs 7.91), mainly because they include far more self-employed workers (28% against 8%), who are more satisfied; within employees and within the self-employed, kept and dropped observations differ by less than 0.15 points. The weights are therefore re-estimated without income below, on a larger sample.

# ## Regression with standard errors clustered by person
# 
# The regression is fitted on the full panel. Because the same person answers in several waves, the standard errors are **clustered by person** (the cluster vector is taken from the same complete-case rows as the model). The first model reproduces the earlier plan (demographics and occupation only); the second adds the job characteristics.

# In[6]:


def fit_clustered(df, variables):
    X, _ = vw.design_matrix(df, variables, REFERENCES)
    return sm.OLS(df['job_satisfaction'], sm.add_constant(X)).fit(
        cov_type='cluster', cov_kwds={'groups': df['person_id']})

base_vars = BLOCKS['Demographics'] + BLOCKS['Occupation'] + BLOCKS['Survey year']
base_model = fit_clustered(panel, base_vars)
full_model = fit_clustered(panel, VARIABLES)
print(f"R² demographics + occupation + year: {base_model.rsquared:.3f}")
print(f"R² full model:                       {full_model.rsquared:.3f}")
print(f"Observations: {int(full_model.nobs):,} | persons (clusters): {panel['person_id'].nunique():,}")


# **Nested models.** To see which group of variables changes which result, the model is built up in three steps on the same complete-case sample. The table shows the R² and the coefficients discussed below at each step (* = p < 0.05, standard errors clustered by person).

# In[7]:


NESTED = {
    '1. Demographics + occupation + year': base_vars,
    '2. + objective job characteristics': base_vars + BLOCKS['Objective job characteristics'],
    '3. + subjective conditions and health': VARIABLES,
}
TERMS = ['sex_name: Woman', 'region_name: Lake Geneva', 'occupation_name: Agriculture',
         'occupation_name: Clerical support', 'contract: Fixed-term', 'contract: Self-employed']
rows = {}
for name, variables in NESTED.items():
    model = fit_clustered(panel, variables)
    row = {'R²': f"{model.rsquared:.3f}"}
    for term in TERMS:
        row[term] = (f"{model.params[term]:+.2f}{'*' if model.pvalues[term] < 0.05 else ''}"
                     if term in model.params else '')
    rows[name] = row
pd.DataFrame(rows).T


# **What the nested models show.**
# 
# - **Objective job characteristics** add only one point of R² (0.033 to 0.043). They explain why **Agriculture** looked the most satisfied: its advantage over Professionals (+0.25) disappears once contract type is added, because the self-employed are 0.42 points more satisfied.
# - **Subjective conditions and health** add 11 points of R² (to 0.153) and change three results.
#   - **Lake Geneva:** its lower satisfaction (−0.13) disappears only at this step. Workers there report more stress (52% against 32% in Zurich) and a slightly higher perceived unemployment risk.
#   - **Women and men:** the gap widens from +0.14 to +0.22. Women report slightly more exhaustion and slightly worse health, so at equal levels of these, their satisfaction is higher still.
#   - **Fixed-term contracts:** their effect becomes positive (+0.02, not significant, to +0.22). At an equal perceived risk of losing the job, fixed-term workers are not less satisfied.
# - **Clerical support** stays about 0.25 points below Professionals at every step.

# In[8]:


ci = full_model.conf_int()
coefficients = pd.DataFrame({
    'Coefficient': full_model.params, 'CI low': ci[0], 'CI high': ci[1], 'p-value': full_model.pvalues,
}).drop(index='const')
coefficients = coefficients.loc[~coefficients.index.str.startswith('year_cat')]
coefficients.round(3)


# **Reading the coefficients.** Each coefficient is the difference in job satisfaction (0–10 points) compared with the reference category, holding all other variables constant (for numeric variables: per unit).
# 
# - **Demographics.** The age gradient remains after controlling for the job: compared with 35–44, satisfaction is 0.24 points lower under 25 and 0.57 points higher at 65+. The gap between women and men **grows** from 0.08 points (raw, EDA) to 0.22 points: at equal levels of exhaustion and health, women report clearly higher satisfaction than men (see the nested models above). The lower satisfaction in the Lake Geneva region seen in the EDA disappears (−0.04, not significant) once stress and the other subjective conditions are held constant: workers there report much more work stress.
# - **Occupation.** Clerical support remains the least satisfied group (−0.28 compared with Professionals). Agriculture, the most satisfied group in the EDA, is no longer above Professionals (−0.11, not significant) once self-employment is held constant. The self-employed are 0.36 points more satisfied than employees with a permanent contract. This supports the autonomy explanation suggested in the EDA: the high satisfaction of agricultural workers mostly reflects that 73% of them are self-employed.
# - **Objective job characteristics.** Supervisory tasks are associated with +0.15 points. Fixed-term contracts show slightly *higher* satisfaction (+0.22) once the subjective conditions, including perceived unemployment risk, are held constant: job insecurity seems to matter through how it is perceived, not through the contract type. Income has a very small effect: +1 standard deviation of log income (roughly doubling the income) goes with only +0.02 points. This is in line with Clark and Oswald (1996), who find that absolute income is only weakly related to job satisfaction. Each additional year of education goes with −0.02 points, which may reflect higher expectations.
# - **Subjective conditions and health.** These are the strongest associations: work stress −0.32, each point of perceived unemployment risk −0.12 (so −1.2 points between "no risk" and "a real risk"), each point of exhaustion −0.09, and each step of self-rated health +0.25.
# 
# The figure below puts all effects on the same scale: dummies show the difference with the reference category, and numeric variables show the effect of a one-standard-deviation increase. Blue = higher satisfaction, orange = lower.

# In[9]:


# Figure: all effects on the same scale (points of job satisfaction).
# Dummies: difference with the reference category. Numeric variables: effect of +1 standard deviation.
numeric = [v for v in VARIABLES if pd.api.types.is_numeric_dtype(panel[v]) and panel[v].nunique() > 2]
sd = panel[numeric].std()

plot = coefficients[['Coefficient', 'CI low', 'CI high']].copy()
for v in numeric:
    plot.loc[v] *= sd[v]
names = []
for term in plot.index:
    var = term.split(': ')[0]
    if ': ' in term:
        names.append(f"{LABEL[var]}: {term.split(': ')[1]}")
    elif var in numeric:
        names.append(f"{LABEL[var]} (+1 SD = {sd[var]:.1f})")
    else:
        names.append(f"{LABEL[var]} (yes vs no)")
plot.index = names
plot['block'] = [BLOCK_OF[t.split(': ')[0]] for t in coefficients.index]

fig, ax = plt.subplots(figsize=(8.5, 10.5))
y = 0
ticks, labels = [], []
XMIN = -0.8
# drawn bottom-up, so the first block listed ends up at the bottom of the figure
for block in ['Subjective conditions and health', 'Objective job characteristics', 'Occupation', 'Demographics']:
    part = plot[plot['block'] == block].sort_values('Coefficient')
    ax.text(XMIN, y + len(part) - 0.3, block, fontsize=9.5, fontweight='bold', color=INK, va='bottom')
    for name, row in part.iterrows():
        color = BLUE if row['Coefficient'] > 0 else ORANGE
        ax.plot([row['CI low'], row['CI high']], [y, y], color=color, linewidth=2)
        ax.plot(row['Coefficient'], y, 'o', color=color, markersize=6)
        ticks.append(y); labels.append(name); y += 1
    y += 1.6
ax.axvline(0, color=INK_2, linewidth=1)
ax.set_yticks(ticks, labels, fontsize=8.5)
ax.set_xlim(XMIN, 0.8)
ax.grid(axis='y', visible=False)
ax.set_xlabel('Difference in job satisfaction (points on the 0–10 scale), 95% CI\n'
              'Reference: 35–44, man, Zurich, Professionals, permanent contract')
fig.tight_layout()
fig.savefig(IMAGES / 'fig10_coefficients.png', bbox_inches='tight')
plt.show()


# ## Variable weights (dominance analysis)
# 
# A regression coefficient answers "how different is satisfaction for this group, other things equal", but coefficients of variables with different units (hours, years, 0–10 scales, categories) cannot be compared to say which variable matters most. **Dominance analysis** (Budescu, 1993; Azen & Budescu, 2003) answers that question: the weight of a variable is the average increase in R² when it is added to the model, averaged over all possible combinations of the other variables. The weights add up exactly to the R² of the full model, so they can be read as **shares of the explained variance**. A categorical variable (e.g. occupation, 9 dummies) enters and leaves as a whole.
# 
# With 16 variables this requires 65,535 regressions per sample; they are computed from the cross-product matrix of the data (`src/variable_weights.py`), which takes a few seconds.

# In[ ]:


weights_one, r2_one = vw.dominance_weights(one, 'job_satisfaction', VARIABLES, REFERENCES)
weights_panel, r2_panel = vw.dominance_weights(panel, 'job_satisfaction', VARIABLES, REFERENCES)
vw.check_sum(weights_one, r2_one)
vw.check_sum(weights_panel, r2_panel)

weights = pd.DataFrame({
    'Block': [BLOCK_OF[v] for v in VARIABLES],
    'Weight (R²), one per person': weights_one,
    'Share (%), one per person': weights_one / r2_one * 100,
    'Share (%), full panel': weights_panel / r2_panel * 100,
}, index=VARIABLES).rename(index=LABEL).sort_values('Share (%), one per person', ascending=False)
print(f"Total R²: {r2_one:.3f} (one per person, n = {len(one):,}) | "
      f"{r2_panel:.3f} (full panel, n = {len(panel):,})")
print(f"Rank correlation of the two sets of weights: "
      f"{stats.spearmanr(weights_one, weights_panel).statistic:.2f}")
weights.round({'Weight (R²), one per person': 4, 'Share (%), one per person': 1, 'Share (%), full panel': 1})


# In[ ]:


block_shares = (weights.groupby('Block')[['Share (%), one per person', 'Share (%), full panel']].sum()
                       .sort_values('Share (%), one per person', ascending=False).round(1))
block_shares


# In[ ]:


fig, ax = plt.subplots(figsize=(8.5, 6.2))
order = ['Subjective conditions and health', 'Demographics', 'Objective job characteristics',
         'Occupation', 'Survey year']
y, ticks, labels = 0, [], []
for block in order:
    part = weights[weights['Block'] == block].sort_values('Share (%), one per person', ascending=False)
    ax.text(0, y - 0.75, f"{block}  ({part['Share (%), one per person'].sum():.0f}%)",
            fontsize=9.5, fontweight='bold', color=INK, va='bottom')
    for name, row in part.iterrows():
        ax.barh(y, row['Share (%), one per person'], color=BLUE, height=0.7)
        ax.text(row['Share (%), one per person'] + 0.4, y, f"{row['Share (%), one per person']:.1f}%",
                va='center', fontsize=8.5, color=INK_2)
        ticks.append(y); labels.append(name); y += 1
    y += 1.2
ax.set_yticks(ticks, labels, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, max(weights['Share (%), one per person']) + 4)
ax.grid(axis='y', visible=False)
ax.set_xlabel(f'Share of the explained variance (%); total R² = {r2_one:.3f}')
fig.tight_layout()
fig.savefig(IMAGES / 'fig8_variable_weights.png', bbox_inches='tight')
plt.show()


# **Interpretation.**
# 
# - **Subjective working conditions and health account for about two thirds of the explained variance.** Perceived unemployment risk alone accounts for more than a quarter. Feeling that the job is at risk, being exhausted after work and being stressed weigh much more than the type of job.
# - **Age is the only demographic variable with a substantial weight (13%).** Sex and region weigh 1–2% each.
# - **Occupation weighs only 3%.** The occupational differences in the EDA are real, but small compared with differences in how the job is experienced.
# - **Pay level, working hours and education weigh almost nothing.** Among the objective characteristics, contract type (self-employment) weighs most.
# - **The two samples agree** (rank correlation 0.97), so the result does not depend on the repeated observations.
# 
# The whole model explains 15% of the variation in job satisfaction. That is common for individual survey data: personality, job content and the relationship with colleagues are not measured.
# 
# **Caution: these weights describe associations, not causes.** The subjective variables are themselves answers about how the job is experienced, and the direction can go both ways: a dissatisfied worker may also report more stress and see a higher risk of losing the job. Their weight is therefore partly mechanical, and the objective characteristics are the cleaner part of the result.
# 
# From a management perspective, the results point to perceived job security and workload (exhaustion, stress) as the dimensions where differences in satisfaction are largest, rather than pay level or occupation.

# ### Robustness: model without income
# 
# Income is the variable with the most missing values (about 9%, 20% in Agriculture), and it receives almost no weight. Removing it from the model gives a larger sample and checks that the weights do not depend on the complete-case restriction.

# In[ ]:


no_income = [v for v in VARIABLES if v != 'log_income']
larger = data.loc[data[no_income + ['job_satisfaction']].notna().all(axis=1)]
larger_one = larger.merge(one_ids, on=['person_id', 'year'], validate='1:1')
w_ni, r2_ni = vw.dominance_weights(larger_one, 'job_satisfaction', no_income, REFERENCES)
comparison = pd.DataFrame({'Share (%), main model': (weights_one / r2_one * 100).drop('log_income'),
                           'Share (%), without income': w_ni / r2_ni * 100}).rename(index=LABEL)
print(f"Without income: n = {len(larger_one):,} (vs {len(one):,}), R² = {r2_ni:.3f}")
comparison.sort_values('Share (%), main model', ascending=False).round(1)


# ## Weights of the satisfaction facets
# 
# The SHP also asks how satisfied respondents are with specific aspects of their job. A second dominance analysis shows which aspect weighs most in **overall** job satisfaction. This model is kept separate from the main model: the facets are themselves satisfaction answers, so the R² is much higher by construction and the two models should not be compared directly. Four facets exist in all years; satisfaction with superiors and with promotion opportunities was only added in 2014, so a second model uses the six facets on 2014–2024.
# 
# The standardised coefficients (all variables in standard deviations) are shown next to the weights.

# In[ ]:


FACETS_4 = ['sat_income', 'sat_conditions', 'sat_atmosphere', 'sat_interest']
FACETS_6 = FACETS_4 + ['sat_superiors', 'sat_promotion']
FACET_LABEL = {'sat_income': 'Income', 'sat_conditions': 'Working conditions', 'sat_atmosphere': 'Work atmosphere',
               'sat_interest': 'Interest in tasks', 'sat_superiors': 'Relationship with superiors',
               'sat_promotion': 'Promotion opportunities'}

one_all = data.merge(one_ids, on=['person_id', 'year'], validate='1:1')
facet_results = {}
for name, facets, sample in [('4 facets, 2004-2024', FACETS_4, one_all),
                             ('6 facets, 2014-2024', FACETS_6, one_all[one_all['year'] >= 2014])]:
    d = sample.dropna(subset=facets + ['job_satisfaction'])
    w, r2 = vw.dominance_weights(d, 'job_satisfaction', facets)
    z = (d[facets + ['job_satisfaction']] - d[facets + ['job_satisfaction']].mean()) / d[facets + ['job_satisfaction']].std()
    beta = sm.OLS(z['job_satisfaction'], z[facets]).fit().params
    facet_results[name] = pd.DataFrame({'Share of R² (%)': w / r2 * 100, 'Standardised coefficient': beta})
    print(f"{name}: n = {len(d):,}, R² = {r2:.3f}")

facet_table = pd.concat(facet_results, axis=1).rename(index=FACET_LABEL).round(2)
facet_table


# In[ ]:


fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
for ax, (name, res) in zip(axes, facet_results.items()):
    res = res.rename(index=FACET_LABEL).sort_values('Share of R² (%)')
    ax.barh(res.index, res['Share of R² (%)'], color=BLUE, height=0.65)
    for yy, v in enumerate(res['Share of R² (%)']):
        ax.text(v + 0.8, yy, f'{v:.0f}%', va='center', fontsize=8.5, color=INK_2)
    ax.set_title(name, fontsize=10, color=INK, loc='left')
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Share of the explained variance (%)')
ax.set_xlim(0, 60)
fig.tight_layout()
fig.savefig(IMAGES / 'fig9_facet_weights.png', bbox_inches='tight')
plt.show()


# **Interpretation.**
# 
# - **Interest in tasks is by far the most important facet:** 49% of the explained variance, and 37% when superiors and promotion are added.
# - **Working conditions come second.**
# - **Income has the smallest weight:** 10%, and 7% from 2014.
# - **From 2014, the relationship with superiors (14%) weighs more than the work atmosphere (11%) and promotion opportunities (10%).**
# 
# This ranking matches the distinction made by Herzberg (1959). Pay mainly prevents dissatisfaction, while interesting work actively drives satisfaction. It is also consistent with the very small weight of income in the main model.
# 
# The facets explain 58% of the variation (63% with six facets), much more than the main model, but they are themselves parts of job satisfaction, so this R² should not be compared with the main model's.

# ## Model checks
# 
# **Residuals.** Job satisfaction is a bounded 0–10 scale concentrated between 7 and 9, so the residuals of a linear model cannot be exactly normal. The plots below show how far they deviate. With 87,000 observations, the coefficients and the clustered standard errors do not rely on normal residuals (central limit theorem), but a strong deviation would make the linear model a questionable summary, which is checked with an ordered logit below.

# In[ ]:


resid, fitted = full_model.resid, full_model.fittedvalues
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
axes[0].hexbin(fitted, resid, gridsize=45, cmap='Blues', mincnt=1, bins='log')
axes[0].axhline(0, color=INK_2, linewidth=1)
axes[0].set_xlabel('Fitted values'); axes[0].set_ylabel('Residuals')
axes[0].set_title('Residuals vs fitted', fontsize=10, loc='left')
axes[1].hist(resid, bins=60, color=BLUE)
axes[1].set_xlabel('Residuals'); axes[1].set_ylabel('Observations')
axes[1].set_title('Distribution of residuals', fontsize=10, loc='left')
sm.qqplot(resid.sample(5000, random_state=42), line='s', ax=axes[2], markersize=2, alpha=0.5,
          markerfacecolor=BLUE, markeredgecolor=BLUE)
axes[2].get_lines()[1].set_color(INK_2)
axes[2].set_title('Normal Q-Q plot (5,000 residuals)', fontsize=10, loc='left')
for ax in axes:
    ax.grid(False)
fig.tight_layout()
fig.savefig(IMAGES / 'fig11_residuals.png', bbox_inches='tight')
plt.show()
print(f"Residual skewness: {stats.skew(resid):.2f} | excess kurtosis: {stats.kurtosis(resid):.2f}")


# **Interpretation.**
# 
# - **Parallel stripes:** the residual plot shows parallel stripes because satisfaction only takes integer values. This is expected for a discrete outcome.
# - **Skewed residuals:** the residuals are left-skewed (skewness −0.87). The model over-predicts satisfaction for a minority of very dissatisfied respondents, visible as the long lower tail in the Q-Q plot.
# - **Fitted values stay inside the scale:** they lie roughly between 5 and 10, so the linear model does not produce impossible predictions in practice.
# - **Inference is not affected:** non-normal residuals do not bias the coefficients, and with this sample size the clustered standard errors remain valid. The ordered logit below checks whether treating the scale as linear changes the conclusions.

# **Multicollinearity.** Variance inflation factors (VIF) for all predictors except the year dummies. Values above 5 would indicate that a coefficient is poorly identified.

# In[ ]:


X_vif, _ = vw.design_matrix(panel, [v for v in VARIABLES if v != 'year_cat'], REFERENCES)
X_vif = sm.add_constant(X_vif)
vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(1, X_vif.shape[1])],
                index=X_vif.columns[1:], name='VIF')
print(f"Largest VIF: {vif.max():.2f} ({vif.idxmax()})")
vif.sort_values(ascending=False).head(8).round(2).to_frame()


# **Ordered logit.** The outcome is an ordered 0–10 answer, which an ordered logit treats as ordered categories without assuming equal distances between them. The same model is fitted on the one-observation-per-person sample with an ordered logit, and its coefficients are compared with those of the linear model. The scales differ (logit coefficients are log-odds), so only the **signs** and the **ranking** of the effects are compared.

# In[ ]:


X_one, _ = vw.design_matrix(one, VARIABLES, REFERENCES)
ologit = OrderedModel(one['job_satisfaction'].astype(int), X_one, distr='logit').fit(
    method='bfgs', maxiter=2000, disp=False)
ols_one = sm.OLS(one['job_satisfaction'], sm.add_constant(X_one)).fit()
both = pd.DataFrame({'OLS': ols_one.params[X_one.columns], 'Ordered logit': ologit.params[X_one.columns]})
both = both.loc[~both.index.str.startswith('year_cat')]
print(f"Ordered logit converged: {ologit.mle_retvals['converged']}")
print(f"Same sign: {(np.sign(both['OLS']) == np.sign(both['Ordered logit'])).mean():.0%} of {len(both)} coefficients")
print(f"Correlation of the coefficients: {both.corr().iloc[0, 1]:.3f}")
both.round(3)


# **Interpretation.**
# 
# - **Same signs:** 31 of the 33 coefficients have the same sign in both models.
# - **The two exceptions are negligible:** Service & sales and income are close to zero and not significant in either model.
# - **Same ranking:** the coefficients are almost perfectly correlated (0.99); the logit coefficients are simply larger in absolute value because they are on the log-odds scale.
# - **Low multicollinearity:** all VIFs are below 2.5.
# 
# The conclusions therefore do not depend on treating the 0–10 scale as a continuous variable.

# ## Summary and limitations
# 
# **What weighs on job satisfaction.**
# 
# - **Demographics and occupation explain very little.** Together with the survey year they explain about 3% of the variation, which confirms the feedback that the earlier regression could say little.
# - **Objective job characteristics only raise this to 4%; with the subjective conditions and health it reaches 15%.** Most of the explained part comes from how the job is experienced: perceived job security, exhaustion, stress and health (about two thirds).
# - **Age is the only demographic variable that matters.** Satisfaction rises with age, and at equal stress, exhaustion and health the gap between women and men (+0.22) is larger than the raw gap.
# - **Occupation weighs little once self-employment is held constant.** Agriculture's top position is explained by its many self-employed workers, and Clerical support remains the least satisfied group.
# - **Income weighs almost nothing,** in the main model and among the satisfaction facets, where interest in tasks dominates.
# 
# **Limitations.**
# 
# - **Associations only:** the subjective variables can be both causes and consequences of (dis)satisfaction.
# - **Complete cases:** the models use complete cases (83% of the sample), and self-employed workers without an income value are under-represented.
# - **Unweighted:** the results do not use the SHP survey weights.
# - **Region:** region is the place of residence, not of work.
# - **Unexplained variation:** 85% of the variation remains unexplained.
# 
# **References**
# 
# - Azen, R., & Budescu, D. V. (2003). The dominance analysis approach for comparing predictors in multiple regression. *Psychological Methods, 8*(2), 129–148.
# - Budescu, D. V. (1993). Dominance analysis: A new approach to the problem of relative importance of predictors in multiple regression. *Psychological Bulletin, 114*(3), 542–551.
# - Clark, A. E., & Oswald, A. J. (1996). Satisfaction and comparison income. *Journal of Public Economics, 61*(3), 359–381.
# - Clark, A. E., Oswald, A., & Warr, P. (1996). Is job satisfaction U-shaped in age? *Journal of Occupational and Organizational Psychology, 69*(1), 57–81.
