#!/usr/bin/env python
# coding: utf-8

# # Economic events: changes in job satisfaction around three crises
# 
# **Data Science Methods for Management, Groupe AC.** Analysis notebook, run after the data preparation notebook, which creates `shp_analysis_2004_2024.pkl`.
# 
# This notebook answers **RQ 1.2** (how does job satisfaction change around the 2009 financial crisis, the 2015 franc shock and the 2020 COVID-19 pandemic?) and **RQ 1.3** (do occupational groups react differently?).
# 
# The EDA compared the mean satisfaction of *all respondents* in each year. Those are partly **different people** every year: new SHP samples entered in **2014** and **2020**, inside two of the three event windows, and satisfaction jumps up in exactly those years. Here every comparison is made **within the same persons**, so that changes in who answers cannot drive the results:
# 
# 1. **Year-to-year changes:** for every year 2005–2024, the change in satisfaction of the people who answered in that year *and* the year before. The event years are compared with all other years.
# 2. **Event windows:** the people observed in all three years of a window (year before, event year, year after), with paired *t*-tests and effect sizes.
# 3. **Occupations (RQ 1.3):** for the same people, a test of whether the change differs between occupational groups.

# In[1]:


import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

warnings.filterwarnings("ignore", category=FutureWarning)

PROCESSED = Path("../data/processed")
IMAGES = Path("images")
IMAGES.mkdir(exist_ok=True)

# Same colourblind-safe style as the other notebooks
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

EVENTS = {'Financial crisis': 2009, 'Franc shock': 2015, 'COVID-19': 2020}
EVENT_YEARS = [y for t in EVENTS.values() for y in (t, t + 1)]   # event years and the years after

data = pd.read_pickle(PROCESSED / "shp_analysis_2004_2024.pkl")
sat = data[['person_id', 'year', 'job_satisfaction', 'occupation_name']].copy()
print(f"{len(sat):,} person-years from {sat['person_id'].nunique():,} persons")


# ## 1. Year-to-year changes of the same persons
# 
# For each year *t* from 2005 to 2024, we take the persons who answered both in *t − 1* and in *t*, and compute the mean change in their satisfaction, with a 95% confidence interval. Each person contributes at most one change per year, so the observations within a year are independent.
# 
# The **event years and the years after** (2009–2010, 2015–2016, 2020–2021) are compared with the **other years**: if an event mattered, its change should stand out from the usual year-to-year changes.

# In[2]:


previous = sat[['person_id', 'year', 'job_satisfaction']].assign(year=lambda d: d['year'] + 1)
pairs = sat.merge(previous, on=['person_id', 'year'], suffixes=('', '_prev'))
pairs['change'] = pairs['job_satisfaction'] - pairs['job_satisfaction_prev']

yearly = pairs.groupby('year')['change'].agg(['mean', 'std', 'count'])
yearly['ci'] = stats.t.ppf(0.975, yearly['count'] - 1) * yearly['std'] / np.sqrt(yearly['count'])

# Mean change in the same years for ALL respondents (as in the EDA), for comparison
all_means = sat.groupby('year')['job_satisfaction'].mean()
yearly['all respondents'] = all_means.diff()

calm = yearly.drop(index=EVENT_YEARS, errors='ignore')
calm_mean, calm_sd = calm['mean'].mean(), calm['mean'].std()
yearly['event year'] = yearly.index.isin(EVENT_YEARS)
yearly['z vs other years'] = (yearly['mean'] - calm_mean) / calm_sd

print(f"Other years: mean change of the same persons {calm_mean:+.3f} points per year "
      f"(SD across years {calm_sd:.3f})")
yearly.round(3)


# In[3]:


fig, ax = plt.subplots(figsize=(9, 4))
for year, row in yearly.iterrows():
    color = ORANGE if year in EVENT_YEARS else BLUE
    ax.errorbar(year, row['mean'], yerr=row['ci'], fmt='o', color=color, markersize=6,
                elinewidth=2, capsize=0)
ax.plot(yearly.index, yearly['all respondents'], 'x', color=INK_2, markersize=6,
        label='All respondents (as in the EDA)')
ax.axhline(0, color=INK_2, linewidth=1)
ax.axhline(calm_mean, color=INK_2, linewidth=1, linestyle='--', label='Same persons, mean of other years')
ax.set_xticks(range(2005, 2025, 2))
ax.set_ylabel('Change in job satisfaction (points)')
ax.grid(axis='x', visible=False)
ax.legend(frameon=False, fontsize=8.5, loc='lower left')
fig.tight_layout()
fig.savefig(IMAGES / 'fig15_within_person_change.png', bbox_inches='tight')
plt.show()


# **How to read the figure.** Dots: mean change of the same persons from the year before (blue: other years, orange: event years and the years after), with 95% confidence intervals. Crosses: change of the yearly mean of *all* respondents, as in the EDA. A large gap between a cross and a dot means that the change of all respondents comes from **who answers**, not from the same people changing their answers.
# 
# *Observation: (complete after running)*

# ## 2. Event windows: the same persons in all three years
# 
# For each event we keep the persons observed in **all three years** of the window and compare their satisfaction in the event year and in the year after with the year before (paired *t*-test). Cohen's *d* measures the size of the change in standard deviations of the individual changes (0.2 = small).

# In[4]:


window_rows = []
for name, t in EVENTS.items():
    wide = (sat[sat['year'].isin([t - 1, t, t + 1])]
                .pivot(index='person_id', columns='year', values='job_satisfaction').dropna())
    for label, year in [('Event year vs year before', t), ('Year after vs year before', t + 1)]:
        d = wide[year] - wide[t - 1]
        test = stats.ttest_1samp(d, 0)
        ci = test.confidence_interval()
        window_rows.append({
            'Event': name, 'Comparison': label, 'Persons': len(d),
            'Change, same persons': d.mean(), 'CI low': ci.low, 'CI high': ci.high,
            'p-value': test.pvalue, "Cohen's d": d.mean() / d.std(),
            'Change, all respondents': all_means[year] - all_means[t - 1],
        })
window_table = pd.DataFrame(window_rows).set_index(['Event', 'Comparison'])
window_table.round({'Change, same persons': 3, 'CI low': 3, 'CI high': 3, 'p-value': 4,
                    "Cohen's d": 3, 'Change, all respondents': 3})


# *Observation: (complete after running)*

# ## 3. Do occupations react differently? (RQ 1.3)
# 
# For the same persons, the change around each event is compared between occupational groups (occupation measured in the **year before** the event, so that a job change caused by the event does not move a person to another group). Each person contributes one change, so the observations are independent. We regress the change on occupation dummies (reference: Professionals) with **robust standard errors (HC3)**, which allow unequal variances between groups, and use a **Wald F-test** of the hypothesis that all occupations have the same mean change. This is equivalent to testing the occupation × period interaction for the same persons. The effect size **η²** is the share of the variance of the individual changes explained by occupation.

# In[5]:


occupation_rows, occupation_changes = [], {}
for name, t in EVENTS.items():
    wide = (sat[sat['year'].isin([t - 1, t, t + 1])]
                .pivot(index='person_id', columns='year', values='job_satisfaction').dropna())
    occ = sat.loc[sat['year'] == t - 1].set_index('person_id')['occupation_name']
    df = wide.join(occ.rename('occupation'), how='inner')
    df = df[df['occupation'] != 'Armed forces'].copy()
    df['occupation'] = df['occupation'].cat.remove_unused_categories()
    X = pd.get_dummies(df['occupation'], dtype=float).drop(columns='Professionals')
    for label, year in [('Event year vs year before', t), ('Year after vs year before', t + 1)]:
        change = df[year] - df[t - 1]
        model = sm.OLS(change, sm.add_constant(X)).fit(cov_type='HC3')
        wald = model.wald_test(np.eye(len(model.params))[1:], use_f=True, scalar=True)
        by_occ = change.groupby(df['occupation'], observed=True).mean()
        occupation_changes[(name, label)] = by_occ
        occupation_rows.append({
            'Event': name, 'Comparison': label, 'Persons': len(change),
            'Smallest group': int(df['occupation'].value_counts().min()),
            'F': float(wald.statistic), 'p-value': float(wald.pvalue), 'η² (%)': model.rsquared * 100,
            'Largest decrease': f"{by_occ.idxmin()} ({by_occ.min():+.2f})",
            'Largest increase': f"{by_occ.idxmax()} ({by_occ.max():+.2f})",
        })
occupation_table = pd.DataFrame(occupation_rows).set_index(['Event', 'Comparison'])
occupation_table.round({'F': 2, 'p-value': 4, 'η² (%)': 2})


# In[6]:


# Figure: mean change of the same persons, by occupation (compare with Figure 7 of the EDA)
heat = pd.DataFrame(occupation_changes)
heat.columns = [f"{e}\n{c.split(' vs')[0]}" for e, c in heat.columns]
heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]

cmap = LinearSegmentedColormap.from_list('div', [ORANGE, '#f0efec', BLUE])
limit = np.nanmax(np.abs(heat.values))
fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(heat.values, cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), aspect='auto')
for (r, c), v in np.ndenumerate(heat.values):
    ax.text(c, r, f'{v:+.2f}', ha='center', va='center', fontsize=8.5, color=INK)
ax.set_xticks(range(heat.shape[1]), heat.columns, fontsize=8.5)
ax.set_yticks(range(heat.shape[0]), heat.index)
ax.tick_params(length=0)
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
for x in (1.5, 3.5):
    ax.axvline(x, color='white', linewidth=4)
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label('Change of the same persons vs the year before (points)')
cbar.outline.set_visible(False)
fig.tight_layout()
fig.savefig(IMAGES / 'fig16_occupation_change_same_persons.png', bbox_inches='tight')
plt.show()


# *Observation: (complete after running)*

# ## Summary and limitations
# 
# *(complete after running: RQ 1.2 and RQ 1.3 in two or three sentences each)*
# 
# **Limitations.**
# 
# - **Who stays in the panel:** the comparisons use persons observed in consecutive years (or in all three years of a window). People who leave the panel or stop working, possibly because of a crisis, are not included.
# - **Ageing:** the same persons are one year older at each comparison. This is the same in every year, so it does not affect the comparison of event years with other years.
# - **Timing:** each SHP wave is interviewed over several months, mainly in autumn and winter, so the interviews of one wave can fall before and after an event (for example, the franc shock of January 2015 may already affect late interviews of the 2014 wave). The exact fieldwork periods should be checked in the SHP documentation.
# - **Associations, not causes:** a change in an event year may have other causes than the event itself.
