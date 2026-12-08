#!/usr/bin/env python
# coding: utf-8

# # Clustering: profiles of job satisfaction
# 
# **Data Science Methods for Management, Groupe AC.** Run after `Analysis_Weights.ipynb`, which creates the extended dataset used here (`shp_analysis_extended_2004_2024.pkl`).
# 
# The feedback on the project update suggested exploring clustering. The EDA and the regression compare groups that are defined in advance (occupations, age groups, regions). Clustering works the other way round: it groups workers by **how** they are satisfied with the different aspects of their job, and then looks at who belongs to each group. The question is whether there are distinct satisfaction profiles, for example workers satisfied with their tasks but not with their pay, rather than one single scale from dissatisfied to satisfied.
# 
# **Method.** k-means on the four job satisfaction facets available in every year (income, working conditions, work atmosphere, interest in tasks), using one observation per person. Overall job satisfaction is **not** used to build the clusters; it is used afterwards to describe them, together with occupation, age, contract and working conditions.
# 
# **Key results**
# 
# - **Four profiles** were found among 17,396 workers. They are stable across random starts (adjusted Rand index ≥ 0.94).
#   - **Satisfied on all aspects:** 37% of workers.
#   - **Moderately satisfied:** 36%.
#   - **Engaged but underpaid:** 17%. Low satisfaction with income (4.4) but high satisfaction with the work atmosphere and the tasks.
#   - **Dissatisfied on most aspects:** 10%.
# - **Engaged but underpaid workers are more satisfied overall (7.7) than the moderately satisfied (7.6)**, even though their income satisfaction is 3.2 points lower. Their median income is indeed lower (58,000 vs 77,000 CHF). This matches the dominance analysis: interest in tasks weighs much more than income.
# - **Agriculture** is 1.8 times over-represented among the engaged but underpaid.
# - **Machine operators and elementary occupations** are 1.9 and 1.7 times over-represented among the dissatisfied. That profile combines the most work stress (55%), the highest exhaustion and the highest perceived unemployment risk.
# - The clusters are moderately separated (silhouette 0.24). They describe typical profiles within a continuum rather than sharply distinct groups.

# In[1]:


import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

PROCESSED = Path("../data/processed")
IMAGES = Path("images")
SEED = 42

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


# ## Data
# 
# One randomly selected observation per person (from the data preparation notebook), so that each worker counts once. The four facets are standardised (mean 0, standard deviation 1) so that each facet has the same influence on the distances used by k-means.

# In[2]:


FACETS = ['sat_income', 'sat_conditions', 'sat_atmosphere', 'sat_interest']
FACET_LABEL = {'sat_income': 'Income', 'sat_conditions': 'Working conditions',
               'sat_atmosphere': 'Work atmosphere', 'sat_interest': 'Interest in tasks'}

extended = pd.read_pickle(PROCESSED / "shp_analysis_extended_2004_2024.pkl")
one_ids = pd.read_csv(PROCESSED / "shp_one_per_person_2004_2024.csv", usecols=['person_id', 'year'])
people = extended.merge(one_ids, on=['person_id', 'year'], validate='1:1')
people = people.dropna(subset=FACETS).reset_index(drop=True)

Z = StandardScaler().fit_transform(people[FACETS])
print(f"{len(people):,} persons with all four facets (of {len(one_ids):,})")
people[FACETS + ['job_satisfaction']].describe().round(2)


# ## Choosing the number of clusters
# 
# k-means needs the number of clusters *k* in advance. Two criteria are computed for k = 2 to 8:
# 
# - **Inertia** (within-cluster sum of squares): always decreases with k; a bend ("elbow") suggests where extra clusters stop adding much.
# - **Silhouette score** (from −1 to 1): how much closer each person is to their own cluster than to the next one. It is computed on a random sample of 6,000 persons to save time.
# 
# Each k-means run uses 20 random starts and a fixed seed.

# In[3]:


scores = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
    scores.append({'k': k, 'Inertia': km.inertia_,
                   'Silhouette': silhouette_score(Z, km.labels_, sample_size=6000, random_state=SEED)})
scores = pd.DataFrame(scores).set_index('k')

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, col in zip(axes, ['Inertia', 'Silhouette']):
    ax.plot(scores.index, scores[col], color=BLUE, marker='o', linewidth=2, markersize=6)
    ax.plot(4, scores.loc[4, col], 'o', color=ORANGE, markersize=10, zorder=3)
    ax.set_xlabel('Number of clusters (k)')
    ax.set_title(col, fontsize=10, loc='left')
    ax.grid(axis='x', visible=False)
axes[1].text(4.15, scores.loc[4, 'Silhouette'] + 0.005, 'k = 4 (chosen)', color=INK_2, fontsize=9)
fig.tight_layout()
fig.savefig(IMAGES / 'fig12_choice_of_k.png', bbox_inches='tight')
plt.show()
scores.round(3)


# **Choice of k = 4.**
# 
# - **Neither criterion gives a clear answer.** The silhouette score is highest for k = 2, but two clusters only split the sample into "more satisfied" and "less satisfied" workers, which adds nothing to the mean of the facets. From k = 3 the silhouette is almost flat (0.239 for k = 3, 0.237 for k = 4, then decreasing), and the inertia curve has no sharp elbow.
# - **k = 4 is chosen for interpretation**, as the silhouette is practically the same as for k = 3. With three clusters, the groups are ordered levels of satisfaction (low, middle, high). The fourth cluster is the first one with a different *shape*: a group satisfied with its tasks and colleagues but not with its pay.
# - **Larger k only adds small variations** of these four profiles.
# - **The structure is weak:** silhouette scores around 0.24 show that the clusters are not sharply separated. They should be read as typical profiles within a continuum, not as natural, distinct types of workers.

# ## Four satisfaction profiles
# 
# The clusters are named from their facet profile: they are ordered by mean overall satisfaction, and among the two middle clusters the one whose income satisfaction is far below its satisfaction with the tasks is called *Engaged but underpaid*.
# 
# **Stability.** k-means depends on its random starting points, so the clustering is repeated with ten other seeds and compared with the adjusted Rand index (1 = identical partition, 0 = no more agreement than chance).

# In[4]:


K = 4
kmeans = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(Z)
people['cluster_id'] = kmeans.labels_

profile = people.groupby('cluster_id')[FACETS + ['job_satisfaction']].mean()
order = profile['job_satisfaction'].sort_values(ascending=False).index.tolist()
middle = order[1:3]
gap = (profile.loc[middle, 'sat_interest'] - profile.loc[middle, 'sat_income'])
names = {order[0]: 'Satisfied on all aspects',
         gap.idxmax(): 'Engaged but underpaid',
         gap.idxmin(): 'Moderately satisfied',
         order[3]: 'Dissatisfied on most aspects'}
ORDER = ['Satisfied on all aspects', 'Moderately satisfied', 'Engaged but underpaid', 'Dissatisfied on most aspects']
people['cluster'] = pd.Categorical(people['cluster_id'].map(names), categories=ORDER)

ari = [adjusted_rand_score(kmeans.labels_, KMeans(n_clusters=K, n_init=20, random_state=s).fit(Z).labels_)
       for s in range(1, 11)]
print(f"Adjusted Rand index with 10 other seeds: min {min(ari):.3f}, mean {np.mean(ari):.3f}")

summary = (people.groupby('cluster', observed=True)[FACETS + ['job_satisfaction']].mean()
                 .rename(columns=FACET_LABEL | {'job_satisfaction': 'Overall job satisfaction'}))
summary.insert(0, 'Share of workers (%)', people['cluster'].value_counts(normalize=True).mul(100))
summary.round(2)


# In[5]:


fig, axes = plt.subplots(1, K, figsize=(12, 3.8), sharey=True)
overall_mean = people[FACETS].mean()
for ax, name in zip(axes, ORDER):
    part = people.loc[people['cluster'] == name]
    means = part[FACETS].mean()
    ax.bar(range(len(FACETS)), means.values, color=BLUE, width=0.65)
    ax.plot(range(len(FACETS)), overall_mean.values, '_', color=INK, markersize=26, markeredgewidth=2)
    for x, v in enumerate(means.values):
        ax.text(x, v + 0.15, f'{v:.1f}', ha='center', fontsize=8.5, color=INK_2)
    ax.set_xticks(range(len(FACETS)), [FACET_LABEL[f].replace(' ', '\n', 1) for f in FACETS], fontsize=8)
    ax.set_title(f"{name}\n{len(part) / len(people):.0%} of workers · overall {part['job_satisfaction'].mean():.1f}",
                 fontsize=9.5, loc='left')
    ax.set_ylim(0, 10.5)
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel('Mean satisfaction (0–10)')
fig.text(0.99, 0.01, 'Black line: mean of all workers', ha='right', fontsize=8.5, color=INK_2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(IMAGES / 'fig13_cluster_profiles.png', bbox_inches='tight')
plt.show()


# **The four profiles.**
# 
# - **Satisfied on all aspects (37%):** above the average on every facet, overall satisfaction 9.0.
# - **Moderately satisfied (36%):** close to the average on every facet (7.5–7.9), overall 7.6.
# - **Engaged but underpaid (17%):** very low satisfaction with income (4.4, against 7.1 on average) and below-average working conditions. Satisfaction with the work atmosphere (8.6) and the tasks (8.3) is above the average. Their overall satisfaction (7.7) is slightly **higher** than in the moderately satisfied group, although their income satisfaction is 3.2 points lower.
# - **Dissatisfied on most aspects (10%):** 2–3 points below the average on every facet, overall 5.7.
# 
# The *Engaged but underpaid* profile is the main new insight of the clustering. It shows directly what the dominance analysis measured: a worker who finds the tasks interesting can be satisfied overall despite being unhappy with the pay.

# ## Who is in each profile?
# 
# The clusters were built from the four facets only. The table below describes them with variables that were **not** used to build them: overall job satisfaction, demographics, contract and working conditions from the extended dataset.

# In[6]:


who = people.assign(
    woman=people['sex_name'].eq('Woman'),
    self_employed=people['contract'].eq('Self-employed'),
    fixed_term=people['contract'].eq('Fixed-term'),
    under_35=people['age_group'].isin(['Under 25', '25-34']),
)
description = who.groupby('cluster', observed=True).agg(**{
    'Overall job satisfaction': ('job_satisfaction', 'mean'),
    'Age (mean)': ('age', 'mean'),
    'Under 35 (%)': ('under_35', 'mean'),
    'Women (%)': ('woman', 'mean'),
    'Self-employed (%)': ('self_employed', 'mean'),
    'Fixed-term contract (%)': ('fixed_term', 'mean'),
    'Work stress (%)': ('work_stress', 'mean'),
    'Exhaustion after work (0-10)': ('exhausted', 'mean'),
    'Unemployment risk (0-10)': ('unemployment_risk', 'mean'),
    'Gross work income (median CHF)': ('work_income', 'median'),
    'Hours per week': ('hours_week', 'mean'),
})
for col in ['Under 35 (%)', 'Women (%)', 'Self-employed (%)', 'Fixed-term contract (%)', 'Work stress (%)']:
    description[col] *= 100
description.loc['All workers'] = [
    who['job_satisfaction'].mean(), who['age'].mean(), who['under_35'].mean() * 100, who['woman'].mean() * 100,
    who['self_employed'].mean() * 100, who['fixed_term'].mean() * 100, who['work_stress'].mean() * 100,
    who['exhausted'].mean(), who['unemployment_risk'].mean(), who['work_income'].median(), who['hours_week'].mean()]
description.T.round(1)


# In[7]:


# Over- and under-representation of each occupation in each profile:
# share of the occupation in the profile divided by its share among all workers (1 = as expected)
occupations = people.loc[people['occupation_name'] != 'Armed forces'].copy()
occupations['occupation_name'] = occupations['occupation_name'].cat.remove_unused_categories()
share_in = pd.crosstab(occupations['occupation_name'], occupations['cluster'], normalize='columns')
share_all = occupations['occupation_name'].value_counts(normalize=True)
ratio = share_in.div(share_all, axis=0)[ORDER]
ratio = ratio.loc[ratio['Satisfied on all aspects'].sort_values(ascending=False).index]

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cmap = LinearSegmentedColormap.from_list('div', [ORANGE, '#f0efec', BLUE])
fig, ax = plt.subplots(figsize=(8.5, 4.8))
im = ax.imshow(ratio.values, cmap=cmap, norm=TwoSlopeNorm(1, 0.3, 1.7), aspect='auto')
for (r, c), v in np.ndenumerate(ratio.values):
    ax.text(c, r, f'{v:.2f}', ha='center', va='center', fontsize=8.5, color=INK)
ax.set_xticks(range(K), [n.replace(' on ', '\non ').replace(' but ', '\nbut ') for n in ORDER], fontsize=8.5)
ax.set_yticks(range(len(ratio)), ratio.index)
ax.tick_params(length=0)
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label('Representation (1 = same share as among all workers)')
cbar.outline.set_visible(False)
fig.tight_layout()
fig.savefig(IMAGES / 'fig14_cluster_occupations.png', bbox_inches='tight')
plt.show()


# **Who belongs to each profile?**
# 
# - **Satisfied on all aspects:** older workers (mean age 45.7), with the least stress (27%), the lowest exhaustion and the lowest perceived unemployment risk. Managers and Professionals are over-represented (1.19 and 1.12 times their overall share).
# - **Engaged but underpaid:** younger (38% under 35) and more often women (55%). Their median gross income is about 20,000 CHF lower than in the two more satisfied profiles, for the same weekly hours, so their low income satisfaction matches lower actual pay.
#   - This is the profile of **Agriculture** (1.78 times over-represented) and **Service & sales** (1.42), and it has the most self-employed workers (10.3%).
#   - It is consistent with the regression: agricultural workers are satisfied because of the nature of their work and their autonomy, not their pay.
# - **Dissatisfied on most aspects:** combines the highest work stress (55%), the highest exhaustion (5.8 / 10) and the highest perceived unemployment risk (3.4 / 10). **Machine operators** (1.87) and **Elementary occupations** (1.66) are strongly over-represented, and Managers strongly under-represented (0.63).
#   - These routine occupations had the lowest mean satisfaction in the EDA. The clustering shows that the difference comes from a larger share of workers who are dissatisfied with every aspect of their job, together with the working conditions identified by the dominance analysis.
# 
# Hours worked are almost identical in all profiles (37.5–37.8 hours), which confirms that working time is not what distinguishes satisfied from dissatisfied workers.

# ## Summary and limitations
# 
# **What the clustering shows.**
# 
# - **Profiles rather than a single scale:** the facets of job satisfaction form four typical profiles rather than a single scale.
# - **Engaged but underpaid:** about one worker in six is satisfied with the tasks and colleagues but clearly dissatisfied with the pay, and is still more satisfied overall than workers who are moderately satisfied with everything. This supports the main finding of the dominance analysis: interest in the work matters more than income.
# - **Dissatisfied on most aspects:** the least satisfied profile is concentrated in routine occupations (machine operators, elementary occupations) and goes together with stress, exhaustion and job insecurity, the variables with the largest weights in the regression.
# - **Managerial relevance:** for employers, the two lower profiles call for different responses. Pay is the issue for the *engaged but underpaid*. Working conditions and job security are the issue for the *dissatisfied on most aspects*.
# 
# **Limitations.**
# 
# - **Weak cluster structure:** the clusters are only moderately separated (silhouette 0.24), and the choice of k = 4 rests partly on interpretation.
# - **Four facets only:** superiors and promotion are missing before 2014.
# - **One answer per person:** each person contributes one randomly selected year, so the profiles describe workers at a point in time, not stable personal types.
# - **Unweighted:** the results do not use the SHP survey weights.
