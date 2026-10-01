"""Loaders for the 14 public datasets.

Every loader returns (X, y, types, domain):
  X      : pandas DataFrame of raw variables (NaN marks a missing value)
  y      : int numpy array (1 = adverse outcome)
  types  : dict column -> 'num' | 'cat'
  domain : 'clinical' | 'credit'
All files come from public mirrors (see fetch_data.sh).
"""
import numpy as np
import pandas as pd
import os

D = os.environ.get('RISK_DATA', os.path.join(os.path.dirname(__file__), '..', 'data'))


def _read(name, **kw):
    return pd.read_csv(os.path.join(D, name), **kw)


def _finish(X, y, cats, domain):
    X = X.copy()
    types = {}
    for c in X.columns:
        if c in cats:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
            X[c] = X[c].map(lambda v: v if (isinstance(v, str) or pd.isna(v)) else str(v))
            types[c] = 'cat'
        else:
            X[c] = pd.to_numeric(X[c], errors='coerce').astype(float)
            types[c] = 'num'
    return X.reset_index(drop=True), np.asarray(y).astype(int), types, domain


def stroke():
    d = _read('stroke_classification.csv').drop(columns=['rownames', 'pat_id'])
    d = d[d.gender != 'Other']
    y = d.pop('stroke').values
    cats = ['gender', 'hypertension', 'heart_disease', 'work_related_stress', 'urban_residence', 'smokes']
    return _finish(d, y, cats, 'clinical')


def heart():
    d = _read('heartdisease.csv').drop(columns=['rownames'])
    d.loc[d.Cholesterol == 0, 'Cholesterol'] = np.nan
    d.loc[d.RestingBP == 0, 'RestingBP'] = np.nan
    y = d.pop('HeartDisease').values
    return _finish(d, y, ['Sex', 'FastingBS', 'RestingECG', 'Angina'], 'clinical')


def diabetes():
    d = _read('diabetes_data.csv').drop(columns=['rownames'])
    y = (d.pop('DiabeticClass') == 'Positive').astype(int).values
    cats = [c for c in d.columns if c != 'Age']
    return _finish(d, y, cats, 'clinical')


def biopsy():
    d = _read('biopsy.csv').drop(columns=['rownames', 'ID'])
    y = (d.pop('class') == 'malignant').astype(int).values
    d.columns = ['clump', 'size_unif', 'shape_unif', 'adhesion', 'epith_size', 'bare_nuclei',
                 'chromatin', 'nucleoli', 'mitoses']
    return _finish(d, y, [], 'clinical')


def pima():
    d = _read('pima-indians-diabetes.data.csv', header=None)
    d.columns = ['pregnancies', 'glucose', 'blood_pressure', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'y']
    for c in ['glucose', 'blood_pressure', 'skin', 'insulin', 'bmi']:
        d.loc[d[c] == 0, c] = np.nan
    y = d.pop('y').values
    return _finish(d, y, [], 'clinical')


def thyroid():
    d = _read('thyroid_disease.csv').drop(columns=['rownames'])
    d = d.drop(columns=[c for c in d.columns if c.endswith('_measured')])
    d = d[d.patient_age.isna() | (d.patient_age <= 100)]
    y = (d.pop('ThryroidClass') == 'sick').astype(int).values
    nums = ['patient_age', 'TSH_reading', 'T3_reading', 'T4_reading', 'thyrox_util_rate_T4U_reading', 'FTI_reading']
    cats = [c for c in d.columns if c not in nums]
    return _finish(d, y, cats, 'clinical')


def rotterdam():
    d = _read('rotterdam.csv')
    keep = ~((d.recur == 0) & (d.rtime < 1826))
    d = d[keep]
    y = ((d.recur == 1) & (d.rtime <= 1826)).astype(int).values
    X = d[['age', 'meno', 'size', 'grade', 'nodes', 'pgr', 'er', 'hormon', 'chemo']]
    return _finish(X, y, ['meno', 'size', 'grade', 'hormon', 'chemo'], 'clinical')


def flchain():
    d = _read('flchain.csv')
    keep = ~((d.death == 0) & (d.futime < 1826))
    d = d[keep]
    y = ((d.death == 1) & (d.futime <= 1826)).astype(int).values
    X = d[['age', 'sex', 'kappa', 'lambda', 'creatinine', 'mgus']]
    return _finish(X, y, ['sex', 'mgus'], 'clinical')


def credit():
    d = _read('credit_data.csv').drop(columns=['rownames'])
    d = d.dropna(subset=['Status'])
    y = (d.pop('Status') == 'bad').astype(int).values
    return _finish(d, y, ['Home', 'Marital', 'Records', 'Job'], 'credit')


def german():
    d = _read('GermanCredit.csv')
    y = (d.pop('credit_risk') == 0).astype(int).values
    cats = ['status', 'credit_history', 'purpose', 'savings', 'employment_duration', 'personal_status_sex',
            'other_debtors', 'property', 'other_installment_plans', 'housing', 'job', 'telephone', 'foreign_worker']
    d = d.drop(columns=['personal_status_sex'])  # protected attribute
    cats.remove('personal_status_sex')
    return _finish(d, y, cats, 'credit')


def lending():
    d = _read('lending_club.csv').drop(columns=['rownames', 'addr_state'])
    y = (d.pop('Class') == 'bad').astype(int).values
    return _finish(d, y, ['term', 'sub_grade', 'verification_status', 'emp_length'], 'credit')


def cardapp():
    d = _read('CreditCard.csv').drop(columns=['rownames', 'share', 'expenditure'])
    y = (d.pop('card') == 'no').astype(int).values
    return _finish(d, y, ['owner', 'selfemp', 'majorcards'], 'credit')


def hmda():
    d = _read('loanapp.csv')
    d.loc[d.gdlin == 666, 'gdlin'] = np.nan
    y = d['reject'].values
    X = d[['loanamt', 'appinc', 'hrat', 'obrat', 'loanprc', 'unver', 'cons', 'mortg', 'pubrec', 'self',
           'married', 'dep', 'multi', 'thick', 'gdlin', 'netw', 'liq', 'unem', 'term']]
    return _finish(X, y, ['unver', 'pubrec', 'self', 'married', 'multi', 'thick', 'gdlin'], 'credit')


def hmeq():
    d = _read('hmeq.csv')
    y = d.pop('BAD').values
    return _finish(d, y, ['REASON', 'JOB'], 'credit')


LOADERS = dict(stroke=stroke, heart=heart, diabetes=diabetes, biopsy=biopsy, pima=pima, thyroid=thyroid,
               rotterdam=rotterdam, flchain=flchain, credit=credit, german=german, lending=lending,
               cardapp=cardapp, hmda=hmda, hmeq=hmeq)

PRETTY = dict(stroke='Stroke', heart='Heart', diabetes='Diabetes', biopsy='Biopsy', pima='Pima',
              thyroid='Thyroid', rotterdam='Rotterdam', flchain='FLChain', credit='CreditScoring',
              german='German', lending='LendingClub', cardapp='CardApproval', hmda='HMDA', hmeq='HMEQ')


def load(name, complete_case=True, max_missing=0.25):
    """complete_case=True: drop columns with more than max_missing NaN, then drop incomplete rows."""
    X, y, types, dom = LOADERS[name]()
    if complete_case:
        frac = X.isna().mean()
        drop = list(frac[frac > max_missing].index)
        X = X.drop(columns=drop)
        for c in drop:
            types.pop(c)
        ok = X.notna().all(1).values
        X, y = X[ok].reset_index(drop=True), y[ok]
    # remove constant columns
    for c in list(X.columns):
        if X[c].nunique(dropna=True) <= 1:
            X = X.drop(columns=[c]); types.pop(c)
    return X, y, types, dom


if __name__ == '__main__':
    for n in LOADERS:
        X, y, t, dom = load(n)
        Xn, yn, _, _ = load(n, complete_case=False)
        print(f'{n:10s} {dom:8s} complete n={len(y):5d} p={X.shape[1]:2d} prev={y.mean():.3f} | natural n={len(yn)} '
              f'rows_with_NA={int(Xn.isna().any(axis=1).sum())} cells_NA={Xn.isna().values.mean():.3f}')
