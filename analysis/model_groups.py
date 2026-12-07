"""Rank CMIP6 models by their original historical full-depth DCOM diagnostic."""
from pathlib import Path

import numpy as np
import pandas as pd

DIAGNOSTICS = Path('outputs/global/diagnostics_global_1992-2014.csv')
OBSERVATIONS = ['EN4', 'IAP', 'ECCO']
MODELS = [
    'ACCESS-ESM1-5', 'BCC-ESM1', 'CAMS-CSM1-0', 'CESM2', 'CIESM',
    'CMCC-ESM2', 'CNRM-CM6-1', 'CanESM5', 'E3SM-1-0', 'EC-Earth3',
    'FGOALS-f3-L', 'FIO-ESM-2-0', 'GFDL-CM4', 'GISS-E2-1-G',
    'HadGEM3-GC31-LL', 'IPSL-CM6A-LR', 'KIOST-ESM', 'MCM-UA-1-0',
    'MIROC6', 'MPI-ESM1-2-LR', 'MRI-ESM2-0', 'NESM3', 'NorESM2-MM',
    'SAM0-UNICON', 'TaiESM1', 'UKESM1-0-LL',
]
OBSERVATION_START = {'EN4': 1900, 'IAP': 1950, 'ECCO': 1992}


def model_groups(start_year, end_year, diagnostics=DIAGNOSTICS):
    df = pd.read_csv(diagnostics, header=[0, 1], index_col=0, parse_dates=True)
    data = df.loc[f'{start_year}-01-01':f'{end_year}-12-31', 'com'].drop(columns=OBSERVATIONS, errors='ignore')
    expected = (end_year - start_year + 1) * 12
    if len(data) != expected or (data.count() != expected).any():
        raise ValueError(f'Incomplete monthly DCOM diagnostics for {start_year}–{end_year}')
    means = data.mean().rename(index={'FIO-ESM-2': 'FIO-ESM-2-0'})
    if len(means) != 26 or not means.index.is_unique or not np.isfinite(means).all():
        raise ValueError('Expected one finite DCOM mean for each of 26 models')
    means = means.sort_values()
    median = means.median()
    low = means.index[means < median].tolist()
    high = means.index[means > median].tolist()
    if len(low) != 13 or len(high) != 13:
        raise ValueError('Median split does not yield 13 models in each group')
    return means, low, high

