"""Estimate deletion sensitivity by month and by year."""
from pathlib import Path
import json
import re
from datetime import datetime
import itertools
import numpy as np
import pandas as pd
from model import DATA, OUT, CATS, INPUTS, df, dates, calendar, log_x, log_y

keep = (dates != pd.Timestamp('1997-09-01')).to_numpy()
b = np.linalg.lstsq(np.column_stack([calendar,log_x])[keep],log_y[keep],rcond=None)[0][-5:]
pd.DataFrame(b,index=INPUTS,columns=CATS).to_csv(OUT/'delete_sep97.csv')

records = []
for year in np.unique(dates.dt.year):
    for lag in (0,1):
        y = log_y[lag:]
        a = np.column_stack([calendar[lag:],log_x[:len(y)]])
        ok = dates.dt.year.to_numpy() != year
        keep = ok[lag:] & ok[:len(y)]
        coef = np.linalg.lstsq(a[keep],y[keep],rcond=None)[0][-5:]
        for j,c in np.ndindex(coef.shape):
            records.append([year,lag,INPUTS[j],CATS[c],coef[j,c]])
pd.DataFrame(records,columns=['year','lag','input','category','beta']).to_csv(OUT/'year_out.csv',index=False)
