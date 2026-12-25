# Treatment side only: no spending levels or outcomes are printed.
import pyreadr,pandas as pd,sys
r=sys.argv[1]
c=list(pyreadr.read_r(r+'/campaigns.rda').values())[0]; d=list(pyreadr.read_r(r+'/campaign_descriptions.rda').values())[0]
n=c.groupby('campaign_id').household_id.nunique().rename('hh'); print(d.merge(n,left_on='campaign_id',right_index=True).sort_values('start_date').to_string()); print(c.household_id.nunique())
t=list(pyreadr.read_r(r+'/transactions.rds').values())[0]; print(t.shape,t.dtypes,t.household_id.nunique()); print(t.transaction_timestamp.min(),t.transaction_timestamp.max(),t.week.min(),t.week.max())
