import pandas as pd,glob,sys
for f in sorted(glob.glob(sys.argv[1]+'/*.xlsx')):
    x=pd.read_excel(f,sheet_name=None,header=None)
    for k,v in x.items(): print('\n==',f.split('/')[-1],k,v.shape);print(v.head(7).to_string(max_colwidth=60));print(v.tail(2).to_string(max_colwidth=60))
