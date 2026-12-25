import pandas as pd, pathlib
d=pd.read_csv(pathlib.Path(__file__).parent/"results/sweep.csv")
b=lambda q,l="": d[[f"R2 {q} ridge{l}",f"R2 {q} boosted{l}"]].max(axis=1)
t=pd.DataFrame({"model":d.model,"data":d.data,"dim":d.dim,"sec":d.seconds,"sh10":d["shift +10"],"sh100":d["shift +100"],"x.1":d["scale x0.1"],"x10":d["scale x10"],
 "level":b("level"),"logsd":b("logsd"),"level*":b("level"," | shuffled"),"logsd*":b("logsd"," | shuffled"),"lastz":b("last z"),"maxz":b("max z")})
pd.set_option("display.width",250); print(t.sort_values(["data","model"]).to_string(index=False,float_format=lambda v:f"{v:.2g}" if abs(v)<.01 else f"{v:.3f}"))
