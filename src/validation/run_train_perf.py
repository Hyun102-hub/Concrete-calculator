"""학습 성능: 1,000회 무작위 7:3 분할마다 학습용 70%를 다시 넣어 예측 → 70%의 실제 강도와 비교 (같은 회차의 30% 결과도 함께 기록)"""
import numpy as np, pandas as pd, warnings
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
warnings.filterwarnings("ignore")
N=["시멘트","고로슬래그","플라이애시","물","고성능감수제","굵은골재","잔골재","재령","압축강도"]; M,F=N[:7],N[:8]
raw=pd.read_excel('/home/user/concrete_strength/data_build/raw/Concrete_Data.xls'); raw.columns=N
d1=raw.drop_duplicates().reset_index(drop=True); dc=d1[~d1.duplicated(subset=F,keep=False)].reset_index(drop=True)
assert len(dc)==987
def mk(seed):
    pre=ColumnTransformer([("재료","passthrough",M),("재령",FunctionTransformer(np.log),["재령"])])
    return Pipeline([("pre",pre),("scale",MinMaxScaler()),("mlp",MLPRegressor(hidden_layer_sizes=(64,),activation="tanh",alpha=1e-4,learning_rate_init=0.01,max_iter=5000,early_stopping=True,validation_fraction=0.15,n_iter_no_change=50,random_state=seed))])
def met(y,p,tag):
    e=p-y
    return {f"{tag} R²":r2_score(y,p),f"{tag} MAE":mean_absolute_error(y,p),f"{tag} RMSE":np.sqrt(mean_squared_error(y,p)),
            f"{tag} ±5 MPa 이내":np.mean(np.abs(e)<=5),f"{tag} ±10 MPa 이내":np.mean(np.abs(e)<=10),
            f"{tag} 상대오차 중앙값":np.median(np.abs(e)/y),f"{tag} 평균 편향":e.mean()}
def run(seed):
    a,b=train_test_split(np.arange(len(dc)),test_size=0.3,random_state=seed)
    m=mk(seed).fit(dc.iloc[a][F],dc.iloc[a]["압축강도"])
    pa=m.predict(dc.iloc[a][F]); pb=m.predict(dc.iloc[b][F])
    row={"회차":seed+1,"학습 건수":len(a),"검증 건수":len(b),"반복 학습 횟수(epoch)":m.named_steps["mlp"].n_iter_,
         **met(dc.iloc[a]["압축강도"].values,pa,"학습"),**met(dc.iloc[b]["압축강도"].values,pb,"검증")}
    return row, pd.DataFrame({"회차":seed+1,"행":a,"예측":pa.astype("float32")})
res=Parallel(n_jobs=-1)(delayed(run)(s) for s in range(1000))
runs=pd.DataFrame([r for r,_ in res]); runs.to_csv('/home/user/concrete_strength/validation/train_runs.csv',index=False,encoding='utf-8-sig')
pd.concat([p for _,p in res],ignore_index=True).to_parquet('/home/user/concrete_strength/validation/train_predictions.parquet',index=False)
old=pd.read_csv('/home/user/concrete_strength/validation/validation_runs.csv'); old=old[old["방식"]=="무작위"].sort_values("회차")
print("검증 R² 기존 결과와 최대 차이",float(np.abs(runs.sort_values("회차")["검증 R²"].values-old["R²"].values).max()),
      "| 학습 R² 기존 결과와 최대 차이",float(np.abs(runs.sort_values("회차")["학습 R²"].values-old["학습 R²"].values).max()))
print(runs[[c for c in runs.columns if c.startswith("학습 ")]].mean().round(4).to_dict())
