# ===== 콘크리트 목표 강도 달성 확률 ANN — Colab 한 칸에 붙여 넣고 실행 =====
# 데이터: UCI Concrete Compressive Strength (I-Cheng Yeh, CC BY 4.0) 1,030건
# 모델: 인공신경망(MLPRegressor) 입력 8개(재료 7종 + ln 재령) → 은닉 뉴런 64개(tanh) → 강도
# 확률: 1 − Φ((목표 − μ) ÷ σ), σ는 교차검증 예측 오차로 계산 / 공식(Abrams·ACI 209)은 비교용
import io, zipfile, urllib.request, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import curve_fit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
warnings.filterwarnings("ignore")

# 1) 데이터 불러오기 (UCI에서 자동 다운로드)
URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
with urllib.request.urlopen(URL, timeout=60) as r:
    z = zipfile.ZipFile(io.BytesIO(r.read()))
df = pd.read_excel(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(".xls")))))
NAMES = ["시멘트", "고로슬래그", "플라이애시", "물", "고성능감수제", "굵은골재", "잔골재", "재령", "압축강도"]
df.columns = NAMES
MAT, FEAT = NAMES[:7], NAMES[:8]
df["배합번호"] = df.groupby(MAT).ngroup() + 1
print(f"데이터 {len(df)}건, 서로 다른 배합 {df['배합번호'].nunique()}개")

# 2) 학습 70% / 테스트 30% (같은 배합은 한쪽에만)
tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=42).split(df, groups=df["배합번호"]))
train, test = df.iloc[tr], df.iloc[te]

# 3) 인공신경망 학습
pre = ColumnTransformer([("재료", "passthrough", MAT), ("재령", FunctionTransformer(np.log), ["재령"])])
ann = Pipeline([("pre", pre), ("scale", MinMaxScaler()),
                ("mlp", MLPRegressor(hidden_layer_sizes=(64,), activation="tanh", alpha=1e-4, learning_rate_init=0.01,
                                     max_iter=5000, early_stopping=True, validation_fraction=0.15,
                                     n_iter_no_change=50, random_state=42))])
ann.fit(train[FEAT], train["압축강도"])
p_tr, p_te = ann.predict(train[FEAT]), ann.predict(test[FEAT])
print(f"학습 R² {r2_score(train['압축강도'], p_tr):.3f} | 테스트 R² {r2_score(test['압축강도'], p_te):.3f}, "
      f"MAE {mean_absolute_error(test['압축강도'], p_te):.2f} MPa")

# 4) 오차 폭 σ (학습 데이터의 교차검증 예측 오차로 계산)
oof = cross_val_predict(ann, train[FEAT], train["압축강도"], groups=train["배합번호"], cv=GroupKFold(5))
res = np.abs(train["압축강도"].values - oof)
sig = LinearRegression().fit(np.c_[oof, np.log(train["재령"])], res)
c0, (c1, c2) = sig.intercept_, sig.coef_

def sigma(mu, age):
    return max(2.0, (c0 + c1 * mu + c2 * np.log(age)) * np.sqrt(np.pi / 2))

# 5) 비교용 공식: Abrams 법칙(물-결합재비) × ACI 209 재령 계수 (계수는 학습 데이터로 맞춤)
g = lambda t: t / (4.0 + 0.85 * t)
wb_tr = train["물"] / (train["시멘트"] + train["고로슬래그"] + train["플라이애시"])
(A, B), _ = curve_fit(lambda X, A, B: A / B ** X[0] * g(X[1]) / g(28.0),
                      (wb_tr.values, train["재령"].values), train["압축강도"].values, p0=[100, 10], maxfev=20000)

# 6) 예측 함수
def predict(시멘트, 고로슬래그, 플라이애시, 물, 고성능감수제, 굵은골재, 잔골재, 목표강도, 재령=28):
    x = pd.DataFrame([dict(시멘트=시멘트, 고로슬래그=고로슬래그, 플라이애시=플라이애시, 물=물, 고성능감수제=고성능감수제,
                           굵은골재=굵은골재, 잔골재=잔골재, 재령=float(재령))])
    mu = float(ann.predict(x[FEAT])[0])
    s = sigma(mu, 재령)
    p = 1 - norm.cdf((목표강도 - mu) / s)
    wb = 물 / (시멘트 + 고로슬래그 + 플라이애시)
    판정 = ("시험해 볼 가치가 높음" if p >= 0.8 else "가능성 있음 · 배합 조정 검토" if p >= 0.5
            else "가능성 낮음 · 배합 수정 권장" if p >= 0.2 else "달성 어려움")
    print(f"목표 {목표강도} MPa 이상 확률: {100 * p:.1f}%  ({판정})")
    print(f"  ANN 예측 강도: {mu:.1f} ± {s:.1f} MPa (재령 {재령}일)")
    print(f"  이 배합을 공식(Abrams·ACI 209)으로 계산하면: {A / B ** wb * g(재령) / g(28.0):.1f} MPa  | W/B {wb:.3f}")
    return p

# 7) 예시 — 숫자를 바꿔서 실행해 보세요 (재료 단위: kg/m³)
predict(시멘트=350, 고로슬래그=0, 플라이애시=0, 물=180, 고성능감수제=0, 굵은골재=1000, 잔골재=780, 목표강도=24, 재령=28)
