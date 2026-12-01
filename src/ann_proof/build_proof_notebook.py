"""ANN_확인.ipynb: 계산기 모델이 인공신경망인지 사용자가 직접 확인하는 노트북"""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n"))); code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 이 모델이 정말 인공신경망(ANN)인지 직접 확인하기

Colab에서 **런타임 → 모두 실행**하면 아래를 차례로 확인합니다. 결과는 모두 이 노트북이 직접 계산한 값입니다.

| 단계 | 확인하는 것 |
|---|---|
| 1 | 데이터(UCI 1,030건)를 받아 **신경망을 처음부터 학습** |
| 2 | 신경망 구조: 입력 8 → 은닉 뉴런 64개(tanh) → 출력 1, 가중치 641개 |
| 3 | **학습 과정**: 반복할수록 오차가 줄고 정확도가 오르는 모습 (식이 정해져 있다면 학습이 필요 없음) |
| 4 | **신경망 계산을 손으로 재현**: 가중치 × 입력 → tanh → 합산이 모델 예측과 같은지 |
| 5 | **계산기 모델과 같은 신경망인지**: GitHub의 계산기 가중치와 여기서 학습한 가중치를 비교 |
| 6 | 선형식·공식과 다른지 (상호작용) |
""")
code(r"""
import io, zipfile, json, urllib.request, subprocess, sys, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
for pkg, mod in [("xlrd", "xlrd"), ("koreanize-matplotlib", "koreanize_matplotlib")]:
    try: __import__(mod)
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
try: import koreanize_matplotlib  # noqa: F401
except ImportError: pass
plt.rcParams["axes.unicode_minus"] = False
from sklearn.neural_network import MLPRegressor          # ← scikit-learn의 인공신경망 (다층 퍼셉트론)
from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
LOCAL_PATH = ""   # (선택) Concrete_Data.xls 경로. 비우면 UCI에서 내려받음
EXPORT_URL = "https://raw.githubusercontent.com/Hyun102-hub/Concrete-calculator/main/src/model_export.json"
""")
md("## 1. 데이터 받기와 신경망 학습 (계산기 모델과 같은 조건)")
code(r"""
if LOCAL_PATH:
    raw = pd.read_excel(LOCAL_PATH)
else:
    with urllib.request.urlopen("https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip", timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    raw = pd.read_excel(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(".xls")))))
N = ["시멘트", "고로슬래그", "플라이애시", "물", "고성능감수제", "굵은골재", "잔골재", "재령", "압축강도"]
raw.columns = N; F = N[:8]
raw["배합번호"] = raw.groupby(N[:7]).ngroup() + 1
tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=42).split(raw, groups=raw["배합번호"]))
train, test = raw.iloc[tr], raw.iloc[te]
print(f"데이터 {len(raw)}건 → 학습 {len(train)}건 / 테스트 {len(test)}건")

pre = ColumnTransformer([("재료", "passthrough", N[:7]), ("재령", FunctionTransformer(np.log), ["재령"])])
model = Pipeline([("pre", pre), ("scale", MinMaxScaler()),
                  ("mlp", MLPRegressor(hidden_layer_sizes=(64,), activation="tanh", alpha=1e-4, learning_rate_init=0.01,
                                       max_iter=5000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=50, random_state=42))])
model.fit(train[F], train["압축강도"])
mlp = model.named_steps["mlp"]
print("학습 완료:", type(mlp).__module__ + "." + type(mlp).__name__)
""")
md("## 2. 신경망 구조")
code(r"""
print("입력", mlp.n_features_in_, "개 → 은닉층", mlp.hidden_layer_sizes, "→ 출력", mlp.n_outputs_, "개 | 층 수", mlp.n_layers_)
print("활성화 함수:", mlp.activation, "| 출력층:", mlp.out_activation_, "| 학습 방법:", mlp.solver, "(역전파 + Adam)")
print("가중치 행렬:", [w.shape for w in mlp.coefs_], "편향:", [b.shape for b in mlp.intercepts_])
print("학습한 숫자 개수:", sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_))
print("입력→은닉 가중치 일부 (시멘트 → 뉴런 1~5):", np.round(mlp.coefs_[0][0, :5], 4))
""")
md(r"""
## 3. 학습 과정: 반복할수록 정확해지는가

같은 신경망을 1번씩 더 학습시키며 테스트 데이터 정확도(R²)를 기록합니다. **처음(학습 전, 무작위 가중치)에는 엉터리**이고, 반복할수록 정확해지면 데이터에서 배운다는 뜻입니다.
""")
code(r"""
net = MLPRegressor(hidden_layer_sizes=(64,), activation="tanh", alpha=1e-4, learning_rate_init=0.01, max_iter=1, warm_start=True, random_state=42)
pp = Pipeline([("pre", pre), ("scale", MinMaxScaler())]).fit(train[F])
Xtr, Xte = pp.transform(train[F]), pp.transform(test[F])
hist = []
for ep in range(1, 401):
    net.fit(Xtr, train["압축강도"])
    if ep in (1, 2, 5, 10, 20, 50, 100, 200, 400):
        hist.append({"반복 횟수": ep, "학습 오차(손실)": net.loss_, "테스트 R²": r2_score(test["압축강도"], net.predict(Xte))})
hist = pd.DataFrame(hist).round(3); display(hist)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(mlp.loss_curve_, color="#2a78d6"); ax[0].set_yscale("log"); ax[0].set_xlabel("반복 횟수 (epoch)"); ax[0].set_ylabel("학습 오차 (로그 눈금)"); ax[0].set_title("계산기 모델의 학습 오차가 줄어드는 과정")
ax[1].plot(hist["반복 횟수"], hist["테스트 R²"], "o-", color="#2a78d6"); ax[1].set_xscale("log"); ax[1].set_xlabel("반복 횟수 (로그 눈금)"); ax[1].set_ylabel("테스트 R²"); ax[1].set_title("반복할수록 정확해짐")
plt.tight_layout(); plt.show()
""")
md(r"""
## 4. 신경망 계산을 손으로 재현

모델의 `predict()`를 쓰지 않고, 가중치만 꺼내서 신경망 계산을 직접 합니다.

> 예측 = Σ( tanh( 정규화 입력 · W1 + b1 ) × W2 ) + b2
""")
code(r"""
mix = pd.DataFrame([dict(시멘트=350, 고로슬래그=0, 플라이애시=0, 물=180, 고성능감수제=0, 굵은골재=1000, 잔골재=780, 재령=28.0)])
x = model.named_steps["scale"].transform(model.named_steps["pre"].transform(mix))      # 정규화 입력 (재령은 ln)
hidden = np.tanh(x @ mlp.coefs_[0] + mlp.intercepts_[0])                              # 은닉 뉴런 64개
manual = float((hidden @ mlp.coefs_[1] + mlp.intercepts_[1]).ravel()[0])                           # 출력
print(f"손으로 계산한 신경망: {manual:.6f} MPa")
print(f"model.predict() 결과: {float(model.predict(mix)[0]):.6f} MPa")
print("은닉 뉴런 64개 값 (일부):", np.round(hidden[0, :8], 3))
""")
md(r"""
## 5. 계산기 모델과 같은 신경망인가

GitHub에 올라가 있는 계산기 모델 파일(`model_export.json`)의 가중치를 내려받아, 방금 학습한 신경망의 가중치와 비교합니다. **차이가 0이면 계산기가 바로 이 신경망입니다.**
""")
code(r"""
with urllib.request.urlopen(EXPORT_URL, timeout=60) as r:
    ex = json.loads(r.read().decode("utf-8"))
W1, W2 = (np.array(c) for c in ex["reg"]["coefs"]); b1, b2 = (np.array(b) for b in ex["reg"]["intercepts"])
print("계산기 가중치 크기:", W1.shape, W2.shape, "| 활성화:", ex["reg"]["activation"])
diff = max(np.abs(W1 - mlp.coefs_[0]).max(), np.abs(W2 - mlp.coefs_[1]).max(), np.abs(b1 - mlp.intercepts_[0]).max(), np.abs(b2 - mlp.intercepts_[1]).max())
print(f"여기서 학습한 가중치와 계산기 가중치의 최대 차이: {diff:.2e}")
print("→ 같은 신경망" if diff < 1e-6 else "→ 다름 (라이브러리 버전 차이로 학습 결과가 조금 다를 수 있음)")
""")
md(r"""
## 6. 선형식·공식과 다른가

- 같은 데이터로 **선형식**(입력의 가중합)을 만들면 정확도가 얼마인지 비교합니다.
- **상호작용**: 물을 늘렸을 때 강도 변화가 시멘트 양에 따라 다르면, 하나의 정해진 식이 아니라 신경망이 배운 비선형 관계입니다.
""")
code(r"""
lin = Pipeline([("pre", pre), ("scale", MinMaxScaler()), ("lr", LinearRegression())]).fit(train[F], train["압축강도"])
print(f"테스트 R² — 신경망 {r2_score(test['압축강도'], model.predict(test[F])):.3f} vs 선형식 {r2_score(test['압축강도'], lin.predict(test[F])):.3f}")
base = dict(시멘트=0, 고로슬래그=0, 플라이애시=0, 물=180, 고성능감수제=0, 굵은골재=1000, 잔골재=780, 재령=28.0)
for c in (200, 450):
    a = pd.DataFrame([{**base, "시멘트": c, "물": 170}, {**base, "시멘트": c, "물": 190}])
    p = model.predict(a[F]); q = lin.predict(a[F])
    print(f"시멘트 {c} kg에서 물 170→190 kg: 신경망 {p[1] - p[0]:+.2f} MPa / 선형식 {q[1] - q[0]:+.2f} MPa")
""")
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, "/home/user/concrete_strength/ann_proof/ANN_확인.ipynb"); print("written", len(C))
