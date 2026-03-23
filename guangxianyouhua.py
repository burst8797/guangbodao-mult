import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无GUI后端, 如果你有GUI环境可以注释掉这行
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_absolute_error
import warnings
import time

warnings.filterwarnings("ignore")
np.random.seed(42)


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(28)
DEVICE = torch.device("cuda")


from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.termination import get_termination


print("=" * 70)
print(" 步骤 0: 加载数据")
print("=" * 70)


FILE1 = "data_13D_70000_combined.csv"
FILE2 = "data_13D_big_SIM_CLEAN_20COL_V2.csv"

df1 = pd.read_csv(FILE1)
df2 = pd.read_csv(FILE2)


MODE_FEATURES = ["a [um]", "d [um]", "w [um]", "rt [um]",
                 "delta1", "delta2", "delta3"]
REG_FEATURES  = ["a [um]", "d [um]", "w [um]", "rt [um]",
                 "delta1", "delta2", "delta3",
                 "c1", "c2", "c3", "r1 [um]", "r2 [um]", "r3 [um]"]
TARGETS       = ["G [dB]", "DMG [dB]"]


sim_cols = ["Sim_2ji", "Sim_3ji", "Sim_4ji", "Sim_5ji", "Sim_6ji"]
mode_map = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6}
df2["num_modes"] = df2[sim_cols].values.argmax(axis=1)
df2["num_modes"] = df2["num_modes"].map(mode_map)


df_cls = pd.concat([
    df1[MODE_FEATURES + ["num_modes"]],
    df2[MODE_FEATURES + ["num_modes"]]
], ignore_index=True).dropna()

df_reg = pd.concat([
    df1[REG_FEATURES + TARGETS],
    df2[REG_FEATURES + TARGETS]
], ignore_index=True).dropna()

print(f"分类数据: {df_cls.shape[0]} 条  |  模式分布:")
print(df_cls["num_modes"].value_counts().sort_index().to_string())
print(f"回归数据: {df_reg.shape[0]} 条")
print(f"G  范围: [{df_reg['G [dB]'].min():.2f}, {df_reg['G [dB]'].max():.2f}]")
print(f"DMG范围: [{df_reg['DMG [dB]'].min():.4f}, {df_reg['DMG [dB]'].max():.4f}]")

VAR_BOUNDS = {}
for col in REG_FEATURES:
    VAR_BOUNDS[col] = (float(df_reg[col].min()), float(df_reg[col].max()))
print("\n变量范围:")
for k, v in VAR_BOUNDS.items():
    print(f"  {k:12s}: [{v[0]:.6g}, {v[1]:.6g}]")



class TabularTransformer(nn.Module):

    def __init__(self, n_features, d_model=64, n_heads=4, n_layers=3,
                 d_ff=128, dropout=0.1, output_dim=1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        
        self.feature_embeddings = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(n_features)
        ])
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
       
        self.pos_encoding = nn.Parameter(
            torch.randn(1, n_features + 1, d_model) * 0.02
        )
        self.input_norm = nn.LayerNorm(d_model)

       
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

      
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, output_dim),
        )

    def forward(self, x):
        """x: (batch, n_features)"""
        B = x.size(0)
       
        tokens = []
        for i in range(self.n_features):
            tokens.append(self.feature_embeddings[i](x[:, i : i + 1]))
        tokens = torch.stack(tokens, dim=1)  # (B, n_features, d_model)

        
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, n_features+1, d_model)

        
        tokens = self.input_norm(tokens + self.pos_encoding)

       
        encoded = self.encoder(tokens)

        return self.head(encoded[:, 0, :])



def prepare_cls_data(df, features, target, test_size=0.2):
   
    X = df[features].values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df[target].values)

    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    return X_tr, X_te, y_tr, y_te, scaler, le


def prepare_reg_data(df, features, targets, test_size=0.2):
    
    X = df[features].values.astype(np.float32)
    y = df[targets].values.astype(np.float32)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X = scaler_X.fit_transform(X).astype(np.float32)
    y = scaler_y.fit_transform(y).astype(np.float32)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    return X_tr, X_te, y_tr, y_te, scaler_X, scaler_y


def train_model(model, X_train, y_train, X_val, y_val,
                task="classification", epochs=400, batch_size=512, lr=1e-3):
   
    model.to(DEVICE)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=(DEVICE.type == "cuda"))

    criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    patience = 10
    wait = 0

    for epoch in range(epochs):
        # ── 训练 ──
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if task == "classification":
                yb = yb.long()
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        scheduler.step()

        avg_train = total_loss / len(X_train)

        # ── 验证 ──
        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val).to(DEVICE)
            yv = torch.tensor(y_val).to(DEVICE)
            if task == "classification":
                yv = yv.long()
            val_loss = criterion(model(xv), yv).item()

        history["train_loss"].append(avg_train)
        history["val_loss"].append(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {avg_train:.5f} | Val: {val_loss:.5f}")

        if wait >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    return model, history



print("\n" + "=" * 70)
print(" 步骤 1: 训练 Transformer 分类器 (num_modes)")
print("=" * 70)

X_cls_tr, X_cls_te, y_cls_tr, y_cls_te, scaler_cls, label_enc = \
    prepare_cls_data(df_cls, MODE_FEATURES, "num_modes")

n_classes = len(label_enc.classes_)
print(f"类别: {label_enc.classes_}  ({n_classes} 类)")
print(f"训练集: {X_cls_tr.shape[0]}  |  测试集: {X_cls_te.shape[0]}")

cls_model = TabularTransformer(
    n_features=len(MODE_FEATURES),
    d_model=64, n_heads=4, n_layers=3, d_ff=128,
    dropout=0.1, output_dim=n_classes,
)
print(f"分类模型参数量: {sum(p.numel() for p in cls_model.parameters()):,}")

t0 = time.time()
cls_model, cls_hist = train_model(
    cls_model, X_cls_tr, y_cls_tr, X_cls_te, y_cls_te,
    task="classification", epochs=400, batch_size=1024, lr=1e-3,
)
print(f"训练用时: {time.time()-t0:.1f}s")

# 评估
cls_model.eval()
with torch.no_grad():
    preds_cls = cls_model(
        torch.tensor(X_cls_te).to(DEVICE)
    ).argmax(dim=1).cpu().numpy()
acc = accuracy_score(y_cls_te, preds_cls)
print(f"\n分类准确率: {acc:.4f}")
print(classification_report(
    y_cls_te, preds_cls,
    target_names=[str(c) for c in label_enc.classes_]
))



print("=" * 70)
print(" 步骤 2: 训练 Transformer 回归器 (G [dB], DMG [dB])")
print("=" * 70)

X_reg_tr, X_reg_te, y_reg_tr, y_reg_te, scaler_reg_X, scaler_reg_y = \
    prepare_reg_data(df_reg, REG_FEATURES, TARGETS)

print(f"训练集: {X_reg_tr.shape[0]}  |  测试集: {X_reg_te.shape[0]}")

reg_model = TabularTransformer(
    n_features=len(REG_FEATURES),
    d_model=64, n_heads=4, n_layers=3, d_ff=128,
    dropout=0.1, output_dim=2,
)
print(f"回归模型参数量: {sum(p.numel() for p in reg_model.parameters()):,}")

t0 = time.time()
reg_model, reg_hist = train_model(
    reg_model, X_reg_tr, y_reg_tr, X_reg_te, y_reg_te,
    task="regression", epochs=400, batch_size=1024, lr=1e-3,
)
print(f"训练用时: {time.time()-t0:.1f}s")


reg_model.eval()
with torch.no_grad():
    preds_reg = reg_model(
        torch.tensor(X_reg_te).to(DEVICE)
    ).cpu().numpy()
preds_orig = scaler_reg_y.inverse_transform(preds_reg)
y_orig = scaler_reg_y.inverse_transform(y_reg_te)

for i, name in enumerate(TARGETS):
    r2 = r2_score(y_orig[:, i], preds_orig[:, i])
    mae = mean_absolute_error(y_orig[:, i], preds_orig[:, i])
    print(f"  {name}: R² = {r2:.4f}, MAE = {mae:.4f}")


print("\n" + "=" * 70)
print(" 步骤 3: NSGA-III 多目标优化 (最大化G, 最小化DMG)")
print("=" * 70)


class PhotonicOptProblem(Problem):
 
    def __init__(self, reg_model, cls_model,
                 scaler_reg_X, scaler_reg_y, scaler_cls, label_enc,
                 var_bounds, target_mode=4):
        xl = np.array([var_bounds[c][0] for c in REG_FEATURES])
        xu = np.array([var_bounds[c][1] for c in REG_FEATURES])

        super().__init__(n_var=13, n_obj=2, n_ieq_constr=1, xl=xl, xu=xu)

        self.reg_model = reg_model
        self.cls_model = cls_model
        self.scaler_reg_X = scaler_reg_X
        self.scaler_reg_y = scaler_reg_y
        self.scaler_cls = scaler_cls
        self.label_enc = label_enc
        self.target_mode = target_mode
        self.target_idx = list(label_enc.classes_).index(target_mode)

    def _evaluate(self, X, out, *args, **kwargs):
        N = X.shape[0]

        
        X_sc = self.scaler_reg_X.transform(X.astype(np.float32))
        with torch.no_grad():
            pred = self.reg_model(
                torch.tensor(X_sc, dtype=torch.float32).to(DEVICE)
            ).cpu().numpy()
        pred_real = self.scaler_reg_y.inverse_transform(pred)
        G   = pred_real[:, 0]
        DMG = pred_real[:, 1]

        X_mode = X[:, :7]  
        X_mode_sc = self.scaler_cls.transform(X_mode.astype(np.float32))
        with torch.no_grad():
            logits = self.cls_model(
                torch.tensor(X_mode_sc, dtype=torch.float32).to(DEVICE)
            ).cpu().numpy()
    
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        target_prob = probs[:, self.target_idx]

      
        out["F"] = np.column_stack([-G, DMG])
       
        out["G"] = (0.5 - target_prob).reshape(-1, 1)



TARGET_MODE = 5  
print(f"目标模式数: {TARGET_MODE}")

problem = PhotonicOptProblem(
    reg_model=reg_model,
    cls_model=cls_model,
    scaler_reg_X=scaler_reg_X,
    scaler_reg_y=scaler_reg_y,
    scaler_cls=scaler_cls,
    label_enc=label_enc,
    var_bounds=VAR_BOUNDS,
    target_mode=TARGET_MODE,
)


ref_dirs = get_reference_directions("das-dennis", 2, n_partitions=30)

algorithm = NSGA3(
    ref_dirs=ref_dirs,
    pop_size=400,
    crossover=SBX(prob=0.9, eta=15),
    mutation=PM(eta=20),
)

termination = get_termination("n_gen", 150)

print("开始优化")
t0 = time.time()
result = minimize(
    problem, algorithm, termination,
    seed=28, verbose=True,
)
print(f"优化用时: {time.time()-t0:.1f}s")


F = result.F.copy()
X_opt = result.X.copy()
G_opt   = -F[:, 0]  
DMG_opt =  F[:, 1]

print(f"\nPareto 前沿解个数: {len(G_opt)}")
print(f"G   范围: [{G_opt.min():.4f}, {G_opt.max():.4f}] dB")
print(f"DMG 范围: [{DMG_opt.min():.4f}, {DMG_opt.max():.4f}] dB")


results_df = pd.DataFrame(X_opt, columns=REG_FEATURES)
results_df["G [dB]"]   = G_opt
results_df["DMG [dB]"] = DMG_opt


X_m = scaler_cls.transform(X_opt[:, :7].astype(np.float32))
with torch.no_grad():
    logits_p = cls_model(
        torch.tensor(X_m, dtype=torch.float32).to(DEVICE)
    ).cpu().numpy()
results_df["predicted_mode"] = label_enc.inverse_transform(logits_p.argmax(axis=1))

results_df = results_df.sort_values("G [dB]", ascending=False).reset_index(drop=True)

print("\n═══ Top 20 Pareto 最优解 (按 G 降序) ═══")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)
print(results_df.head(20).to_string(index=False))


G_n   = (G_opt   - G_opt.min())   / (G_opt.max()   - G_opt.min()   + 1e-12)
DMG_n = (DMG_opt - DMG_opt.min()) / (DMG_opt.max() - DMG_opt.min() + 1e-12)
dist  = np.sqrt((1 - G_n)**2 + DMG_n**2)
best  = dist.argmin()

print(f"\n═══ 最佳折中解 (距理想点最近) ═══")
print(f"G = {G_opt[best]:.4f} dB,  DMG = {DMG_opt[best]:.4f} dB")
print("设计参数:")
for i, col in enumerate(REG_FEATURES):
    print(f"  {col:12s} = {X_opt[best, i]:.6g}")



print("\n" + "=" * 70)
print(" 步骤 4: 生成可视化")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))


ax = axes[0, 0]
ax.plot(cls_hist["train_loss"], label="Train")
ax.plot(cls_hist["val_loss"],   label="Val")
ax.set_title("Mode Classifier Loss", fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(alpha=0.3)


ax = axes[0, 1]
ax.plot(reg_hist["train_loss"], label="Train")
ax.plot(reg_hist["val_loss"],   label="Val")
ax.set_title("G/DMG Regressor Loss", fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(alpha=0.3)


ax = axes[0, 2]
ax.scatter(y_orig[:, 0], preds_orig[:, 0], s=1, alpha=0.3, c="steelblue")
lim = [y_orig[:, 0].min(), y_orig[:, 0].max()]
ax.plot(lim, lim, "r--", lw=1.5)
ax.set_title("G [dB] Pred vs Actual", fontweight="bold")
ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.scatter(y_orig[:, 1], preds_orig[:, 1], s=1, alpha=0.3, c="coral")
lim = [0, min(y_orig[:, 1].max(), 15)]
ax.plot(lim, lim, "r--", lw=1.5)
ax.set_title("DMG [dB] Pred vs Actual", fontweight="bold")
ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.grid(alpha=0.3)


ax = axes[1, 1]
ax.scatter(G_opt, DMG_opt, s=30, c="mediumseagreen", edgecolors="k", lw=0.5)
ax.scatter(G_opt[best], DMG_opt[best], s=200, c="red", marker="*",
           edgecolors="k", lw=1, zorder=10, label="Best Compromise")
ax.set_title(f"Pareto Front (mode={TARGET_MODE})", fontweight="bold")
ax.set_xlabel("G [dB] (↑ better)"); ax.set_ylabel("DMG [dB] (↓ better)")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 2]
X_norm = (X_opt - X_opt.min(0)) / (X_opt.max(0) - X_opt.min(0) + 1e-12)
n_show = min(30, len(X_opt))
im = ax.imshow(X_norm[:n_show], aspect="auto", cmap="viridis")
ax.set_xticks(range(13))
ax.set_xticklabels([c.replace(" [um]", "") for c in REG_FEATURES],
                   rotation=45, ha="right", fontsize=8)
ax.set_title("Pareto Solutions (normalized)", fontweight="bold")
ax.set_ylabel("Solution #"); plt.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig("optimization_results.png", dpi=150, bbox_inches="tight")
print("已保存: optimization_results.png")

results_df.to_csv("pareto_solutions.csv", index=False)
print("已保存: pareto_solutions.csv")

torch.save({
    "cls_model_state": cls_model.state_dict(),
    "reg_model_state": reg_model.state_dict(),
    "scaler_cls":   scaler_cls,
    "scaler_reg_X": scaler_reg_X,
    "scaler_reg_y": scaler_reg_y,
    "label_enc":    label_enc,
    "var_bounds":   VAR_BOUNDS,
}, "trained_models.pth")
print("已保存模型: trained_models.pth")

print("\n" + "=" * 70)
print(" 全部完成!")
print("=" * 70)