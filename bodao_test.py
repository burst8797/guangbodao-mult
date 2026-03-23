import mph
import os
import time
import numpy as np
import itertools
import random
import csv
import matlab.engine
import jpype
import pandas as pd
import shutil
import sys
from scipy.interpolate import RegularGridInterpolator

# ================= 1. 配置路径与参数，自行修改 =================
BASE_PATH = r"E:\vscode working"
MODEL_PATH_SIGNAL = os.path.join(BASE_PATH, "bodao_diaoyong_n.mph")
MODEL_PATH_PUMP = os.path.join(BASE_PATH, "bodao_diaoyong_p_n.mph")
TEMP_DIR = os.path.join(BASE_PATH, "Temp_Runtime_Files")
RESULT_FILE_MAIN = os.path.join(BASE_PATH, "Final_Results_Clean.csv")

TARGET_VALID_SAMPLES = 5  # 目标有效样本数，自行修改

SIMILARITY_THRESHOLD = 0.6
GRID_RES = 100
GRID_LIMIT_UM = 3.5

REF_FILES_MAP = {
    "LP01": "LP01_jizhun.csv",
    "LP11a": "LP11a_jizhun.csv",
    "LP11b": "LP11b_jizhun.csv",
    "LP21b": "LP21b_jizhun.csv",
    "LP21a": "LP21a_jizhun.csv",
    "LP02": "LP02_jizhun.csv"
}

SEARCH_INDICES = {
    "LP01": [16, 15],
    "LP11a": [14, 13],
    "LP11b": [12, 11],
    "LP21b": [10, 9],
    "LP21a": [8, 7],
    "LP02": [6, 5]
}

# 参数范围,自行修改
RANGE_A = np.arange(1.0, 6.5 + 1e-9, 0.25)
RANGE_B = np.arange(1.0, 6.5 + 1e-9, 0.25)
RANGE_N = np.arange(1.56, 1.58 + 1e-9, 0.002)
RANGE_GRAT1 = np.arange(0.2, 1.0 + 1e-9, 0.1)
RANGE_GRAT2 = np.arange(0.2, 1.0 + 1e-9, 0.1)

EXPORT_NODE_TAG = "data1"
PUMP_INT_TAG = "int1"
SIG_INT_TAG = "int1"
NEFF_TAG = "gev1"

# ================= 2. 辅助函数 =================
grid_linspace = np.linspace(-GRID_LIMIT_UM, GRID_LIMIT_UM, GRID_RES)
std_grid_y, std_grid_x = np.meshgrid(grid_linspace, grid_linspace, indexing='ij')


def parse_coordinate_line(line):
    vals = []
    parts = line.strip().split(',')
    for p in parts:
        p = p.strip()
        if not p: continue
        try:
            vals.append(float(p))
        except ValueError:
            continue
    return np.array(vals)


def load_comsol_grid_data(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            if len(lines) < 14: return None
            x_coords = parse_coordinate_line(lines[9])
            y_coords = parse_coordinate_line(lines[10])
            if len(x_coords) == 0 or len(y_coords) == 0: return None

        df = pd.read_csv(filepath, skiprows=13, header=None, encoding='utf-8')
        data_matrix = df.values
        if data_matrix.shape != (len(y_coords), len(x_coords)):
            if data_matrix.T.shape == (len(y_coords), len(x_coords)):
                data_matrix = data_matrix.T
            else:
                return None
        interp_func = RegularGridInterpolator((y_coords, x_coords), data_matrix, bounds_error=False, fill_value=0)
        pts = np.column_stack((std_grid_y.ravel(), std_grid_x.ravel()))
        interpolated = interp_func(pts).reshape(GRID_RES, GRID_RES)
        return np.abs(np.nan_to_num(interpolated))
    except Exception:
        return None


def calculate_similarity(ref_grid, target_grid, ref_rot90):
    if target_grid is None or ref_grid is None: return 0.0
    vec_t = target_grid.ravel()
    norm_t = np.linalg.norm(vec_t)
    if norm_t == 0: return 0.0
    vec_t = vec_t / norm_t
    sim_orig = np.dot(ref_grid.ravel(), vec_t)
    sim_rot = np.dot(ref_rot90.ravel(), vec_t)
    return max(sim_orig, sim_rot)


def load_all_references():
    refs = {}
    for mode, fname in REF_FILES_MAP.items():
        fpath = os.path.join(BASE_PATH, fname)
        if os.path.exists(fpath):
            grid = load_comsol_grid_data(fpath)
            if grid is not None:
                norm_val = np.linalg.norm(grid)
                if norm_val > 0: grid /= norm_val
                refs[mode] = {'orig': grid, 'rot90': np.rot90(grid)}
    return refs


# ================= 3. 主程序 =================
def run_strict_filtering_mode():
    if os.path.exists(TEMP_DIR):
        try:
            shutil.rmtree(TEMP_DIR)
        except:
            pass
    os.makedirs(TEMP_DIR, exist_ok=True)

    base_headers = ['SampleID', 'a', 'b', 'n1', 'n2', 'n3', 'g1', 'g2']
    neff_headers = ['neff_LP01', 'neff_LP11a', 'neff_LP11b', 'neff_LP21b', 'neff_LP21a', 'neff_LP02']
    fill_headers = ['Fill_LP01', 'Fill_LP11a', 'Fill_LP11b', 'Fill_LP21b', 'Fill_LP21a', 'Fill_LP02']
    stats_headers = ['Avg_Fill', 'Diff_Fill']

    if not os.path.exists(RESULT_FILE_MAIN):
        with open(RESULT_FILE_MAIN, 'w', newline='') as f:
            csv.writer(f).writerow(base_headers + neff_headers + fill_headers + stats_headers)

    ref_data = load_all_references()
    if not ref_data:
        print("❌ 错误：未找到基准文件。")
        return

    print("正在启动 MATLAB 引擎...")
    eng = matlab.engine.start_matlab()
    eng.addpath(BASE_PATH, nargout=0)
    print("正在启动 COMSOL 客户端...")
    client = mph.start(cores=None)
    model_sig = client.load(MODEL_PATH_SIGNAL)
    model_pmp = client.load(MODEL_PATH_PUMP)

    try:
        int_node_p = model_pmp.java.result().numerical(PUMP_INT_TAG)
        int_node_p.set("looplevelinput", "manualindices")
        int_node_p.set("looplevelindices", jpype.JArray(jpype.JInt)([4]))
        try:
            node_neff_p = model_pmp.java.result().numerical(NEFF_TAG)
            node_neff_p.set("looplevelinput", "manualindices")
            has_pump_neff = True
        except:
            has_pump_neff = False

        int_node_s = model_sig.java.result().numerical(SIG_INT_TAG)
        int_node_s.set("looplevelinput", "manualindices")
        node_neff_s = model_sig.java.result().numerical(NEFF_TAG)
        node_neff_s.set("looplevelinput", "manualindices")
    except Exception as e:
        print(f"配置错误: {e}")
        return

    valid_count = 0
    total_attempts = 0

    domain_groups_sig = [[5], [4], [3, 4, 5], [1, 2, 3, 4, 5]]
    domain_groups_pmp = [[3, 4, 5], [1, 2, 3, 4, 5]]
    ordered_modes = ["LP01", "LP11a", "LP11b", "LP21b", "LP21a", "LP02"]
    temp_check_csv = os.path.join(TEMP_DIR, "temp_similarity_check.csv")

    print(f"\n=== 开始严格过滤采样 (目标: {TARGET_VALID_SAMPLES}) ===")
    print(">>> 只有同时也通过 [相似度 > 0.6] 和 [数据有效性检查] 的样本才会被保存。")

    try:
        while valid_count < TARGET_VALID_SAMPLES:
            total_attempts += 1

            # 随机参数取样
            valid_n = list(itertools.combinations(RANGE_N, 3))
            a = np.random.choice(RANGE_A);
            b = np.random.choice(RANGE_B)
            while b >= a: a = np.random.choice(RANGE_A); b = np.random.choice(RANGE_B)
            nt = random.choice(valid_n)
            g1 = np.random.choice(RANGE_GRAT1);
            g2 = np.random.choice(RANGE_GRAT2)

            sys.stdout.write(
                f"\r>> [Try {total_attempts}] 已收集: {valid_count}/{TARGET_VALID_SAMPLES} | 正在计算: a={a}, b={b}...")
            sys.stdout.flush()

            try:
                for m in [model_sig, model_pmp]:
                    m.parameter('a', f"{a}[um]");
                    m.parameter('b', f"{b}[um]")
                    m.parameter('n1', nt[0]);
                    m.parameter('n2', nt[1]);
                    m.parameter('n3', nt[2])
                    m.solve(m.studies()[0])

                final_indices = {}
                is_valid = True

                modes_to_check = ["LP01", "LP11a", "LP11b", "LP21b", "LP21a", "LP02"]

                for mode in modes_to_check:
                    candidates = SEARCH_INDICES.get(mode, [])
                    best_idx = -1
                    max_score = -1.0

                    if mode not in ref_data:
                        is_valid = False
                        break
                    else:
                        for idx in candidates:
                            try:
                                if os.path.exists(temp_check_csv): os.remove(temp_check_csv)
                                model_sig.java.result().export(EXPORT_NODE_TAG).set('solnum', float(idx))
                                model_sig.java.result().export(EXPORT_NODE_TAG).set('filename', temp_check_csv)
                                model_sig.java.result().export(EXPORT_NODE_TAG).run()
                            except:
                                pass

                            score = 0.0
                            if os.path.exists(temp_check_csv):
                                grid = load_comsol_grid_data(temp_check_csv)
                                if grid is not None and np.sum(grid) > 0:
                                    score = calculate_similarity(ref_data[mode]['orig'], grid, ref_data[mode]['rot90'])

                            if score > max_score:
                                max_score = score
                                best_idx = idx

                        if max_score >= SIMILARITY_THRESHOLD:
                            final_indices[mode] = best_idx
                        else:
                            is_valid = False
                            break

                if not is_valid:
                    try:
                        model_sig.java.sol(model_sig.solutions()[0]).clearSolution()
                        model_pmp.java.sol(model_pmp.solutions()[0]).clearSolution()
                    except:
                        pass
                    continue

                matlab_paths = []
                sig_int_vals = []
                python_neff_vals = []

                for mode in ordered_modes:
                    idx = final_indices[mode]
                    fname = f"temp_runtime_signal_{mode}.csv"
                    fpath = os.path.join(TEMP_DIR, fname)

                    model_sig.java.result().export(EXPORT_NODE_TAG).set('solnum', float(idx))
                    model_sig.java.result().export(EXPORT_NODE_TAG).set('filename', fpath)
                    model_sig.java.result().export(EXPORT_NODE_TAG).run()
                    matlab_paths.append(fpath)

                    int_node_s.set("looplevelindices", jpype.JArray(jpype.JInt)([int(idx)]))
                    mode_ints = []
                    for grp in domain_groups_sig:
                        int_node_s.selection().set(jpype.JArray(jpype.JInt)(grp))
                        res = int_node_s.getReal()
                        mode_ints.append(res[0][0] if res else 0.0)
                    sig_int_vals.append(mode_ints)

                    node_neff_s.set("looplevelindices", jpype.JArray(jpype.JInt)([int(idx)]))
                    res_neff = node_neff_s.getReal()
                    val_neff = res_neff[0][0] if res_neff else 0.0

                    if val_neff < 1.0:
                        is_valid = False
                    python_neff_vals.append(val_neff)

                if not is_valid:
                    continue

                fname_p = "temp_runtime_pump.csv"
                fpath_p = os.path.join(TEMP_DIR, fname_p)
                model_pmp.java.result().export(EXPORT_NODE_TAG).set('solnum', float(4))
                model_pmp.java.result().export(EXPORT_NODE_TAG).set('filename', fpath_p)
                model_pmp.java.result().export(EXPORT_NODE_TAG).run()
                matlab_paths.append(fpath_p)

                pump_int_vals = []
                for grp in domain_groups_pmp:
                    int_node_p.selection().set(jpype.JArray(jpype.JInt)(grp))
                    res = int_node_p.getReal()
                    pump_int_vals.append(res[0][0] if res else 0.0)
                if len(pump_int_vals) < 2: pump_int_vals.extend([0.0] * (2 - len(pump_int_vals)))

                res = eng.bodao_g_test(
                    matlab_paths, matlab.double([a, b]), matlab.double([g1, g2]),
                    matlab.double(pump_int_vals), matlab.double(sig_int_vals), nargout=4
                )
                _, tsions_mat, avg_fill, diff_fill = res
                tsion_list = [t[0] for t in tsions_mat]

                if np.isnan(avg_fill) or np.isnan(diff_fill):
                    is_valid = False

                if not is_valid:
                    continue

                valid_count += 1

                sys.stdout.write(
                    f"\r>> [Try {total_attempts}] 已收集: {valid_count}/{TARGET_VALID_SAMPLES} |  样本 {valid_count} 保存成功            ")
                sys.stdout.flush()

                row_data = [valid_count, a, b, nt[0], nt[1], nt[2], g1, g2] + \
                           python_neff_vals + tsion_list + [avg_fill, diff_fill]

                with open(RESULT_FILE_MAIN, 'a', newline='') as f:
                    csv.writer(f).writerow(row_data)

                try:
                    model_sig.java.sol(model_sig.solutions()[0]).clearSolution()
                    model_pmp.java.sol(model_pmp.solutions()[0]).clearSolution()
                except:
                    pass

            except Exception as e:
                try:
                    model_sig.java.sol(model_sig.solutions()[0]).clearSolution()
                except:
                    pass
                continue

    finally:
        sys.stdout.write("\n")
        print("-" * 60)
        print("正在关闭连接...")
        try:
            eng.quit()
        except:
            pass
        try:
            if client: client.disconnect()
        except:
            pass
        print(f"采样结束。最终有效样本数: {valid_count}。结果已保存至: {RESULT_FILE_MAIN}")


if __name__ == "__main__":
    run_strict_filtering_mode()