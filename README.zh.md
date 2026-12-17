# Operation LegacyFlow（中文參考版）

[英文主文件](README.md) · [排行榜](https://hkust-asc.github.io/ws26-02-perf-challenge/)

請改寫 `solution.py` 的 `solve`，在兩個輸出均符合誤差要求下，盡量縮短 `legacy_sim.py` 的執行時間。這是 HKUST ASC27 的個人挑戰。想參賽的同學，包括已組隊者，都要在 **2026 年 12 月 27 日星期日香港時間 00:00 前**提交 PR。鼓勵使用 AI 和現成函式庫，但你需要能解釋自己的修改。

## 從這裡開始

1. **第一次使用集群？** 按照[集群指南](CLUSTER_GUIDE.zh.md)第 1、2 節申請帳號，設定 `ssh asc-lab`。
2. **已經登入？** 跟著[集群快速開始](#集群快速開始)跑第一個 Slurm 作業。看到兩行 `PASS` 後，再修改 `solution.py`。
3. 先看[規則與評測環境](#規則與評測環境)，再按[繳交方式](#繳交方式pull-request)提交作品。

## 物理背景

想像每顆粒子都是薄板上的熱源。粒子先比較彼此的特徵，決定各自注入多少能量。同一格的能量會累加。接著，每格與上下左右四格交換能量，也會根據自身數值產生反應。薄板的對邊相連。這是教學用的合成工作負載，並非物理熱傳模型。

延伸閱讀：[GROMACS 的 Particle Mesh Ewald](https://manual.gromacs.org/current/reference-manual/functions/long-range-electrostatics.html) 使用 FFT 處理長程靜電作用。本題不用 FFT。

## 函式介面與 `float64` 數學規格

請維持 [solution.py](solution.py) 中 `solve` 的簽章與回傳型別不變。

```python
def solve(P, M, grid, coords, steps, dt) -> tuple[np.ndarray, np.ndarray]:
    ...
    return final_grid, energy
```

### 輸入與輸出

共有 N 顆粒子，每顆有 D 個特徵，以及一組在 H 行、W 列網格上的座標。兩個輸出都要回傳 NumPy 陣列。

```text
輸入         形狀      型別      用途
P            (N, D)    float64   粒子特徵
M            (D, D)    float64   交互作用矩陣
grid         (H, W)    float64   初始場
coords       (N, 2)    int64     每顆粒子的座標（行、列）
steps        scalar    int       更新次數，steps >= 0
dt           scalar    float     每次更新的時間間隔

輸出         形狀      型別      用途
final_grid   (H, W)    float64   完成所有更新後的場
energy       (N,)      float64   每顆粒子注入的能量
```

以下虛擬碼說明 [legacy_sim.py](legacy_sim.py) 的 FP64 參考計算。

### 1. 計算粒子能量

每顆粒子都會跟所有粒子比較特徵，包括自己。對分數矩陣的每一行分別計算 softmax。

```text
S[i, j]   = sum_{a,b}(P[i, a] * M[a, b] * P[j, b]) / sqrt(D)
A[i, :]   = softmax(S[i, :])
U[i, d]   = sum_j(A[i, j] * P[j, d])
energy[i] = sum_d(U[i, d]^2)
```

### 2. 將能量累加到網格

座標範圍為 `0 <= r < H`、`0 <= c < W`。多顆粒子落在同一格時，必須累加**每一顆**的能量。

```text
current = copy(grid)
for each particle i:
    r, c = coords[i]
    current[r, c] += energy[i]
```

### 3. 以週期性五點差分更新網格

共更新 `steps` 輪。每輪都從上一輪的網格讀取所有數值，超出邊界時繞到對邊。若更新次數為零，直接回傳第 2 步的網格。

```text
repeat steps times:
    next_grid = new array of shape (H, W)
    for each cell (r, c):
        center = current[r, c]
        up     = current[(r - 1) % H, c]
        down   = current[(r + 1) % H, c]
        left   = current[r, (c - 1) % W]
        right  = current[r, (c + 1) % W]

        lap = up + down + left + right - 4.0 * center
        rhs = 0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center)
        next_grid[r, c] = center + dt * rhs

    current = next_grid
final_grid = current
```

### 誤差檢查

兩個輸出的每個元素都必須是有限值，並符合以下條件。

```text
abs(got - ref) <= 1e-6 + 1e-5 * abs(ref)
```

參考值為零時，允許誤差是 `1e-6`。評測報告中的最大絕對誤差和最大相對誤差只供診斷。

## 集群快速開始

在自己的電腦執行 `ssh asc-lab` 登入 `slurm-head`。登入節點只用來編輯和提交作業。Slurm 負責排隊和分配資源，`srun` 在計算節點 `slurm-cn01` 或 `slurm-cn02` 開啟互動終端。只在計算節點編譯和測試。三台機器共用家目錄。

1. 首次複製共享起始檔案（若家目錄尚未有 `~/ws26-02-perf-challenge`）：

```bash
cp -R /shared/ws26-02-perf-challenge "$HOME/"
cd ~/ws26-02-perf-challenge
```

2. 開啟互動式 GPU 計算終端、載入模組並執行基準 demo：

```bash
srun --partition=gpu --gpus-per-node=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
module load python/3.12-sci
python3 eval.py --suite demo
exit
```

3. 確認看到兩個 `PASS`，以 `nano solution.py` 修改。原版跑完整測試太慢，先優化再從登入節點提交背景作業：

```bash
job=$(sbatch --parsable run_slurm.sh)
squeue -j "$job"
cat "slurm-$job.out"
```

`PD` 是排隊中，`R` 是執行中。作業離開佇列後再讀取輸出檔。用 `scancel "$job"` 取消作業。互動終端則用 `python3 eval.py --suite public --trials 5`。用 `module avail` 查看軟件，`module load` 選擇當前環境。`run_slurm.sh` 另讀根目錄的 `modules.txt`，每行一個模組：`python/3.12-sci`（預設）或 `pytorch/2.6-cu124`，選填 `gcc/13` 及／或 `cuda/12.4`。申請一張 GPU 用 `--gpus-per-node=1`，每個任務一張用 `--ntasks=1 --gpus-per-task=1`。

## 規則與評測環境

- 可用 NumPy、SciPy、Numba、PyTorch、BLAS、C/C++、OpenMP 或針對 Tesla V100 `sm_70` 的 CUDA。請確認程式使用指定模組就能執行，無需下載。
- **選填編譯腳本：** 若需編譯原生程式碼，請將編譯指令寫在 `build.sh`；`eval.py` 會在匯入 `solution.py` 前自動執行它。
- **誠信規範：** 嚴禁修改 `legacy_sim.py`、`spec.py` 或 `eval.py`，亦不得寫死輸入維度、快取輸出結果或存取評測私有路徑。
- 正式評測使用一張 Tesla V100 PCIe 32 GB、4 vCPU 和 8 GB RAM，限時 15 分鐘。`solve` 計時包含資料傳輸和同步，不含編譯及匯入。
- **計分方式。** 各組工作負載預熱後，用新輸入跑三輪。每輪將三組工作負載的實際耗時相加，涵蓋注意力計算、擴散和重複寫入同一網格。取三輪總耗時的中位數排名，越低越好。所有輸出都須通過驗證，包括預熱。
- **參考成績。** 在正式評測中，Optimized CUDA（混合精度）為 **87.62 ms**，PyTorch CUDA 為 **559.33 ms**，NumPy 為 **44,301.50 ms**。[排行榜](https://hkust-asc.github.io/ws26-02-perf-challenge/) 以 `REF` 標示這些成績，不佔名次。公開測試規模較小，時間無法直接比較。

## 反例檢查（`--verify-hack`）

在計算節點先測自己的程式。範例會將所有粒子放在同一格。可修改 `make_hack_example.py` 來構造反例。`spec.py` 的 `HACK_BOUNDS` 只限制反例：

```bash
python3 make_hack_example.py
python3 eval.py --verify-hack example_hack.npz --solution solution.py
```

結束代碼：`0` 代表反例成功擊破目標、`1` 代表目標通過測試（`[HACK DEFENDED] Target PASSED`）、`2` 代表 `.npz` 輸入超出 `HACK_BOUNDS`。

## 繳交方式（Pull Request）

由於 `slurm-head` 沒有安裝 `git`，請先用 `scp` 將檔案傳回本機（見 [CLUSTER_GUIDE.zh.md](CLUSTER_GUIDE.zh.md)），再提交一個包含**單層扁平資料夾** `submissions/<github-handle>/` 的 Pull Request，內含：

- `submissions/<github-handle>/README.md`（簡述實作方法與公開測試結果）
- `submissions/<github-handle>/modules.txt`（每行一個模組：`python/3.12-sci` 或 `pytorch/2.6-cu124`，選填 `gcc/13` 及／或 `cuda/12.4`）
- `submissions/<github-handle>/solution.py`
- 選填：`submissions/<github-handle>/build.sh` 與輔助原始碼

請先 fork，將資料夾上傳到自己的 fork，再向 `hkust-asc:main` 開 PR。目錄名稱與 GitHub 帳號大小寫一致，最多 64 個 UTF-8 文字檔，每檔不超過 1 MiB。不要附上本名、學校電郵或集群帳號。檢查器只核對檔案結構、模組和 Python 語法。主辦方審核後才會執行程式。

## 賽程時程（HKT）與組隊

- **12 月 19 日：** 準備日（帳號與 SSH 金鑰註冊、集群設定、執行基準測試）
- **12 月 20 至 26 日：** 12 月 27 日 00:00 HKT 前開 PR 即可，審核可以稍後完成。
- **12 月 27 至 28 日：** 將合法 `.npz` 反例、目標 PR 和說明私下寄至 `hkustascteam@gmail.com`。反例另行表揚，不改變計時成績。受影響作者可於 29 日 00:00 前修補。
- **2026 年 12 月 29 日至 2027 年 1 月 3 日：** 想配對的同學請私下通知主辦方。每輪依排名先後各邀請一人，雙方同意才配對。原有隊伍可保留。所有認真提交者均可參與，包括沒有排名者。主辦方會協助餘下同學組隊，每隊五位本科生及一位指導老師。
- **1 月 8 日：** 內部確認
- **1 月 10 日：** [ASC27 官方報名截止](https://www.asc-events.net/StudentChallenge/ASC27/Register.php)
