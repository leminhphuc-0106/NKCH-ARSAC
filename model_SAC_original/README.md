# Huấn luyện SAC cho robot phẳng 2 khớp (Shared SAC + Domain Randomization)

Thư mục này chứa mã huấn luyện **một policy SAC dùng chung** cho robot phẳng 2 khớp.
Mỗi episode sử dụng một bộ tham số vật lý khác nhau (lấy từ các bộ đã PASS kiểm tra CLF),
nhưng **chỉ có một actor, hai critic và một replay buffer** được huấn luyện cho toàn bộ
các bộ tham số. Cách làm này giúp policy bền vững hơn trước sai lệch tham số
(domain randomization), đổi lại việc hội tụ khó hơn so với huấn luyện riêng từng bộ.

---

## 1. Cấu trúc thư mục

```
model_SAC_original/
├── train_residual_sac.py          # Entry point: chỉ gọi src/training/trainer.main()
├── randomization_CLF_results.xlsx # Dữ liệu tham số + cờ PASS (sheet PassingSets)
├── README.md
├── results/                       # Kết quả sinh ra sau mỗi lần chạy
└── src/
    ├── config/                    # Cấu hình tập trung
    │   ├── path_config.py         # Đường dẫn dữ liệu và thư mục kết quả
    │   ├── robot_config.py        # Tham số robot, khớp, trạng thái, nhiễu, reward
    │   └── training_config.py     # Seed, tỉ lệ chia tập, siêu tham số SAC
    ├── core/                      # Lõi mô phỏng, không phụ thuộc RL
    │   ├── robot_dynamics.py      # Động lực học M, C, G, F
    │   ├── quintic_trajectory.py  # Quỹ đạo tham chiếu bậc 5
    │   └── trajectory_reward.py   # Hàm thưởng bám quỹ đạo
    ├── env/                       # Môi trường Gymnasium
    │   ├── robot_2r_env.py        # Robot2REnv
    │   └── parameter_sampler.py   # ParameterEpisodeSampler (domain randomization)
    ├── data/
    │   └── parameter_data.py      # Nạp/lọc Excel, chia tập, chuyển đổi hàng
    ├── evaluation/
    │   └── evaluator.py           # evaluate_one_parameter_set / evaluate_dataset
    └── training/
        ├── trainer.py             # Quy trình huấn luyện chính (main)
        └── callback.py            # SACTrainingCallback (log, checkpoint, validation)
```

| Thành phần | Vai trò |
|------------|---------|
| `train_residual_sac.py` | Điểm khởi chạy huấn luyện; logic nằm trong `src/training/trainer.py` |
| `src/training/trainer.py` | Nạp dữ liệu, chia tập, tạo môi trường, huấn luyện, lưu mô hình |
| `src/training/callback.py` | Ghi tiến độ, lưu checkpoint, chạy validation, chọn best model |
| `src/env/robot_2r_env.py` | Môi trường robot 2R: động lực học, quỹ đạo, reward, quan sát |
| `src/env/parameter_sampler.py` | Đổi bộ tham số vật lý trước mỗi episode |
| `src/data/parameter_data.py` | Đọc/lọc các bộ tham số PASS và chia Train/Validation/Test |
| `src/evaluation/evaluator.py` | Hàm đánh giá model trên một hoặc toàn bộ bộ tham số |

---

## 2. Luồng huấn luyện

```
randomization_CLF_results.xlsx
        │  (sheet PassingSets, lọc PASS)
        ▼
load_pass_parameter_sets()
        │
        ▼
split_parameter_sets()  ──► splits/train.csv, validation.csv, test.csv
        │                    splits/split_summary.json
        ├──► Train (2/3)       → ParameterEpisodeSampler → DummyVecEnv
        │                        → VecNormalize → SAC.learn()
        ├──► Validation (1/6)  → chọn best model định kỳ (subset 128 bộ)
        └──► Test (1/6)        → dùng cho đánh giá cuối (hàm có sẵn, không tự chạy)
```

Một episode = một bộ tham số vật lý. Tham số **giữ nguyên trong suốt episode**,
chỉ đổi trước `reset()` của episode kế tiếp.

---

## 3. Dữ liệu đầu vào

- File: `randomization_CLF_results.xlsx`, sheet `PassingSets`.
- Chỉ giữ các dòng có **cả 3 cờ PASS = 1**:
  - `Pass_Vmin_nonnegative_Vdotmax_nonpositive`
  - `M_positive_definite`
  - `Calculation_valid`
- 10 tham số vật lý (cột `Value_<tên>`):
  `m1, m2, mm2, R_motor2, l1, l2, b1, b2, fv1, fv2`.
- Kiểm tra bổ sung:
  - `Trial` phải là số, không thiếu, không trùng.
  - Các tham số phải hữu hạn và dương; dòng không hợp lệ bị loại.
- Sau khi lọc, mỗi dòng được gán:
  - `pass_index`: chỉ số 1..N trong danh sách PASS.
  - `source_excel_row`: dòng gốc trong file Excel.

## 4. Chia tập dữ liệu

Hàm `split_parameter_sets()` dùng seed cố định `SEED = 42`:

| Tập | Tỉ lệ | Mục đích |
|-----|-------|----------|
| Train | 2/3 | Cập nhật policy/critic, đưa transition vào replay buffer |
| Validation | 1/6 | Chọn best model định kỳ (trên subset 128 bộ cố định) |
| Test | 1/6 | Đánh giá cuối cùng; **không** dùng để huấn luyện hay chọn model |

Hàm kiểm tra chéo để đảm bảo ba tập không trùng nhau và tổng phần tử khớp với dữ liệu gốc.

---

## 5. Môi trường `Robot2REnv`

### 5.1 Tham số mô phỏng mặc định (`SimulationConfig`)

| Tham số | Giá trị |
|---------|---------|
| `dt` | `0.12` s |
| `episode_time` | `3.0` s |
| `max_steps` | `round(3.0 / 0.12) = 25` bước/episode |

### 5.2 Giới hạn khớp (`JointConfig`)

| Tham số | Giá trị |
|---------|---------|
| `q_min` | `[0, -π]` |
| `q_max` | `[π, π]` |
| `dq_limits` | `[3.6652, 13.4]` rad/s |
| `torque_limits` | `[0.7845, 0.0981]` N·m |

### 5.3 Trạng thái (`StateConfig`)

| Tham số | Giá trị |
|---------|---------|
| `initial_q` | `[0, π]` |
| `initial_dq` | `[0, 0]` |
| `target_q` | `[π/2, -π/2]` |

### 5.4 Động lực học

Phương trình:

```
M(q)·ddq + C(q, dq)·dq + G(q) + F(dq) = τ
```

- `RobotDynamics2R.calculate_MCGF(q, dq)` trả về `M, C, G, F`.
- `calculate_acceleration(q, dq, tau)` giải `ddq = M⁻¹(τ − C·dq − G − F)` bằng
  `np.linalg.solve`, bắt lỗi ma trận suy biến và giá trị không hữu hạn.

### 5.5 Quỹ đạo tham chiếu

`QuinticTrajectory` tạo quỹ đạo rest-to-rest bậc 5 từ `initial_q` đến `target_q`
trong `episode_time`:

```
s(r) = 10r³ − 15r⁴ + 6r⁵,   r = t / T
```

Vận tốc và gia tốc bằng 0 ở hai đầu quỹ đạo. Khi `t ≤ 0` hoặc `t ≥ T`, hàm trả về
đúng trạng thái đầu/cuối với đạo hàm bằng 0.

### 5.6 Hàm thưởng

Reward = **âm** của tổng các chi phí:

| Thành phần | Trọng số `RewardConfig` | Ý nghĩa |
|------------|-------------------------|---------|
| `position_cost` | `w_position = 10.0` | Sai số vị trí (chuẩn hóa) |
| `velocity_cost` | `w_velocity = 2.0` | Sai số vận tốc |
| `acceleration_cost` | `w_acceleration = 0.5` | Sai số gia tốc |
| `torque_cost` | `w_torque = 0.001` | Công suất mô men xoắn |
| `torque_smoothness_cost` | `w_torque_smoothness = 0.01` | Thay đổi mô men giữa 2 bước |
| `out_of_bounds_cost` | `out_of_bounds_penalty = 10.0` | Phạt khi vi phạm giới hạn khớp |

Sai số được chuẩn hóa bằng `NormalizationConfig` để các cost cùng bậc độ lớn.
`TrajectoryTrackingReward.previous_tau` được reset ở đầu mỗi episode để tính độ mượt.

### 5.7 Không gian hành động và quan sát

- **Action**: `Box[-1, 1]` kích thước 2 (mô men chuẩn hóa).
  Mô men vật lý: `τ = action * torque_limits`.
- **Observation** (12 chiều):
  `q (2), dq (2), ddq (2), e_q (2), e_dq (2), e_ddq (2)`.
- Nhiễu đo (`NoiseConfig`): vị trí và vận tốc `std = 0.001`, gia tốc `0.0`.

### 5.8 `reset()` và `step()`

**`reset()`**
1. Đưa robot về `initial_q`, `dq = 0`, `ddq = 0`, `time = 0`, `step_count = 0`.
2. Reset bộ nhớ reward và tạo lại quỹ đạo quintic.
3. Lấy mốc tham chiếu tại `t = 0`, trả quan sát kèm `pass_index`, `excel_trial`.

**`step(action)`**
1. Clip action vào `[-1, 1]`, đổi sang mô men vật lý.
2. Tính `ddq` từ động lực học.
3. Tích phân semi-implicit Euler:
   `dq_next = dq + ddq·dt`, `q_next = q + dq_next·dt`.
4. Kiểm tra vi phạm giới hạn vị trí/vận tốc **trước khi** cập nhật trạng thái.
5. Cập nhật `time`, `step_count`, quỹ đạo tham chiếu.
6. Tính `e_q, e_dq, e_ddq` và reward.
7. `terminated = position_violation or velocity_violation`.
8. `truncated = step_count >= max_steps` (khi không terminated).
9. Trả `info` chi tiết: trạng thái, `M/C/G/F`, sai số, cờ vi phạm, `pass_index`,
   `excel_trial`, các cost.

---

## 6. Domain randomization theo episode

`ParameterEpisodeSampler` bọc môi trường và:

- Giữ DataFrame Train cùng một `rng` có seed.
- Xáo trộn danh sách bộ tham số và dùng lần lượt **không lặp lại**.
- Khi dùng hết danh sách, xáo trộn lại để bắt đầu lượt mới.
- Trong `reset()`:
  1. Chọn hàng tham số kế tiếp.
  2. `row_to_parameter_set()` → `env.set_parameter_set()`.
  3. `env.reset()` và đính metadata vào `info`.
- Trong `step()`: chuyển tiếp bước và giữ metadata trong `info`.

---

## 7. Chuỗi wrapper môi trường huấn luyện

```
Robot2REnv
  → ParameterEpisodeSampler   (đổi tham số mỗi episode)
  → Monitor                   (ghi episode return/length)
  → DummyVecEnv               (1 môi trường)
  → VecNormalize              (chuẩn hóa obs & reward, clip ±10)
```

`VecNormalize` lưu thống kê chuẩn hóa và **phải được lưu kèm model**; khi đánh giá
phải nạp đúng file `.pkl` tương ứng, nếu không kết quả sẽ sai.

---

## 8. Siêu tham số SAC (`ConfigTraining`)

| Tham số | Giá trị |
|---------|---------|
| `SEED` | `42` |
| `BUFFER_SIZE` | `1_000_000` |
| `LEARNING_STARTS` | `10_000` |
| `BATCH_SIZE` | `256` |
| `GAMMA` | `0.99` |
| `TAU` | `0.005` |
| `LEARNING_RATE` | `3e-5` |
| `TRAIN_FREQ` | `1` |
| `GRADIENT_STEPS` | `1` |
| `NET_ARCH` | `[256, 256]` |
| `ent_coef` | `"auto"` |
| `policy` | `"MlpPolicy"` |
| `DEVICE` | `"cuda"` |

Tổng số bước huấn luyện:

```
TOTAL_TRAIN_TIMESTEPS = len(train_df) * max_steps * TRAIN_PASSES
```

Với `TRAIN_PASSES = 1`, mỗi bộ tham số Train được dùng đúng một episode.
Điều này **không** đảm bảo SAC đã hội tụ; cần tăng `TRAIN_PASSES` hoặc số bước nếu muốn.

---

## 9. Callback huấn luyện (`SACTrainingCallback`)

- **Ghi tiến độ**: mỗi episode kết thúc ghi một dòng vào `logs/progress.csv`
  (episode, timesteps, `pass_index`, `excel_trial`, return, length).
- **Checkpoint**: mỗi `CHECKPOINT_FREQ = 50_000` bước lưu
  `checkpoints/sac_<timesteps>.zip` và `.vecnormalize.pkl`.
- **Validation**: mỗi `EVAL_FREQ = 50_000` bước đánh giá trên
  `validation_subset.csv` (tối đa `VALIDATION_SUBSET_SIZE = 128` bộ):
  - Ghi `logs/validation_history.csv`.
  - Nếu mean return tốt hơn kỷ lục, lưu `best_model/best_model.zip`,
    `best_model/best_vecnormalize.pkl`, `best_model/best_validation_per_trial.csv`.

---

## 10. Hàm đánh giá

`src/evaluation/evaluator.py` cung cấp:

- `evaluate_one_parameter_set(...)`: chạy một episode với một bộ tham số,
  chuẩn hóa quan sát bằng `VecNormalize` đã lưu, dự đoán `deterministic=True`.
  Trả về episode return, mean/max `|e_q|`, RMSE `q1/q2`, mean `|e_dq|`.
  Nếu không truyền `env`, hàm tự tạo `Robot2REnv` mới.
- `evaluate_dataset(...)`: chạy trên toàn bộ DataFrame và ghi
  `<dataset>_per_trial.csv` cùng `<dataset>_summary.json`.

> Lưu ý: `trainer.main()` hiện chỉ huấn luyện và lưu mô hình cuối. Việc đánh giá
> toàn bộ Validation/Test có thể gọi thủ công bằng các hàm trên sau khi nạp
> `best_model` và `best_vecnormalize.pkl` tương ứng.

---

## 11. Luồng `main()` của trainer

1. Tạo thư mục kết quả và đặt seed toàn cục.
2. Nạp Excel, lọc PASS (`load_pass_parameter_sets`).
3. Chia Train/Validation/Test (`split_parameter_sets`).
4. Tạo tập con validation cố định → `splits/validation_subset.csv`.
5. Tính `total_timesteps` và in cấu hình huấn luyện.
6. Tạo môi trường Train (chuỗi wrapper ở mục 7).
7. Khởi tạo **một** model SAC dùng chung.
8. `model.learn(...)` với `SACTrainingCallback`.
9. Lưu `final_model.zip` và `final_vecnormalize.pkl`.
10. (Tùy chọn) lưu `replay_buffer.pkl` nếu `SAVE_REPLAY_BUFFER = True`.

---

## 12. Cấu trúc thư mục kết quả

```
results/SHARED_SAC_DR/run_<YYYYMMDD_HHMMSS>/
├── checkpoints/                # sac_<timesteps>.zip + .vecnormalize.pkl
├── best_model/                 # best_model.zip, best_vecnormalize.pkl,
│                               # best_validation_per_trial.csv
├── splits/                     # train.csv, validation.csv, test.csv,
│                               # validation_subset.csv, split_summary.json
├── evaluation/                 # *_per_trial.csv, *_summary.json (khi gọi evaluator)
├── logs/                       # progress.csv, validation_history.csv, tensorboard/
├── final_model.zip
└── final_vecnormalize.pkl
```

---

## 13. Cách chạy

Chạy từ bên trong thư mục `model_SAC_original/` để import `src.*` hoạt động đúng.

```bash
# (khuyến nghị) dùng virtualenv ở thư mục gốc dự án
..\.venv\Scripts\activate

pip install numpy pandas gymnasium stable-baselines3 torch openpyxl tensorboard
python train_residual_sac.py
```

Lưu ý:

- `ConfigTraining.DEVICE` đang là `"cuda"`; nếu máy không có GPU hãy đổi sang `"cpu"`.
- Script tự tạo `results/SHARED_SAC_DR/run_<timestamp>/` và in tiến độ ra terminal.
- Có thể theo dõi bằng TensorBoard:

```bash
tensorboard --logdir results/SHARED_SAC_DR/run_<timestamp>/logs/tensorboard
```

---

## 14. Điểm cần lưu ý

- **Chung policy, chung buffer**: một actor/critic/buffer cho mọi bộ tham số →
  tăng tính bền vững nhưng khó hội tụ hơn model riêng từng bộ.
- **Domain randomization theo episode**: tham số không đổi trong episode và
  không đổi giữa các bước.
- **Validation/Test không vào replay buffer**: chỉ dùng để đánh giá/chọn model.
- **VecNormalize phải đi kèm model**: thiếu file `.pkl` tương ứng sẽ cho kết quả sai.
- **Chất lượng phụ thuộc cờ PASS trong Excel**: chỉ dòng PASS cả 3 điều kiện CLF được dùng.
- **Tái lập**: seed cố định `42` cho Python/NumPy/Torch và cho phép chia tập.
- **Động lực học** chưa được xác minh từng hạng tử so với mô hình tham chiếu MATLAB
  (`robot2r_clf.m`), cần kiểm chứng nếu dùng cho kết luận học thuật.
