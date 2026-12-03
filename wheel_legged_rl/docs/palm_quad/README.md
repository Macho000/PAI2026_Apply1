# palm_quad — 手のひらサイズ 12 関節四足ロボットの強化学習

- 日付: 2026-12-03
- 状態: 実装済み・**未学習**（学習はユーザーの RTX 3060 で行う）。値はすべて推定（status: 推定）
- 機体の設計（アクチュエータ、インバータ、熱、BOM）: `Macho000/Tekuteku`

全長約 10 cm、総質量 約 310 g（推定）、PCB モーターの QDD（R-S-R、減速比 25、膝はリンクでさらに 1.5）を 12 個使う四足ロボットです。四足のまま後ろ脚で立つ二足モードもあります。このリポジトリでは、Go2-W 用に作った学習の一式を **車輪なしの脚ロボット** にも使えるように一般化し、palm_quad のタスクを追加しました。Go2-W のタスクと既存のテストはそのまま動きます。

## 何を足したか

| 場所 | 内容 |
|---|---|
| `robots/palm_quad_model.py` | 寸法・質量・可動範囲・足の形（案 A 肉球、案 B 点足）をパラメータにした機体モデル。URDF・MJCF・足の STL を生成、順運動学、関節まわりのリンク慣性 |
| `robots/palm_quad.py` | `RobotSpec`（車輪なし）。QDD の値、慣性からのゲイン計算と 2 つの条件の確認（`gain_report()`） |
| `scripts/gen_palm_quad.py` | `assets/palm_quad/` を生成（`--check` で生成物の古さを確認、`--report` で質量・高さ・ゲイン） |
| `robots/robot_config.py` | 車輪を任意項目に。`foot_body_names`、`contact_offset`・`rest_offset`、`nominal_bus_voltage` |
| `actuators/qdd_model.py`・`leg_actuator.py` | 電池電圧による T-N 曲線の速度軸の換算、バックラッシ（遊び演算子、Kp は出力側の角度・Kd はモーター側の速度）、モーターのトルク・速度の記録 |
| `envs/legged_env_cfg.py`・`legged_env.py` | 車輪なしの環境（行動 12 次元、高さマップは critic と報酬だけ、IMU の取付け誤差、足の報酬、診断値） |
| `envs/palm_quad/`・`configs/palm_quad/` | タスク登録と Phase の設定（四足 3 段階、二足 3 段階、50 Hz と 100 Hz） |
| `evaluation/metrics.py`・`plots.py`・`scripts/evaluate.py` | WP4 の合格基準の指標、画像診断、連成用の CSV |
| `scripts/sim2sim_mujoco.py` | 書き出した方策を MuJoCo で動かす（別シミュレータでの確認） |

## 機体の値（推定）

| 項目 | 値 | 出どころ |
|---|---|---|
| 総質量 | 310 g（胴体 154 g = 電池 50 + 頭脳・胴体 40 + hip のアクチュエータ 4 × 16、hip リンク 32 g × 4、太もも 4 g、すね 2.5 g、足 0.5 g） | 引き継ぎの初期値 |
| 標準姿勢 | hip 0、thigh 0.8、calf −1.5 rad、胴体の高さ 46.8 mm（肉球）／ 47.8 mm（点足） | 順運動学（`nominal_base_height`） |
| ピークトルク Y1（力行） | 股関節・太もも 0.096 N·m、膝 0.145 N·m（Y2 = 回生側は 1/η² 倍） | kt 3.67e-3 × 1.5 A × 25 × 0.70 |
| 速度 X1 / X2（4.0 V） | 30.8 / 37.6 rad/s、膝 20.5 / 25.1 rad/s | 770・940 rad/s ÷ 減速比 |
| armature | 7.8e-4 kg·m²、膝 1.76e-3 kg·m²（ロータ 1.25e-6 × N²）。脚の慣性の 60〜1500 倍 | R-S-R はロータ 2 枚で S-R-S の 2〜3 倍と見込む |
| ゲイン（f_n 4 Hz、ζ 0.8） | 股関節 Kp 0.50・Kd 0.032、太もも Kp 0.50・Kd 0.032、膝 Kp 1.11・Kd 0.071 | `Kp = J(2πf)²`、`Kd = 2ζ√(Kp J)` |
| 行動のスケール | 股関節・太もも 0.25、膝 0.18 rad | Kp × スケール ≤ 1.5 × Y1 の上限（0.29、0.195） |
| 重力によるたわみ | 0.018 / 0.003 / 0.013 rad（≤ 0.03） | 標準姿勢、4 脚で体重を分担 |

`python scripts/gen_palm_quad.py --report` で再計算できます。R-S-R の電磁界解析で kt・ロータ慣性が決まったら `robots/palm_quad.py` の `PALM_QDD` を直し、`gen_palm_quad.py` を実行し直してください（ゲインと armature は自動で計算し直されます）。

## 環境の要点

- **物理 2 ms**、方策 50 Hz（decimation 10）と 100 Hz（decimation 5）を別のタスクとして登録。100 Hz は rollout を 48 ステップ、γ 0.995 にして秒で見た地平を揃えています。
- **観測（policy 45 次元）**: IMU の角速度・重力方向（取付け誤差とジャイロのバイアス入り）、指令、関節角度・速度、前回の行動。**高さマップは policy に入れません**。高さセンサ（0.3 × 0.2 m、刻み 0.025 m、117 点）はシーンに残し、`base_height` の報酬と critic の観測だけで使います。このため `deploy.yaml` に `perception` は出ません。
- **critic**: 誤差のない IMU、高さマップ、胴体の速度、関節トルク、足の接地、Phase 3 からはランダム化の値（摩擦、胴体の質量・重心、Kp・Kd・トルク定数、摩擦、指令の遅れ、**電池電圧、バックラッシ、armature、IMU 誤差**。中心と幅で正規化）。
- **アクチュエータモデル**: `tau = s · clip_TN(Kp (q* − q_out) + Kd (0 − dq_motor)) − friction`。T-N の速度軸は機体ごとの電池電圧（3.6〜5.2 V）で V/4.0 倍。バックラッシ（出力軸で 0〜2°）は遊びの状態を持ち、遊びが詰まるまでトルクを伝えず、その間モーターは自分の慣性で動きます。詰まった瞬間は塑性衝突として運動量を出力に渡します。
- **ランダム化（Phase 3）**: 摩擦 0.3〜1.2、胴体 −10〜+50 g、重心 ±5 mm、リンク質量 ×0.9〜1.1、Kp・Kd ×0.8〜1.2、トルク定数 ×0.8〜1.2、摩擦 0.005〜0.022 N·m、armature ×0.5〜1.5、電池 3.6〜5.2 V、バックラッシ 0〜2°、IMU ±2°・±0.05 rad/s、指令の遅れ 0〜10 ms、押し出し ±0.1 m/s。
- 接触の判定 0.1 N、PhysX の contact offset 2 mm・rest offset 0、ソルバー反復 位置 8・速度 1（`robots/palm_quad.py`、または YAML の `scene.robot.spawn.articulation_props`）。

## 動かし方

```bash
cd wheel_legged_rl
python scripts/gen_palm_quad.py --check          # 生成物が最新か（Isaac 不要）

# 四足（Phase 1 → 2 → 3。Phase 2 以降は前の Phase の best.pt を自動で読み込みます）
./docker/wl.sh train.py --task WL-PalmQuad-Phase1-Flat-v0 --headless
./docker/wl.sh evaluate.py --task WL-PalmQuad-Phase1-Flat-Play-v0 --load_run <run> --all_checkpoints --every 5 --select_best --headless
./docker/wl.sh evaluate.py --task WL-PalmQuad-Phase1-Flat-Play-v0 --checkpoint logs/rsl_rl/palm_quad/<run>/best.pt --headless   # 画像と CSV
./docker/wl.sh train.py --task WL-PalmQuad-Phase2-Flat3Axis-v0 --headless
./docker/wl.sh train.py --task WL-PalmQuad-Phase3-DR-v0 --headless
# 100 Hz の方策: タスク名に -100Hz（例 WL-PalmQuad-Phase1-Flat-100Hz-v0）

# 二足（後ろ脚で立つ）: Biped1-StandUp → Biped2-Balance → Biped3-Walk（実験名 palm_quad_biped）
./docker/wl.sh train.py --task WL-PalmQuad-Biped1-StandUp-v0 --headless

# 方策の書き出しと MuJoCo での確認（Isaac 不要。pip install mujoco）
./docker/wl.sh export_policy.py --checkpoint logs/rsl_rl/palm_quad/<run>/best.pt
python scripts/sim2sim_mujoco.py --run_dir logs/rsl_rl/palm_quad/<run> --command 0.2 0 0

# 点足（案 B）との比較: 環境変数で URDF を切り替え
WL_PALM_QUAD_FOOT=point ./docker/wl.sh train.py --task WL-PalmQuad-Phase1-Flat-v0 --headless
```

`docker/wl.sh` は環境変数をコンテナに渡さないので、点足で学習するときは `docker compose exec -e WL_PALM_QUAD_FOOT=point ...` で実行してください。

## 合格基準（WP4、初期案）

各 Phase の YAML の `evaluation.criteria` にあり、変えられます。数値と画像の両方を満たして合格です（画像の確認表は [IMAGE_CHECKLIST.md](IMAGE_CHECKLIST.md)）。

| 指標（`metrics.json` の名前） | 基準 | 意味 |
|---|---|---|
| `fall_rate` | < 1 % | 転倒（胴体の接地か姿勢の限界）で終わった割合 |
| `vx_rmse` | ≤ 0.05 m/s | 前後速度の追従誤差 |
| `yaw_rate_rmse` | ≤ 0.2 rad/s | 旋回の追従誤差（Phase 2 から） |
| `standstill_speed` | ≤ 0.02 m/s | 静止指令で残る速度 |
| `base_height_ok_ratio` | ≥ 0.95 | 歩行中（指令 ≥ 0.02 m/s）に胴体の高さが標準の 80 % 以上だった時間の割合（伏せの検知） |
| `body_contact_count` | 0 | 胴体・hip・太ももが接地した回数 |
| `foot_clearance` | ≥ 5 mm | 歩行中の遊脚の最高点の平均（すり足の検知） |
| `torque_p95_ratio` | ≤ 0.70 | モーターのトルク / Y1 の 95 パーセンタイル |
| `over_knee_speed_ratio` | ≤ 5 % | モーター速度が X1（電圧で換算）を超えた割合 |
| `upright_ratio`（二足） | ≥ 0.95 | 胴体が鉛直から 30° 以内の時間の割合 |

頑健性（ランダム化したすべての範囲で満たす）は `WL-PalmQuad-Phase3-DR-Play-v0` の評価（ロボットごとにランダム化した値）で判定します。MuJoCo での確認は `sim2sim_mujoco.py` の終了コードで判定します。

**足を上げる報酬（`feet_air_time`）は四足では重み 0 で用意だけ**してあります（ユーザーの仮説: 車輪がなければ自然に足を上げて歩く）。`foot_clearance` が 5 mm に届かなければ `env.rewards.feet_air_time.weight=0.5` などで有効にしてください。二足では最初から有効です。

## 連成解析用の出力

`evaluate.py` は各シナリオの env 0 について、関節ごとの角度・**モーターの速度・モーターのトルク**（出力軸換算。バックラッシの衝撃を含まない）の時系列を `<out>/timeseries/<checkpoint>/<scenario>.csv` に書きます。Tekuteku の `sim/coupled_check.py` がこれを読み、電流・銅損 → 温度・電池電流 → 合格判定を行います。

## 実行したこと・していないこと

- 実行した: 単体テスト（Isaac なし、Go2-W の既存テストを含む）、Isaac Sim での組み立てと 2 イテレーションの学習（Phase 1 50 Hz、Phase 3 100 Hz、Biped1、Biped3）、評価スクリプトの画像と CSV の出力、方策の書き出し、MuJoCo での実行（零行動で標準姿勢を保てることを確認）。
- していない: 本格的な学習（どの Phase も未学習）、合格基準での判定、Go2-W のタスクの Isaac Sim での実行（Go2-W の URDF をこの環境に取得していないため。単体テストは通過）。
