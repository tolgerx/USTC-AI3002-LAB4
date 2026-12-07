# USTC AI3002 (2026 秋) LAB4：多智能体协作强化学习

**小组成员**：图力格尔、程曦、魏来  
**截止时间**：2027 年 1 月 4 日 06:00（OJ 提交 + Blackboard 报告与复现包）  
**评测指标**：
$$B_g = \frac{2\bar{m}_{\text{self}} + 3\bar{m}_{\text{cross}} + 2\bar{m}_{\text{transfer}}}{7}$$

---

## 一、技术路线（方案一升级版）

- **Baseline（任务一）**：基于 JAX 的端到端 IPPO / MAPPO，使用 26 通道 `feature_tensor` 统一零填充至 `11×11` + 轻量 CNN，在公开地图上自博弈训练，并将 Actor 权重导出至 PyTorch/NumPy CPU 推理接口。
- **改进方向 A（新地图迁移，权重 2/7）**：在输入中增加静态 BFS 拓扑距离场通道（对每张图在 `reset` 时计算并缓存），并结合 `src/arena/maps.py` 对五类地图（`open` / `ring` / `bottleneck` / `handoff` / `multiroom`）进行程序化随机化采样与课程学习。
- **改进方向 B（陌生队友协作，权重 3/7）**：构建严格隔离训练/验证的异构队友池（FCP 自博弈多阶段种群 + 规则风格），并在策略网络中引入按回合独立维护的 GRU 隐状态以实现回合内队友适应。
- **$2\times 2$ 消融对照（每组至少 3 个独立种子 `[0, 1, 2]`）**：

| 组别 | 地图表征与采样（方向 A） | 队友池与 GRU（方向 B） | 主要目标 |
| :--- | :---: | :---: | :--- |
| `Baseline` | 公开图 + 26 通道 | 自博弈 + 无 GRU | 建立可复核 RL 基准，对比随机与 `greedy` |
| `+A` | 拓扑距离通道 + 随机地图 | 自博弈 + 无 GRU | 验证新地图迁移 $\bar{m}_{\text{transfer}}$ 提升 |
| `+B` | 公开图 + 26 通道 | 异构队友池 + GRU | 验证陌生队友协作 $\bar{m}_{\text{cross}}$ 提升 |
| `+A+B` | 拓扑距离通道 + 随机地图 | 异构队友池 + GRU | 验证联合收益与协同效应 |

---

## 二、三包分工与交叉检查

| 任务包 | 认领成员 | 核心职责与交付物 | 交叉检查职责 |
| :--- | :--- | :--- | :--- |
| **包 1：底层框架与核心代码** | **图力格尔** | 搭建 JAX 训练主循环、方向 A 拓扑特征与随机地图开关、方向 B 的 GRU 与队友池接口；实现 JAX→PyTorch/NumPy 权重导出与 `src/submission.py`；提供一键评测脚本、独立核验脚本与最终 OJ 打包冻结。 | 复核训练脚本超参一致性与随机种子隔离。 |
| **包 2：前半段实验（基准/+A）与地图迁移** | `[待程曦/魏来认领]` | 在 107 平台跑通环境，完成 `Baseline` 与 `+A` 各 3 种子正式训练与课程调参；依据 `configs/splits.json` 完成五类地图已知/新图对照表与学习曲线绘图；撰写基准、方向 A 与地图迁移章节，整理复现环境说明。 | 独立复跑包 3 的队友矩阵评估，核查跨角色与记忆重置。 |
| **包 3：后半段实验（+B/+A+B）与队友分析/统稿** | `[待程曦/魏来认领]` | 在 107 平台构造隔离的训练/验证队友池，完成 `+B` 与 `+A+B` 各 3 种子训练并保留代表性失败实验；跑通双角色队友协作矩阵与压力测试，保存最弱条件轨迹并撰写失败分析；完成方向 B、联合消融报告及全篇 PDF 统稿与 Blackboard 上传。 | 独立复跑包 1 的最终冻结 ZIP（新进程双角色验证），核对报告与日志一致。 |

---

## 三、目录结构

```text
.
├── src/                    # 官方模拟器、规则策略与 OJ 提交入口 (submission.py)
├── configs/splits.json     # 固定且严格隔离的地图种子与队友划分
├── training/               # JAX 训练代码与超参配置（待包 1 补充）
├── eval/                   # 一键批量评测与独立核验脚本（待包 1 补充）
├── scripts/                # 107 平台运行脚本与绘图脚本
├── artifacts/              # 导出后的轻量冻结推理权重与配置
├── results/                # 轻量结构化汇总（JSON/CSV），按实验分组存放
│   ├── baseline/
│   ├── exp_a/
│   ├── exp_b/
│   ├── exp_ab/
│   └── failures/           # 最弱条件失败轨迹与复现配置
├── report/figures/         # 报告图表
├── public-maps.json        # 官方公开地图
├── environment.yml         # 官方 CPU 模拟与检查环境
├── requirements-simulator.txt
└── lab4.pdf                # 官方实验指导书
```

---

## 四、环境配置指南

### 1. 本地开发与 CPU 校验（Windows WSL2 / macOS）
建议 Windows 同学使用 WSL2 (Ubuntu 22.04/24.04)，macOS 可直接本地安装：
```bash
conda env create -f environment.yml
conda activate ai3002-lab4
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python src/dev_run.py --map cramped_room --policy greedy --partner greedy --episodes 4 --output baseline-check.json
```

### 2. USTC 107 算力平台（GPU 训练）
- **优先申请 A100**：A100 对 JAX / CUDA 12 兼容性最稳定；**慎直接选 RTX 5090**（Blackwell `sm_120` 架构需要较新 CUDA 12.8+ 与对应 wheel，容易踩环境坑）。
- 正式 OJ 评测容器仅提供 **1 CPU、2 GiB 内存、NumPy 2.2.6、PyTorch 2.7.0 CPU（无 JAX）**，因此所有 GPU 上训练的模型最终必须导出为兼容格式并在本地 CPU 完成推理验证。

---

## 五、Git 协作规范

1. **分支规范**：不要直接在 `main` 上直接堆半成品实验代码，按功能开分支：`feat/<模块>`、`exp/<实验名>`、`docs/<报告>`，自测通过后合并回 `main`。
2. **先拉再推**：每次开始修改或上传汇总前先执行 `git pull --rebase origin main`。
3. **禁止提交大文件**：`.gitignore` 已屏蔽 `checkpoints/`、`runs/`、`wandb/`、`*.pt`、`*.npz`、`*.zip` 等大文件与中间权重；仓库内只保留代码、配置、`results/` 下的轻量 JSON/CSV 统计以及最终冻结放到 `artifacts/` 的推理权重。
4. **种子与划分纪律**：严格遵守 `configs/splits.json` 中的训练/验证集划分，严禁用验证种子或隐藏测试规则调参。

---

## 六、最终提交检查表（2027-01-04 06:00 前）

- [ ] **OJ 提交**：根目录仅包含 `submission.py`、推理模型模块及冻结权重（压缩/解压均 $\le 512\text{ MiB}$、$\le 2000$ 文件），全组共享每日 2 次受理额度，提交前须在新进程完成 `role 0 / role 1` 双角色测试。
- [ ] **Blackboard 报告**：正文建议 10–15 页，首页标明组号及全体成员姓名与学号，注明榜单最优 OJ 提交编号，末尾列出分工、各自可复核工作与 AI 使用说明。
- [ ] **Blackboard 复现包**：包含训练/评估脚本、环境说明、配置文件与支撑结论的日志（不含全部中间权重与缓存）。
