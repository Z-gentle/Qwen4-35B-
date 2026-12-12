# Qwen4-35B-A3B 在 RTX 4060 Laptop（8 GB 显存）上的调优记录

> 记录时间：2026-12-10 ~ 12-11
> 目标：8 GB 显存笔记本上跑 35B MoE 模型，128K 上下文，**带视觉**，decode 尽量高
> 最终成绩：**decode 56-65 tok/s（视觉开启），prefill 1900+ tok/s**

---

## 一、环境

| 项目 | 配置 |
|---|---|
| 显卡 | NVIDIA RTX 4060 Laptop，8 GB（8188 MiB），Ada sm_89 |
| CPU | Intel i7-12650H，**6 P 核 + 4 E 核 = 10 物理核 / 16 逻辑核** |
| 内存 | 2 × 16 GB DDR5-4800 双通道（31.8 GiB 可用） |
| 系统盘 | C:（系统 + 组件），F:（模型与数据） |
| 引擎 | Strata **0.1.77**（CUDA 13 Windows 版） |
| 模型 | Qwen4-35B-A3B，UD-IQ4_XS（Unsloth GGUF，20.5 GB）+ PLE 表 Q8_0 21.76 GB |
| 控制层 | Strata Control 0.1.78 |

---

## 二、最终配置

### 2.1 配置文件位置

```
C:\Users\嫌弃你\AppData\Local\Strata\install\strata-qwen4-35b-a3b-ud-iq4_xs.json
```

### 2.2 稳定注入点：`user_args`

应用每次启动会**重新推导 `args`**（直接改 `args` 会被覆盖），但会把 `user_args` **追加到参数列表最后**，优先级最高。这是唯一可靠的自定义位置。

```json
"user_args": [
  "--pool-affinity", "p-cores",
  "--pool-workers", "6",
  "--kv-resident", "0",
  "--kv-grow",
  "--prefill", "auto",
  "--vram-reserve-mib", "384"
]
```

> ⚠️ **顺序很重要**：必须先给 `--kv-resident 0` 再给 `--kv-grow`。
> 只加 `--kv-grow` 会被推导出的 `--kv-resident 16384` 压掉，引擎日志会写 `kv-grow is off`。

### 2.3 视觉模块

```json
"vision": {
  "threads": 2,          ← 关键：默认 8 会抢 CPU，掉 15 tok/s
  "gpu": false,
  "max_tokens": 300,
  "exe": "...\\engine\\0.1.77-windows-x86_64-cuda-cuda13\\strata-vision.exe"
}
"ui_vision_enabled": true
```

### 2.4 其他生效字段

| 字段 | 值 |
|---|---|
| `port` | 8080 |
| `qwen4_mtp_mode` | on（MTP 草稿加速） |
| `qwen4_mtp_spec` | 3 |
| `effort` | high |
| `thinking` | on |

### 2.5 引擎实际收到的完整参数

```
strata.exe --serve
  --pack                F:\Strata-data\packs\qwen4-35b-a3b-ud-iq4_xs
  --native              F:\Strata-data\models\qwen4-35b-a3b\prepared\UD-IQ4_XS\trunk40-UD-IQ4_XS.gguf
  --native-dense-gguf   F:\Strata-data\models\qwen4-35b-a3b\prepared\UD-IQ4_XS\trunk40-UD-IQ4_XS.gguf
  --ple-gguf            F:\AI-Models\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
  --expert-profile      F:\Strata-data\models\qwen4-35b-a3b\prepared\UD-IQ4_XS\expert-profile-40x256.bin
  --expert-cache        auto
  --prefill             auto
  --kv                  int8
  --max-context         131072
  --spec                2
  --vision
  --pool-affinity       p-cores
  --pool-workers        6
  --kv-resident         0
  --kv-grow
  --vram-reserve-mib    384
```

---

## 三、关键参数为什么这么设

| 参数 | 值 | 理由 |
|---|---|---|
| `--pool-affinity p-cores` | 只用 P 核 | 默认会把 4 个 E 核拉进专家池。E 核实测比 P 核慢 **1.85 倍**（7.2 ms vs 3.8 ms），拖住搬运带宽 |
| `--pool-workers 6` | 6 个 | 对应 6 个 P 核。扫描 1→6 后到顶；**开到 12（超线程）会崩到 26 tok/s** |
| `--kv-grow` | 开 | KV 按需占显存，用多少占多少，剩下的全给专家缓存 |
| `--kv-resident 0` | 0 | 必须先归零，否则 kv-grow 被压掉。0 = KV 全部放显存 |
| `--prefill auto` | 自动 | 分块自动取最大（8192），prefill 从 843 涨到 **1900+** |
| `--vram-reserve-mib 384` | 384 | 预留压到最低，多挤 128 MB 给专家缓存。**不能设 0**（桌面会抢显存，反而掉速） |
| `--kv int8` | int8 | 每 cell 1056 B。k8v4 更快但 V 量化到 4bit，属于降精度，不用 |
| `--spec 2` | 2 | MTP 草稿窗口。测过 2/3/4/6，差异在噪声内，2 最稳 |
| `vision.threads 2` | 2 | 视觉读图塔。默认 8 线程常驻，和专家池抢核 → **掉 15 tok/s** |

---

## 四、性能实测

### 4.1 最终配置（引擎 0.1.77，视觉开启，1216 专家槽）

| 场景 | decode | 说明 |
|---|---|---|
| 写 1200 token 小说 | **64.8 / 64.2 / 56.0** | 每轮 18-21 秒 |
| 写 4096 token 长文 | 59.2 / 60.4 / 54.1 | 68-75 秒 |
| 900-1500 字短篇 | 60.7 / 61.7 | — |
| 128K 长上下文 | 约 50 | prefill 1930 tok/s |

### 4.2 关键对比数据（同一台机器）

| 配置 | decode | 专家槽 | CPU 池耗时 |
|---|---|---|---|
| 出厂默认（含 E 核） | 53.8 / 54.7 | — | 69 µs |
| 绑 P 核 | 61.0 / 59.1 | — | 48 µs |
| 绑 P 核 + 12 worker（超线程） | **26.0 / 27.8** | — | 51 µs |
| 绑 P 核 + 视觉 8 线程 | 41.0 / 42.6 / 45.1 | 1109 | — |
| **最终（绑 P 核 + 视觉 2 线程 + kv-grow）** | **64.8 / 64.2 / 56.0** | **1216** | — |

---

## 五、三个决定性发现

### ① CPU 池默认包含 E 核（最大的坑）

引擎默认 `--pool-workers 9`（全部物理核 - 1），在 6P+4E 的混合 CPU 上把 4 个低吞吐 E 核也算进去。

- prefill 吃 GPU 算力 → 不受影响，所以 prefill 一直正常（1900 tok/s）
- decode 吃 CPU 把专家权重搬给显卡 → 被 E 核拖死

**这正是"为什么 prefill 比社区还高、decode 反而更低"的原因**：两条链路瓶颈完全不同。

逐逻辑处理器实测（绑核微基准）：

```
CPU 0-11 : 3.8 - 4.5 ms   ← P 核（含超线程）
CPU 12-15: 7.2 - 7.3 ms   ← E 核，慢 1.85 倍
```

worker 数扫描：

| workers | 1 | 2 | 3 | 4 | 5 | 6 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|
| decode | 39 | 56 | 59 | 57 | **61** | **61** | 58 | **26** |

### ② 视觉读图塔抢 CPU（不是吃显存）

带视觉掉 15 tok/s，但专家槽只从 1114 掉到 1109 —— 不是显存问题。

`strata-vision.exe` 的读图塔默认 **8 个 CPU 线程**常驻，正好和专家池（6 个 P 核）抢核。

改成 `vision.threads: 2` 后：**41-45 → 59-64**，视觉全程开启，读图功能正常（只是单张图多花 1-2 秒）。

### ③ 超线程过度订阅是悬崖

6 个物理核塞 12 个 pool worker → 26 tok/s（腰斩）。两个线程抢一个物理核的执行资源，搬运任务互相打断。

**结论：物理核几个就用几个 worker，别开超线程。**

---

## 六、应用配置机制（为什么改了不生效）

| 机制 | 说明 |
|---|---|
| `args` | 应用每次启动**重新推导**，手改会被覆盖 |
| `args_written` | 应用写回时的快照，仅记录用 |
| **`user_args`** | **追加在参数最后，优先级最高 —— 唯一稳定的自定义入口** |
| `vision.threads` | 应用重启时可能重置为 8，**需要复查**（见第九章） |
| `launch/*.json` | 12 月 6 日的旧格式（32K 上下文、端口 8081、MTP 关），已不再使用，可忽略 |

---

## 七、修改与回滚

### 7.1 备份文件

```
install\strata-qwen4-35b-a3b-ud-iq4_xs.json.bak6   ← 本次固化前
                                     .bak5   ← 6 核定稿前
                                     .bak4   ← p-cores 修复前
                                     .bak3   ← kv-grow 尝试前
                                     .bak2   ← 12-10 调试前原始配置
```

回滚：把对应 `.bakN` 复制回 `strata-qwen4-35b-a3b-ud-iq4_xs.json` 即可，然后重启应用。

### 7.2 手动改配置的正确姿势

1. **退出应用**（否则 5 秒后会被写回）
2. 编辑 `install\strata-qwen4-35b-a3b-ud-iq4_xs.json` 的 `user_args` 与 `vision`
3. 保存（UTF-8，无 BOM）
4. 启动应用

### 7.3 引擎版本切换

```bat
cd /d F:\Strata\control\bin
strata.cmd components engines        :: 查看已装版本与当前使用
strata.cmd components use 0.1.76     :: 切版本（需先停服务）
strata.cmd components remove 0.1.76  :: 删除某版本
```

已装：`q4_lite 0.1.77`（in use）、`0.1.76`（备用）、基础引擎 `0.1.73`。

---

## 八、可选档位

如果某天更看重速度/更看重上下文，可临时改 `user_args`：

| 档位 | 关键改动 | 预期 decode | 适合 |
|---|---|---|---|
| **当前（长文档档）** | `--max-context 131072` | 56-65（短提示）/ ~50（128K 满载） | 读整篇论文、代码库 |
| 极限速度档 | 上下文降到 32768，`--prefill 4096` | 65+ | 日常对话、批量写作 |
| 极限输入档 | 保持 131072，`--prefill auto` | prefill 1900 / decode ~50 | 只读不写 |

社区参考（桌面 RTX 3060 + i5-12490F，纯 6 P 核）能到 80 tok/s，差距主要来自：
- 桌面 3060 有 170 W 独立供电，笔记本 4060 只有约 80 W 且与 CPU 共享
- 社区用的 PLE 表是 12 GB IQ4_NL，我们用的是 21.76 GB Q8_0 全精度
- 他们的机器是专用推理服务器（无浏览器、无后台）

---

## 九、故障排查速查

### 症状：速度突然掉到 30-40

按顺序查三个指标（都在引擎日志 `install\strata-qwen4-35b-a3b-ud-iq4_xs.log` 里）：

| 指标 | 正常值 | 异常含义 |
|---|---|---|
| `CPU pool takes N us per missed expert` | **40-60 µs** | >70 µs = 池被抢核或内存带宽不足 |
| `expert cache N slots` | **1100-1250** | 明显偏低 = 显存被别的东西占了 |
| `Pages Output/sec`（系统计数器） | **0** | >1000 = 在换页，内存不够 |

### 检查清单

1. **`vision.threads` 是否被重置成 8**（应用重启后常见）→ 改回 2
2. 是否同时跑着两个引擎（`tasklist | findstr strata` 应该只有一个 `strata.exe`）
3. 浏览器/微信/杀毒软件是否占着内存带宽 → 关掉再测
4. 是否刚连续压测过很久 → 关机冷却 10 分钟再测
5. 引擎版本是否被自动更新到更新版本 → `strata.cmd components engines` 查看

### 一键恢复正常配置（PowerShell）

```powershell
$p = "$env:LOCALAPPDATA\Strata\install\strata-qwen4-35b-a3b-ud-iq4_xs.json"
$j = Get-Content $p -Raw -Encoding UTF8 | ConvertFrom-Json
$j.vision.threads = 2
$j.user_args = @("--pool-affinity","p-cores","--pool-workers","6",
                 "--kv-resident","0","--kv-grow","--prefill","auto",
                 "--vram-reserve-mib","384")
$j | ConvertTo-Json -Depth 10 | Set-Content $p -Encoding UTF8
"已恢复：vision.threads=2，user_args 已重写"
```

---

## 十、一句话总结

> 这台机器的瓶颈**不在模型、不在量化、不在 PLE**，而在 **CPU 专家池的线程调度**：
> 把池绑到 6 个 P 核、别开超线程、把视觉读图塔压到 2 线程、KV 用 grow 模式按需占显存
> —— 四件事做到，decode 从 40 回到 60+，视觉还能全程开着。
