# Qwen3.5-35B-A3B W4A8-GDN · 双卡 (TP2) SWE prefix reuse 并发曲线 · MOD: GDN decode-path fusion

本报告由实测产物直接生成, 数值零推断。每一档是一个独立的 900s 固定窗口观测, 五档在**同一个服务实例**内按 C1→C16 连续完成 (档间不重启服务、不重置 prefix cache), 因此档间唯一变量就是客户端并发 C。

**本页对应 series `swe-w4a8-gdnw8a8-tp2-20261202-gdnfusion-mtp2` (TP2, 2×910B3, cards 6,7)**。与已发布的 W4A8-GDN TP2 基线点 (2026-10-30, 同卡对) 使用同一份 prepared workload、同一客户端、同一协议与同一服务参数; 唯一声明的变化是 MOD。

## 0. MOD

| 项 | 取值 |
| --- | --- |
| MOD | ascend-mtp-contract-2patch, ascend-npugraph-ex-attr-shim, gdn-decode-fusion |
| 生效方式 | 三个 engine 本地补丁 (相对上游 vllm-ascend 树 HEAD 74f0c0a 的最小改动), 与同机的 W8A8/W8A8-GDN TP2 点完全相同: (1) vllm_ascend/platform.py NPUPlatform.check_runner_kv_caches_multi_layer() 新增 no-op 声明; (2) vllm_ascend/worker/model_runner_v1.py:898 改传 self._get_mamba_state_copy_funcs() (dict, 0.28.1 契约); (3) vllm_ascend/compilation/compiler_interface.py 为 npugraph_ex 补 experimental_config 垫片 —— 触发条件是编译图中存在 npu.npu_weight_quant_batchmatmul (W8A16) 节点, 而本产物 quant_model_description.json 里零个 W8A16 条目, 故 (3) 对本模型为惰性。MTP2 为真实接受/拒绝, 无 synthetic sampler 覆盖。 本轮另以 PYTHONPATH 前置 shadow vllm_ascend 树的方式启用 GDN decode-path fusion (纯 Python/Triton, 无 AscendC/OPP 重编): 一个 Triton kernel 替代每层 q/k/v repack (三个 reshape 拷贝加 torch.cat) 与两次 l2norm_fwd, gating kernel 直接读取 ba 投影的行距 b/a 两半; prefill 仍走参考路径。VLLM_ASCEND_A8W4_COMPACT 未设置, 库存 4-bit vendor 包按原样使用。 |
| 包路径 | `/data/whk/gdn_decode_opt/shadow (shadow vllm_ascend tree, PYTHONPATH prepended)` |
| 源码 | https://github.com/vLLM-HUST/vllm-ascend-quant-hust @ `0304449b6b33233f7078c4660f78b676498faecc` — vllm-ascend-gdn-decode-fusion 0.1.0 installer package; bundles the exact patch applied in this run (vllm_ascend/ops/gdn.py and the fused Triton kernels). |

## 1. 裁定口径

| 项 | 取值 |
| --- | --- |
| 硬件 | Ascend 910B3 × 2 (physical devices [6, 7]) |
| 引擎 | vLLM + vLLM-Ascend `0.28.1.post1.dev143+gf18cf803c / 0.25.1rc2.dev125+hust.20260903.4.g74f0c0a27` |
| 模型 | Qwen3.5-35B-A3B @ `712cf74392b05026a6db2bf213d343747d1f6d45` |
| 精度 | 专家 int4 (ssz per-channel) + int8 激活; GDN 五投影 W8A8; KV auto (bf16; KV 未量化) |
| 并行 | TP2 · PP1 · DP1 · EP=False |
| 并发座位 | max-num-seqs 16 |
| KV 预算 | `26038239232` (24.25 GiB/卡, 显式) — 与 20261030 基线点逐字相同 |
| 投机解码 | real MTP, num_speculative_tokens=2 (真实接受/拒绝, 无 synthetic 覆盖) |
| Graph | FULL_DECODE_ONLY (请求 FULL, 平台因 AscendGDNAttentionBackend 仅支持 UNIFORM_BATCH 而降级); capture=256 |
| runtime 提交 | vllm `f18cf803c5f6` / vllm-ascend `74f0c0a27237` |
| runtime 版本 | vllm 0.28.1.post1.dev143+gf18cf803c; vllm-ascend 0.25.1rc2.dev125+hust.20260903.4.g74f0c0a27; torch 2.13.0+cpu; torch_npu 2.13.0.rc1; Ascend CANN 9.1.0 (逐进程临时环境: /data/jxd/Ascend-9.1.0/{ascend-toolkit,nnal/atb}; 系统自带 /usr/local/Ascend CANN 8.5.0 未改动、未覆盖), ATB CXX ABI=1 |
| 权重指纹 | `quant_model_description.json` `2b3f6cbb166a8cf5…` / index `a2039f38cf7db77c…` |
| 客户端 | swe-prefix-reuse `6861242dbd9f17b707003191e4200b7752911d7c` (0.1.2) |
| workload | `https://github.com/vLLM-HUST/swe-prefix-reuse` prepared/qwen35.json sha256 `ac1fbf9885076c369fd25c5525d1163ff8b7945972cdf4c0c6d2d523ab7c1172` |
| 窗口 | 每档 60s 协议/缓存资格 + 900s 正式窗口; 总吞吐只计窗口内收到的实际输出 token |

## 2. 结果

| C | run_id | output tps | tps/卡 | P90 decode tps | TTFT p95 (s) | 窗口内完成 / 启动 | 在途均值 | 满载占比 | 最大 prompt | drain (s) | MTP 接受长度 (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | `2bedf90ed1ee` | 88.2022 | 44.1011 | 98.1968 | 0.788 | 143 / 144 | 0.9994 | 0.9994 | 52505 | 10.74 | 2.902 (90) |
| C2 | `ca672c456413` | 135.1333 | 67.5667 | 84.1317 | 1.373 | 187 / 189 | 1.9992 | 0.9992 | 61814 | 4.19 | 2.883 (90) |
| C4 | `22778b893fe3` | 207.0389 | 103.5194 | 70.7241 | 1.575 | 297 / 301 | 3.9985 | 0.9985 | 69089 | 10.19 | 2.919 (90) |
| C8 | `80726f9a89c5` | 318.4600 | 159.2300 | 59.5282 | 2.078 | 464 / 472 | 7.9968 | 0.9969 | 82121 | 45.69 | 2.874 (90) |
| C16 | `169a4c271b76` | 413.8144 | 206.9072 | 38.3053 | 2.548 | 620 / 636 | 15.9971 | 0.9972 | 63543 | 77.17 | 2.888 (90) |

末列是服务端日志里 `metrics.py` 每 ~10s 打点的 `SpecDecoding metrics: Mean acceptance length` 在本档 900s 正式窗内的均值 (n = 采样条数), 用以证明 real MTP 真的在跑。

## 3. 每档工作量与资格窗口

| C | 完成会话 | 覆盖轨迹 | 最大 turn | 60s 资格窗口 | 资格失败请求 | 正式窗口失败请求 | 正式窗口有效 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | 5 | 6 / 8 | 38 | `fdd27278404e` | 0 | 0 | 是 |
| C2 | 5 | 7 / 8 | 39 | `b7c29d9acc0f` | 0 | 0 | 是 |
| C4 | 7 | 8 / 8 | 46 | `2431874c39c5` | 0 | 0 | 是 |
| C8 | 9 | 8 / 8 | 64 | `b105d0022426` | 0 | 0 | 是 |
| C16 | 11 | 8 / 8 | 42 | `8e5b2cae5751` | 0 | 0 | 是 |

## 4. 曲线与站点数据

cohort `qwen35-35b-a3b-w4a8-gdnw8a8-tp2-2x910b3-full-decode-only-sweprefix-900s-v1`; point ids `qwen35-sweprefix-w4a8-gdnw8a8-ascend-tp2-mtp2-gdnfusion-c1-20261202` … `qwen35-sweprefix-w4a8-gdnw8a8-ascend-tp2-mtp2-gdnfusion-c16-20261202`; series `swe-w4a8-gdnw8a8-tp2-20261202-gdnfusion-mtp2`; campaign `qwen35-w4a8-gdnw8a8-tp2-gdnfusion-20261202`。

数据落在 benchmark 仓库的 `website-publication/data/` 发布源 (frontier point 与 SWE evidence run 一一对应); 本报告与数据在同一次提交/PR 中。

## 5. 口径限制 (必须与数值一起引用)

- Public evidence includes summaries, request-file hashes and runtime counters; complete per-request files are not archived here, so P90 and outputs cannot be independently recomputed from this publication. Sequential runs share server history; no order-controlled concurrency effect is claimed.
- 客户端与 engine 同机 (127.0.0.1), 客户端调度/JSON/网络开销仍在观测路径内
- 未做预热: 每个 play 使用新 cache_salt 冷启动, 窗口结束排空在途请求
- 本轮为 60s 资格窗口 + 900s 固定窗口两个显式测量, 无自动认证语义
- 首次冷编译: 因关闭 torch AOT autograd 缓存, 启动要重跑 torch.compile + ACL 图捕获, 该时间不计入测量窗口
- CANN 9.1 为逐进程临时环境 (未覆盖系统 8.5.0); 引擎实际加载的 CANN 版本见启动日志的 ASCEND_HOME_PATH
- 样例 workload 仅 8 条轨迹/360 轮, 非统计代表性 SWE 样本; 最长会话 141269 tokens, 未触及 262144 上限
- MTP 特有: 请求的 cudagraph_mode=FULL 被平台降级为 FULL_DECODE_ONLY (AscendGDNAttentionBackend 仅声明 UNIFORM_BATCH)
- MTP 特有: 每次带 MTP 的运行都会留下一条不可用的 AOT 编译缓存条目, 故每轮实验前需隔离 torch_aot_compile/*
- MTP 特有: 前缀复用可用, 但受 EAGLE/MTP 尾块丢弃语义影响, 每个请求比无 MTP 时少复用 1 个 block (2048 token)
- 三个 engine 契约补丁均为本地最小改动, 未进入上游; 第三处 (npugraph_ex 属性垫片) 对本产物为惰性 (零个 W8A16 条目)
- 配方特有: 专家 int4 + GDN 五投影 int8; KV bf16 未量化
- 卡位特有: 本轮与 20261030 基线点同用 NPU 6,7 (同一 CPU 亲和组、HCCS 全互联), 但不同日期; 未做同日配对基线, 跨日期差值不能唯一归因于 MOD
- 同一服务实例内串行测 5 档, 各档不是统计独立重复; 不做重复性估计
- MOD 特有: gdn-decode-fusion 是 Python/Triton 覆盖层 (shadow vllm_ascend 树 PYTHONPATH 前置), 不是 AscendC/OPP 重编; prefill 路径保持参考实现, 本 MOD 只作用于 decode 路径
- MOD 特有: 对照基线是 20261030 的同类点, 不是同日配对 run; vllm-ascend-gdn-decode-fusion 包携带 bit-exact 验证脚本, 但同卡同日 A/B 不在本发布数据内

服务启动命令 (五档同一实例, 来源 server-metadata):

```
/data/jxd/envs/vllm-hust-v1-cann91/bin/vllm serve /data/whk/models/Qwen3.5-35B-A3B-W4A8-GDN-W8A8 --served-model-name qwen35-a3b-w4a8gdn --tensor-parallel-size 2 --max-model-len 262144 --gpu-memory-utilization 0.95 --trust-remote-code --host 127.0.0.1 --port 8302 --quantization ascend --max-num-seqs 16 --kv-cache-memory-bytes 26038239232 --max-num-batched-tokens 4096 --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --compilation-config '{"max_cudagraph_capture_size":256,"cudagraph_mode":"FULL"}'
```

## 6. 与 20261030 基线点的并排读数 (跨日期, 仅观测)

| C | 本 MOD 总吞吐 | 本 MOD 每卡 | 20261030 基线总吞吐 | 基线每卡 | 差值 (每卡) |
| --- | --- | --- | --- | --- | --- |
| C1 | 88.2022 | 44.1011 | 84.2622 | 42.1311 | +4.68% |
| C2 | 135.1333 | 67.5667 | 129.6222 | 64.8111 | +4.25% |
| C4 | 207.0389 | 103.5194 | 204.3578 | 102.1789 | +1.31% |
| C8 | 318.4600 | 159.2300 | 303.7989 | 151.8994 | +4.83% |
| C16 | 413.8144 | 206.9072 | 402.4000 | 201.2000 | +2.84% |

**差值列不是 MOD 效应。** 基线点是 2026-10-30 的同一 cohort 观测, 与本轮不同日期; 本机此前已观察到日间读数漂移, 因此上表差值混合了日期/机器状态与 MOD 两个变量, 不能作为受控加速比。要分离 MOD 效应, 需要同一天在同一卡对交替跑基线与 MOD; 这类同日 A/B 不在本发布数据内, 本页不引用未随数据发布的数字。

