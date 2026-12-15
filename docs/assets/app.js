/* Post-Training Systems 101 — interactive layer (no framework). */
(function () {
  "use strict";

  // ------------------------------------------------------------ language
  var root = document.documentElement;
  var lang = root.getAttribute("data-lang") || "en";
  var listeners = [];
  function T(v) { return v && typeof v === "object" && !Array.isArray(v) ? (v[lang] != null ? v[lang] : v.en) : v; }
  function bi(en, zh) { return { en: en, zh: zh }; }
  function setLang(l) {
    lang = l;
    root.setAttribute("data-lang", l);
    root.lang = l === "zh" ? "zh-CN" : "en";
    try { localStorage.setItem("pt101-lang", l); } catch (e) {}
    document.querySelectorAll("[data-setlang]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.setlang === l)); });
    listeners.forEach(function (fn) { fn(l); });
  }
  function onLang(fn) { listeners.push(fn); }
  document.querySelectorAll("[data-setlang]").forEach(function (b) {
    b.addEventListener("click", function () {
      if (lang === b.dataset.setlang) return;
      var note = $(".training-note:target, #episode:target, #rlpd:target, #vla:target, #pi05:target");
      var rect = note && note.getBoundingClientRect();
      var view = rect && rect.top < nav.offsetHeight + 48 && rect.bottom > nav.offsetHeight
        ? note : sections.find(function (s) { return s.getBoundingClientRect().bottom > nav.offsetHeight; });
      var before = view && view.getBoundingClientRect().top;
      setLang(b.dataset.setlang);
      if (view && before < nav.offsetHeight + 48) {
        window.scrollBy({ top: view.getBoundingClientRect().top - before, behavior: "instant" });
      }
      var url = new URL(location.href);
      if (url.searchParams.has("lang")) {
        url.searchParams.set("lang", lang);
        history.replaceState(history.state, "", url);
      }
    });
  });

  // ------------------------------------------------------------ helpers
  function $(s, el) { return (el || document).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function md(s) { // **bold** and `code`
    return esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>");
  }
  function tex(s, display) { return '<span class="tex"' + (display ? ' data-display="1"' : "") + ' data-tex="' + esc(s) + '"></span>'; }
  function renderMath(el) {
    if (!window.katex) return;
    $$(".tex", el).forEach(function (n) {
      if (n.dataset.done === n.dataset.tex) return;
      try {
        var disp = !!n.dataset.display || !!n.closest(".formula");
        katex.render(n.dataset.tex, n, { displayMode: disp, throwOnError: false, strict: "ignore", trust: function (c) { return c.command === "\\htmlClass"; } });
        n.dataset.done = n.dataset.tex;
      } catch (e) { n.textContent = n.dataset.tex; }
    });
  }
  function mmss(t) { t = Math.max(0, t); var m = Math.floor(t / 60), s = Math.floor(t % 60); return (m < 10 ? "0" : "") + m + ":" + (s < 10 ? "0" : "") + s; }

  var C = { amber: "var(--amber)", cyan: "var(--cyan)", teal: "var(--teal)", violet: "var(--violet)", coral: "var(--coral)", blue: "var(--blue)", green: "var(--green)", pink: "var(--pink)" };

  // ============================================================ DATA
  var METHODS = [
    { id: "sft", name: "SFT", regime: "trainer", mu: bi("fixed dataset D", "固定数据集 D"),
      psi: "m_t\\in\\{0,1\\}\\ \\ (\\text{loss mask})",
      note: bi("The response mask selects the terms. A separate denominator sets how much each token counts.", "回答掩码决定哪些项参与训练，归约分母决定每个 token 有多大权重。") },
    { id: "dpo", name: "DPO", regime: "trainer", mu: bi("fixed preference pairs (chosen, rejected)", "固定偏好对（chosen, rejected）"),
      psi: "\\pm\\,\\beta\\,\\sigma(\\hat r_l-\\hat r_w),\\quad \\hat r=\\beta\\log\\frac{\\pi_\\theta}{\\pi_{\\mathrm{ref}}}",
      note: bi("The preferred answer gets a positive coefficient and the rejected one a negative coefficient. Both depend on the reference scores.", "优选回答的系数为正，拒选回答的系数为负。两者的大小都受参考分数影响。") },
    { id: "ppo", name: "PPO / GRPO", regime: "systems", mu: bi("behavior policy, here equal to the old policy", "行为策略，本例假定它与旧策略相同"),
      psi: "\\rho_t\\hat A_t\\,\\mathbf{1}_{\\rm active},\\quad \\rho_t=\\frac{\\pi_\\theta}{\\pi_{\\mathrm{old}}}",
      note: bi("For a clipped surrogate with fixed advantage, the gradient vanishes where the constant branch wins. The active branch depends on the sign of the advantage.", "在优势固定的裁剪目标中，若取到常数分支，该项梯度就为零。判断哪一支生效时要看优势的符号。") },
    { id: "opd", name: bi("On-policy distillation", "在线蒸馏"), regime: "systems", mu: bi("fresh samples from the student", "从学生模型实时采样"),
      psi: "\\log\\pi_{\\mathrm{teacher}}(y_t)-\\log\\pi_\\theta(y_t)",
      note: bi("One possible signal for language distillation is a sampled log ratio on a shared prefix. Robot recovery can instead use action targets.", "语言蒸馏的一种做法是在相同前缀上计算采样词的对数概率差。机器人恢复任务还可用连续动作目标。") }
  ];

  var LAYERS = [
    { c: C.amber, name: bi("Algorithm & experiment", "算法与实验层"),
      does: bi("reward · advantage · loss · critic · teacher · update rule", "奖励 · 优势 · 损失 · critic · 教师 · 更新规则"),
      tools: ["your code", "TRL", "SkyRL", "slime", "verl"],
      notes: [bi("This is the layer you should own: the objective, the estimator and the update rule.", "这是你应该自己掌握的一层：目标函数、估计器与更新规则。"),
              bi("Algorithm parts of TRL, SkyRL, slime and verl are references to read, not contracts to inherit.", "TRL、SkyRL、slime、verl 的算法实现是用来阅读的参考，而不是必须继承的契约。"),
              bi("Composition rule #1: a trainer can't replace a rollout loop; an engine never runs backward.", "组合规则 #1：训练器替代不了 rollout 循环；推理引擎从不做反向传播。")] },
    { c: C.coral, name: bi("Data & runtime", "数据与运行层"),
      does: bi("rollout · env · multi-turn · buffer · placement · versions", "rollout · 环境 · 多轮 · buffer · 资源布局 · 版本"),
      tools: ["verl", "OpenRLHF", "SkyRL", "slime", "Miles", "AReaL", "ROLL", "NeMo RL"],
      notes: [bi("Owns the loop when μ = π_θ: who generates, who scores, where samples wait, which version produced them.", "当 μ = π_θ 时由它掌管闭环：谁生成、谁打分、样本在哪等待、由哪个版本产生。"),
              bi("Asynchrony is a set of mechanisms (queues, admission, age gates, importance correction, mid-flight updates), not a switch.", "异步是一组机制（队列、准入、年龄门限、重要性修正、中途更新），而不是一个开关。"),
              bi("Ray = processes & resources; NCCL = tensors.", "Ray 管进程与资源；NCCL 管张量。")] },
    { c: C.blue, name: bi("Model & training execution", "模型与训练执行层"),
      does: bi("fwd/bwd · state sharding · TP/PP/EP/CP · optimizer", "前向/反向 · 状态分片 · TP/PP/EP/CP · 优化器"),
      tools: ["PyTorch FSDP2", "DeepSpeed", "Megatron-Core", "TorchTitan", "NeMo AutoModel"],
      notes: [bi("**FSDP2**: per-parameter DTensor sharding via `fully_shard`; plain PyTorch control flow. Contract: local shard ≠ `full_tensor()` (a collective).", "**FSDP2**：通过 `fully_shard` 做逐参数 DTensor 分片；控制流仍是普通 PyTorch。契约：本地分片 ≠ `full_tensor()`（后者是集合通信）。"),
              bi("**DeepSpeed**: ZeRO-1/2/3 + CPU/NVMe offload; AutoTP, AutoEP, Hybrid Engine. Contract: the engine owns accumulation & step boundaries.", "**DeepSpeed**：ZeRO-1/2/3 + CPU/NVMe 卸载；AutoTP、AutoEP、Hybrid Engine。契约：梯度累积与 step 边界由引擎掌握。"),
              bi("**Megatron-Core**: TP · PP · EP · CP for large dense & MoE models; Bridge recipes. Contract: the pipeline schedule owns micro-batches & backward.", "**Megatron-Core**：TP · PP · EP · CP，面向大规模稠密与 MoE 模型；Bridge 配方。契约：流水线调度掌握微批与反向。"),
              bi("DeepSpeed ≠ DeepSpeed-Chat ≠ OpenRLHF: infra · a classic SFT→RM→PPO app · a Ray pipeline on DeepSpeed.", "DeepSpeed ≠ DeepSpeed-Chat ≠ OpenRLHF：基础设施 · 经典 SFT→RM→PPO 应用 · 基于 DeepSpeed 的 Ray 流水线。")] },
    { c: C.teal, name: bi("Inference generation", "推理生成层"),
      does: bi("batching · KV cache · prefill/decode · sampling · hot update", "batching · KV cache · prefill/decode · 采样 · 热更新"),
      tools: ["vLLM", "SGLang"],
      notes: [bi("Prefill processes all prompt tokens in parallel (**compute-bound**); decode emits one token per step and re-reads weights + KV (**bandwidth-bound**).", "Prefill 并行处理全部提示 token（**计算受限**）；decode 每步一个 token，反复读权重与 KV（**带宽受限**）。"),
              bi("Engines amortize each weight read across many sequences: paged KV cache, continuous batching, prefix sharing.", "推理引擎把每次权重读取分摊到许多序列上：分页 KV cache、连续批处理、前缀共享。"),
              bi("Weight sync is a protocol boundary: reshard · cast · transfer · load. Tokens already generated stay **old-policy** tokens.", "权重同步是一条协议边界：重分片 · 转换 · 传输 · 加载。已经生成的 token 仍是**旧策略**的 token。"),
              bi("Rule: whatever the policy needs to generate must be expressible in the engine and synced; learner-only parts (critic, Q-head, target) can stay in the learner.", "规则：策略生成所需的一切都必须能在引擎中表达并同步；只在学习端使用的部分（critic、Q head、target）可以留在学习器。")] },
    { c: C.violet, name: bi("Parameterization & kernels", "参数化与 kernel 层"),
      does: bi("LoRA/QLoRA · attention · fused loss · low precision · comms", "LoRA/QLoRA · attention · 融合损失 · 低精度 · 通信"),
      tools: ["PEFT", "bitsandbytes", "Liger", "FlashAttention", "FlashInfer", "Transformer Engine", "DeepEP"],
      notes: [bi("**PEFT** `get_peft_model()` injects adapters · **bitsandbytes** NF4 storage, 8-bit optimizers · **Unsloth** fused kernels.", "**PEFT** 的 `get_peft_model()` 注入 adapter · **bitsandbytes** 提供 NF4 存储与 8-bit 优化器 · **Unsloth** 提供融合 kernel。"),
              bi("Training only LoRA ≠ syncing only LoRA: online RL may merge/unmerge or gather full weights for the engine.", "只训练 LoRA ≠ 只同步 LoRA：在线 RL 可能需要 merge/unmerge，或为引擎聚合完整权重。")] },
    { c: C.green, name: bi("Data quality & observability", "数据质量与观测层"),
      does: bi("processing · verifiers · eval · logs · profiling · checkpoints", "数据加工 · 验证器 · 评估 · 日志 · profile · checkpoint"),
      tools: ["DataTrove", "distilabel", "Math-Verify", "lm-eval", "W&B", "Nsight"],
      notes: [bi("Log separately: rollout · reward/env · policy/ref/value forward · backward/optimizer · weight sync · idle · peak memory.", "分开记录：rollout · 奖励/环境 · policy/ref/value 前向 · 反向/优化器 · 权重同步 · 空闲 · 峰值显存。"),
              bi("Verifiers are part of the reward, so they are part of the objective.", "验证器是奖励的一部分，因此也是目标函数的一部分。")] }
  ];

  var STEP_ROWS = [
    ["NeMo RL", "DeepSeek-V3 · 512×H100 · BF16 · seq 1536", bi("sync 111 s → one-step-off **64.1 s**/step", "同步 111 秒 → one-step-off **64.1 秒**/步"), bi("overlap helps here", "此处重叠有效")],
    ["NeMo RL", "Qwen3-30B-A3B · 16×GB200 · 4K · gen batch 2048", bi("sync 221 s → async **301 s**/step", "同步 221 秒 → 异步 **301 秒**/步"), bi("async can be slower", "异步可能更慢")],
    ["Miles", "Kimi K2 1T-A32B · 32+32 H100 nodes · 1 GB buckets", bi("NCCL broadcast 53.28 s → P2P **7.23 s**", "NCCL 广播 53.28 秒 → P2P **7.23 秒**"), bi("weight-update phase only", "仅权重更新阶段")]
  ];
  var ASYNC_ROWS = [
    [bi("Bounded queue / back-pressure", "有界队列 / 背压"), bi("pending count, producer lead", "待消费数量、生产者领先程度"), bi("per-sample age at training time", "每条样本训练时的版本年龄")],
    [bi("Admission window", "准入窗口"), bi("whether new tasks may start", "新任务能否启动"), bi("slow in-flight tasks finish fresh", "慢的在途任务完成时仍足够新")],
    [bi("Consume-time age gate", "消费时年龄门限"), bi("filter / wait by version before training", "训练前按版本过滤或等待"), bi("unchanged data distribution after drops", "丢弃后数据分布不变")],
    [bi("Importance correction", "重要性修正"), bi("known-probability distribution shift", "已知概率的分布偏移"), bi("unbiased, low-variance reuse of any old data", "任意旧数据复用都无偏且低方差")],
    [bi("Mid-flight weight update", "生成中途更新权重"), bi("generation / training overlap", "生成与训练的重叠程度"), bi("one trajectory = one fixed policy", "一条轨迹来自同一个固定策略")]
  ];
  var ASYNC_FW = bi("OpenRLHF: queue/slot back-pressure · SkyRL: admission + capacity · Miles: consume-time age filter · prime-rl: hard drop-stale · verl V1: drop | wait · NeMo RL: age-filtered replay path",
    "OpenRLHF：队列/slot 背压 · SkyRL：准入 + 容量 · Miles：消费时年龄过滤 · prime-rl：出队前硬过滤 · verl V1：drop | wait · NeMo RL：按年龄筛选的 replay 路径");
  var CONS_ROWS = [
    [bi("Re-tokenization drift", "重新分词导致 token 变化"), bi("keep exact generated token IDs, masks, logprobs", "保存真实生成的 token、动作掩码与 logprob"), "Miles TITO · rLLM trace capture"],
    [bi("Stale behavior policy", "采样策略比训练策略旧"), bi("record versions, bound staleness, importance correction", "记录版本、限制陈旧度、重要性修正"), bi("AReaL · NeMo RL async", "AReaL · NeMo RL 异步")],
    [bi("MoE routing differs", "MoE 专家路由不同"), bi("replay rollout-time expert routes", "训练时重放采样时的路由"), bi("Miles R3 · SkyRL · NeMo RL routing replay", "Miles R3 · SkyRL · NeMo RL 路由重放")],
    [bi("top-p / top-k truncation", "top-p / top-k 截断"), bi("normalize on the actual sampling support", "在实际采样支持集上归一化"), bi("SkyRL sampler-support replay", "SkyRL 采样支持集重放")],
    [bi("Kernels / precision / batch shape", "kernel / 精度 / batch 形状"), bi("share model definitions, batch-invariant kernels", "共享模型定义与 batch 无关的 kernel"), "TitanRL · vexact (verl ecosystem)"]
  ];
  var FREE_ROWS = [
    [bi("1 Objective", "1 目标函数"), bi("new surrogate, entropy, divergence, distillation", "新 surrogate、熵、散度、蒸馏目标"), bi("current logprob / full logits / hidden, mask, differentiable graph, reducer", "当前 logprob / 全 logits / hidden、mask、可微图、reducer")],
    [bi("2 Estimator", "2 估计器"), bi("advantage, baseline, return, credit", "优势、baseline、回报、credit"), bi("full group / trajectory, value, cross-rank statistics", "完整组 / 轨迹、value、跨 rank 统计")],
    [bi("3 Data lifetime", "3 数据寿命"), bi("replay, priority, dynamic sampling, curriculum", "回放、优先级、动态采样、课程"), bi("buffer write / sample / delete, group IDs, versions, weights", "buffer 写入/采样/删除、group ID、版本、权重")],
    [bi("4 Model state", "4 模型状态"), bi("Q-head, multiple critics, target, teacher", "Q head、多个 critic、target、教师"), bi("model creation, own optimizers, checkpoint, sync policy", "模型创建、独立优化器、checkpoint、同步策略")],
    [bi("5 Update rule", "5 更新规则"), bi("actor/critic ratio, UTD, inner loops, meta-gradients", "actor/critic 比例、UTD、内层优化、元梯度"), bi("learner loop, backward order, step / skip / accumulation", "学习器主循环、反向顺序、step/skip/累积")],
    [bi("6 Execution", "6 执行调度"), bi("async, dynamic resources, partial rollout", "异步、动态资源、partial rollout"), bi("admission, back-pressure, weight publishing, recovery", "准入、背压、权重发布、恢复")]
  ];
  var ENTRY_ROWS = [
    ["TRL", bi("Trainer subclass · `compute_loss_func` · rollout/reward hooks", "Trainer 子类 · `compute_loss_func` · rollout/奖励 hook"), bi("upstream Trainer lifecycle, data refresh", "上游 Trainer 生命周期、数据刷新")],
    ["SkyRL", bi("policy-loss & advantage registries · generator · trainer stages", "policy loss 与 advantage 注册表 · generator · trainer 阶段"), bi("model worker, data fields, main loop", "model worker、数据字段、主循环")],
    ["slime", bi("custom loss gets **logits + reducer** · custom advantage / generation / TIS", "自定义 loss 拿到 **logits + reducer** · 自定义 advantage / generation / TIS"), bi("Megatron actor & schedule, Sample", "Megatron actor 与调度、Sample")],
    ["Miles", bi("shared loss / advantage · custom async DataBuffer", "公共 loss / advantage · 自定义异步 DataBuffer"), bi("backend workers, update protocol", "后端 worker、更新协议")],
    ["OpenRLHF", bi("edit `loss.py` · `experience_maker.py` · `ppo_actor.py`", "修改 `loss.py` · `experience_maker.py` · `ppo_actor.py`"), bi("DeepSpeed wiring, roles", "DeepSpeed 接线、角色")],
    ["verl V1", bi("estimator / loss registries (selected-token logprob) · buffer / sampler", "estimator / loss 注册表（选中 token 的 logprob）· buffer / sampler"), bi("TransferQueue lifecycle, worker outputs", "TransferQueue 生命周期、worker 输出")],
    ["ROLL", bi("custom `Worker.loss_func` on logits · rollout-loop class", "自定义 `Worker.loss_func`（输入 logits）· rollout loop 类"), bi("advantage pipeline, Strategy", "advantage pipeline、Strategy")],
    ["AReaL", bi("workflow · PPOActor estimator/update · TrainEngine loss", "workflow · PPOActor 估计与更新 · TrainEngine loss"), bi("service roles, learner protocol", "服务角色、learner 协议")],
    ["NeMo RL", bi("LossFunction with `global_valid_toks` / `global_valid_seqs`", "带 `global_valid_toks` / `global_valid_seqs` 的 LossFunction"), bi("backend × controller paths", "后端 × controller 路径组合")],
    [bi("Own learner", "自有 learner"), bi("everything: model, optimizers, data, step", "一切：模型、优化器、数据、step"), bi("adapters to engines & runtime", "与推理引擎和运行时的适配")]
  ];
  var FRAMEWORKS = [
    { n: "verl", be: "FSDP/FSDP2 · Megatron · vLLM/SGLang", c: C.amber, tags: ["fsdp", "megatron", "vllm", "sglang"], d: bi("HybridFlow separates control flow from distributed compute; the broadest platform.", "HybridFlow：控制流与分布式计算分离；覆盖最广的平台。") },
    { n: "OpenRLHF", be: "Ray · DeepSpeed · vLLM", c: C.blue, tags: ["deepspeed", "vllm"], d: bi("Clear roles; natural for HF + DeepSpeed teams; easy small forks.", "角色清晰；HF + DeepSpeed 团队上手自然；易于小规模 fork。") },
    { n: "slime", be: "Megatron · SGLang", c: C.teal, tags: ["megatron", "sglang", "moe"], d: bi("Thin algorithm layer; big MoE; persistent rollout.", "算法层很薄；面向大 MoE；持久化 rollout。") },
    { n: "Miles", be: "slime fork · Megatron/FSDP/TorchTitan", c: C.violet, tags: ["megatron", "fsdp", "moe", "async"], d: bi("Weight transfer, TITO/R3, low precision, async buffers, recovery.", "权重传输、TITO/R3、低精度、异步 buffer、恢复。") },
    { n: "SkyRL", be: "FSDP2/Megatron · vLLM", c: C.coral, tags: ["fsdp", "megatron", "vllm"], d: bi("Modular generator/env; sampler-support & routing replay.", "模块化 generator/环境；采样支持集与路由重放。") },
    { n: "AReaL", be: "FSDP2 · Megatron · services", c: C.green, tags: ["fsdp", "megatron", "async", "agent"], d: bi("Async-native; staleness control; decoupled PPO; agents.", "原生异步；陈旧度控制；解耦 PPO；Agent。") },
    { n: "NeMo RL", be: "Megatron-Core · DTensor", c: C.pink, tags: ["megatron", "moe"], d: bi("MoE, multimodal, multi-teacher distillation; NVIDIA stack.", "MoE、多模态、多教师蒸馏；NVIDIA 技术栈。") },
    { n: "ROLL", be: "Ray roles · FSDP2/Megatron", c: C.amber, tags: ["fsdp", "megatron", "agent"], d: bi("Multi-domain sampling, multi-reward, agentic pipelines.", "多领域混采、多奖励、Agent 流水线。") },
    { n: "RLinf", be: "env–rollout–train co-design", c: C.blue, tags: ["embodied"], d: bi("Embodied / VLA, simulation & real robots.", "具身 / VLA，仿真与真机闭环。") },
    { n: "Prime-RL", be: "FSDP2 · vLLM · async", c: C.teal, tags: ["fsdp", "vllm", "async", "agent"], d: bi("Environment-driven agent RL with verifiers.", "以 verifiers 环境驱动的 Agent RL。") }
  ];
  var FILTERS = [["all", bi("All", "全部")], ["fsdp", bi("FSDP / FSDP2", "FSDP / FSDP2")], ["megatron", bi("Megatron", "Megatron")], ["deepspeed", bi("DeepSpeed", "DeepSpeed")],
    ["vllm", bi("vLLM", "vLLM")], ["sglang", bi("SGLang", "SGLang")], ["moe", bi("Large MoE", "大规模 MoE")], ["async", bi("Async", "异步")], ["agent", bi("Agents", "Agent")], ["embodied", bi("Embodied", "具身")]];
  var LAND_EXTRA = [
    { c: C.amber, t: bi("Fine-tuning", "微调工具链"), b: bi("TRL · LLaMA-Factory · ms-swift · Axolotl · Unsloth · Tunix · Open Instruct", "TRL · LLaMA-Factory · ms-swift · Axolotl · Unsloth · Tunix · Open Instruct") },
    { c: C.violet, t: bi("Agents & envs", "Agent 与环境"), b: bi("rLLM · Agent Lightning · ART · verifiers · NeMo Gym · OpenEnv · Atropos", "rLLM · Agent Lightning · ART · verifiers · NeMo Gym · OpenEnv · Atropos") },
    { c: C.pink, t: bi("Hosted", "托管"), b: bi("Tinker: forward_backward · optim_step · sample (LoRA-centric)", "Tinker：forward_backward · optim_step · sample（以 LoRA 为主）") },
    { c: C.coral, t: bi("Maintenance flags", "维护状态"), b: bi("torchtune: not actively developed · ReaLHF: archived → AReaL · TorchForge → TorchTitan · Cosmos-RL: limited", "torchtune 停止积极开发 · ReaLHF 归档 → AReaL · TorchForge → TorchTitan · Cosmos-RL 有限维护") }
  ];
  var ANSWERS = {
    offline: { c: C.blue, t: bi("Start with a fixed-data trainer", "先在固定数据上验证训练器"), items: [
      bi("Save a packed SFT batch or a DPO pair with reference scores. Verify the supervised positions and gradients in a small reference implementation.", "保存一批打包后的 SFT 样本，或一对带参考分数的偏好样本。用小型参考实现复核监督位置与梯度。"),
      bi("Compare **TRL** with a recipe such as LLaMA-Factory, ms-swift or Axolotl. For JAX on TPU, evaluate Tunix.", "用 **TRL** 与 LLaMA-Factory、ms-swift 或 Axolotl 的现成配方做对照。若在 TPU 上用 JAX，也可评估 Tunix。"),
      bi("If memory is tight, test PEFT, QLoRA or Unsloth separately from sharding with FSDP2 or DeepSpeed. Repeat the same update after each change.", "显存不足时，将 PEFT、QLoRA 或 Unsloth 与 FSDP2、DeepSpeed 等分片选项分开测试。每次改动后重复同一步更新。")] },
    reuse: { c: C.teal, t: bi("Keep the runtime and test the hook", "先复用运行时，验证算法接口"), items: [
      bi("Feed one complete group and one incomplete group to the candidate hook. Can it recover the original members, behavior probabilities and effective denominator?", "给待测接口各传一个完整组和一个缺成员的组。检查能否还原组成员、行为概率和有效分母。"),
      bi("Try an existing **SkyRL** or **verl** recipe. A DeepSpeed deployment may favor OpenRLHF. For Megatron MoE compare slime, Miles and NeMo RL. For multiple domains include ROLL.", "可从 **SkyRL** 或 **verl** 的现成配方起步。已有 DeepSpeed 时看 OpenRLHF，Megatron MoE 路线对照 slime、Miles 和 NeMo RL，多领域任务再考虑 ROLL。"),
      bi("If group members vanish before this hook, move the check into admission and replay the queue before adding concurrency.", "若到达接口前已丢失组成员，把检查前移到准入环节。先回放同一队列，再增加并发。")] },
    own: { c: C.amber, t: bi("Control the update schedule", "自己控制学习器的更新顺序"), items: [
      bi("If a new critic, target network or replay schedule changes the inner loop, write one update in **PyTorch**. Include the order of target updates.", "若新的价值网络、目标网络或回放比例改变了内层循环，先用 **PyTorch** 写出一次更新，明确目标网络何时同步。"),
      bi("Keep existing execution backends such as FSDP2 or DeepSpeed. For text generation, verify a weight round trip with vLLM or SGLang.", "保留 FSDP2 或 DeepSpeed 等执行后端。文本生成场景下，用 vLLM 或 SGLang 验证一次权重发布与加载。"),
      bi("Restart from a checkpoint. Compare the next sample IDs, target parameters and release version with an uninterrupted run.", "从检查点恢复，拿下一批样本 ID、目标网络参数与策略版本，对照未中断的运行。")] }
  };
  var SPECIAL = [
    { c: C.violet, t: bi("Existing agent harness", "已有 Agent 执行框架"), b: bi("rLLM · Agent Lightning · ART", "rLLM · Agent Lightning · ART") },
    { c: C.green, t: bi("Async is the research", "异步本身是研究课题"), b: bi("AReaL · PipelineRL (compare SkyRL, Miles)", "AReaL · PipelineRL（对照 SkyRL、Miles）") },
    { c: C.blue, t: bi("Embodied / VLA", "具身 / VLA"), b: bi("RLinf (+ verl-vla)", "RLinf（并考察 verl-vla）") },
    { c: C.pink, t: bi("No GPU operations", "不想运维 GPU"), b: bi("Tinker: you write the loop; LoRA-centric", "Tinker：你写循环；以 LoRA 为主") }
  ];
  var CONTRACT = [
    bi("raw `token_ids` per turn (no re-tokenize)", "每轮原始 `token_ids`（不重新分词）"),
    bi("attention / loss / segment masks", "attention / loss / segment 掩码"),
    bi("`behavior_logprobs` + temperature, top-p, top-k", "`behavior_logprobs` + temperature、top-p、top-k"),
    bi("old / current / ref / teacher logprobs", "old / current / ref / teacher logprob"),
    bi("group / episode / turn / sample IDs", "group / episode / turn / sample ID"),
    bi("reward · advantage · return · value (shape, dtype, stop-grad)", "reward · advantage · return · value（形状、dtype、stop-grad）"),
    bi("policy version per token span", "按 token 片段记录策略版本"),
    bi("terminated vs truncated", "正常终止 vs 截断"),
    bi("sampler support · MoE routes (when needed)", "采样支持集 · MoE 路由（需要时）"),
    bi("sample weight · reuse count · source · filter reason", "样本权重 · 使用次数 · 来源 · 过滤原因")
  ];
  var CODECHECK = [
    bi("Final mean over tokens, sequences, ranks or micro-batches, and does the engine rescale again?", "最终均值作用于 token、序列、rank 还是微批？引擎是否又缩放一次？"),
    bi("Group reward statistics aggregated across ranks for the same prompt?", "同一 prompt 组的奖励统计是否跨 rank 聚合？"),
    bi("top-p log-probs normalized on the sampling support?", "top-p 对数概率是否在采样支持集上归一化？"),
    bi("Any branch that silently detaches a tensor or converts it to numpy?", "是否有分支悄悄 detach 张量或转成 numpy？"),
    bi("Weight sync: whole model? quantization post-processing? prefix / KV invalidated?", "权重同步：是否完整？是否执行量化后处理？prefix / KV 是否失效？"),
    bi("Buffer deletes after sampling? Resume restores optimizer, sampler, unconsumed data, versions?", "buffer 采样后是否删除？恢复时是否还原优化器、采样器、未消费数据与版本？")
  ];
  var MODS = [["trajectory", C.amber, bi("own", "自持")], ["algorithm", C.amber, bi("own", "自持")], ["learner", C.amber, bi("own / reuse", "自持/复用")],
    ["rollout", C.teal, bi("reuse", "复用")], ["runtime", C.teal, bi("reuse", "复用")], ["evaluation", C.blue, bi("define", "定义")]];
  var PSEUDO = [
    "while not budget.exhausted():",
    "    traces  = rollout.collect(prompts, policy_version)",
    "    records = trajectory.encode(traces)",
    "    replay.add(records)",
    "    for spec in algorithm.plan_updates(replay):",
    "        batch = replay.sample(spec)",
    "        out   = learner.forward(batch, spec)",
    "        loss, metrics = algorithm.objective(out, batch)",
    "        learner.backward_and_step(loss, spec)",
    "        algorithm.update_targets_if_needed(learner)",
    "    if algorithm.should_publish():",
    "        policy_version = runtime.publish_weights(learner)"
  ];
  var TAKEAWAYS = [
    { c: C.amber, t: bi("An auditable batch", "一批可解码的标签"), b: bi("Save response spans after image expansion, truncation and packing. Check the first answer token and the stop token.", "保存图像展开、截断与打包后的回答区间。复查回答首词与停止符。") },
    { c: C.blue, t: bi("An admission log", "一份队列准入记录"), b: bi("Match prompt and response IDs before and after filtering. Count complete groups by length.", "按提示与回答 ID 核对过滤前后差异。按长度分桶，统计还有多少完整组。") },
    { c: C.teal, t: bi("A probability trace", "一次同版概率对照"), b: bi("At identical weights and tokens, replay the sampling support before attributing a gap to queued versions.", "固定权重和 token，重放采样候选集，再判断剩下的差异是否来自版本滞后。") },
    { c: C.violet, t: bi("One reference update", "一次可重放的更新"), b: bi("Compare the loss denominator, gradient and next parameter values before increasing concurrency.", "增大并发前，逐项对齐损失分母、梯度与更新后的参数。") },
    { c: C.coral, t: bi("A cost and quality report", "一份达标成本报告"), b: bi("Separate startup costs, long-problem scores and GPU-hours to target. Report misses alongside successful runs.", "单列启动开销、长题得分和达标 GPU 小时。保留未达标的运行记录。") }
  ];
  var TRACKS = [
    { s: "\\mu", c: C.blue, n: bi("behavior", "行为策略"), d: bi("What the engine actually sampled (rollout logprobs).", "引擎实际采样的分布（rollout logprob）。") },
    { s: "\\pi_{\\text{old}}", c: C.teal, n: bi("old / proximal", "旧策略"), d: bi("Trainer recompute at step start, frozen.", "步首由训练端重算，固定不变。") },
    { s: "\\pi_\\theta", c: C.amber, n: bi("current", "当前策略"), d: bi("Differentiable, being updated.", "可微，正在被更新。") },
    { s: "\\pi_{\\text{ref}},\\ \\pi_{\\text{T}}", c: C.violet, n: bi("anchor / teacher", "参考 / 教师"), d: bi("KL anchor or distillation signal.", "KL 锚点或蒸馏信号。") }
  ];

  // ============================================================ RENDERERS
  function table(el, head, rows) {
    var h = "<table><thead><tr>" + head.map(function (x) { return "<th>" + esc(T(x)) + "</th>"; }).join("") + "</tr></thead><tbody>";
    rows.forEach(function (r) { h += "<tr>" + r.map(function (x) { return "<td>" + md(T(x)) + "</td>"; }).join("") + "</tr>"; });
    el.innerHTML = h + "</tbody></table>";
  }

  // --- methods
  var curMethod = "ppo";
  var auditChoice = { sft: 0, dpo: 0, ppo: 0, opd: 0 };
  // All numbers in these checks are constructed, with one variable changed per pair.
  var audits = {
    sft: {
      question: bi("One short answer has 1 supervised token and one long answer has 3. How much of the loss weight goes to the long one?", "一个短回答有 1 个有效 token，长回答有 3 个。长回答占总损失权重的多少？"),
      variants: [bi("Token mean", "按 token 平均"), bi("Sequence mean", "按回答平均")],
      result: function (i) { return i ? "3 × 1/6 = 50%" : "3 × 1/4 = 75%"; },
      reason: bi("A change of denominator alone shifts the balance. Split the batch across two ranks and compare the gradient against the intended full-batch mean.", "只改分母，两个回答的相对权重就变了。把这批样本拆到两张卡，再用选定的整批均值复核梯度。"),
      href: "#sft-loss", link: bi("Check the mask", "检查回答掩码")
    },
    dpo: {
      question: bi("The policy’s preferred-minus-rejected log score is 1 and β = 1. What if a cache returns a reference gap of 1.5 from another image instead of 0.5?", "策略对优选与拒选回答的对数概率差为 1，β = 1。参考模型的差值是 0.5，若缓存误命中另一张图的 1.5，会怎样？"),
      variants: [bi("Matching image", "同图参考分数"), bi("Stale image", "错图缓存")],
      result: function (i) {
        var diff = (i ? 1.5 : 0.5) - 1;
        return "ψ⁺ = σ(" + diff + ") = " + (1 / (1 + Math.exp(-diff))).toFixed(3);
      },
      reason: bi("An incorrect cache hit increases this pair’s weight. Bypass the cache on the same crop and verify both candidate scores before reusing it.", "错图会放大这对样本的权重。对同一裁切关掉缓存重算两个回答，分数一致后再恢复复用。"),
      href: "#multimodal", link: bi("Move the obstacle", "移动障碍物")
    },
    ppo: {
      question: bi("The token ratio is 1.4 with a clip range of [0.8, 1.2]. Does exceeding the upper bound always stop its gradient?", "一个 token 的概率比为 1.4，裁剪区间为 [0.8, 1.2]。超过上界就一定没有梯度吗？"),
      variants: [bi("Advantage +1", "优势 +1"), bi("Advantage −1", "优势 −1")],
      result: function (i) {
        var a = i ? -1 : 1, raw = 1.4 * a, clipped = 1.2 * a;
        return "J = min(" + raw + ", " + clipped + ") = " + Math.min(raw, clipped) + "  ·  ψ = " + (raw < clipped ? raw : 0);
      },
      reason: bi("With positive advantage the objective is flat here. With negative advantage, raising this token’s probability makes the objective worse. Check the derivative with respect to log probability before averaging.", "优势为正时，此处目标封顶。优势为负时，继续提高这个词的概率会让目标变差。先逐项核对目标对对数概率的导数，再做平均。"),
      href: "#loop", link: bi("Trace the ratio", "追踪概率比")
    },
    opd: {
      question: bi("The student assigned 0.25 to the sampled token. The teacher gives it 0.5 at the correct prefix and 0.125 at the previous one. Which way does the update point?", "学生给采样词的概率为 0.25。教师在正确前缀给 0.5，在前一个位置给 0.125。更新方向会怎样变化？"),
      variants: [bi("Same prefix", "同一前缀"), bi("One token early", "提前一词")],
      result: function (i) {
        var teacher = i ? 0.125 : 0.5;
        return "ψ = ln(" + teacher + " / 0.25) = " + Math.log(teacher / 0.25).toFixed(3);
      },
      reason: bi("One position error flips the sign. Replay a saved student prefix and check the teacher’s next-token index. For robot recovery, align the visited state before comparing action targets.", "取错一位就会翻转符号。保存学生实际访问的前缀，复查教师打分位置。换成机器人恢复动作时，先核对师生面对的是否同一个状态。"),
      href: "#robotics", link: bi("Inspect recovery states", "查看恢复状态")
    }
  };
  function renderAudit() {
    var audit = audits[curMethod], selected = auditChoice[curMethod], el = $("#method-audit");
    var citation = curMethod === "ppo"
      ? ' · <a href="https://spinningup.openai.com/en/latest/algorithms/ppo.html">PPO-Clip</a>'
      : curMethod === "dpo" ? ' · <a href="https://arxiv.org/abs/2305.18290">DPO</a>' : "";
    el.innerHTML = '<p class="eyebrow">' + (lang === "zh" ? "构造算例" : "Worked example") + citation + "</p>" +
      "<h3>" + esc(T(audit.question)) + '</h3><div class="choices">' +
      audit.variants.map(function (v, i) { return '<button type="button" aria-pressed="' + (i === selected) + '">' + esc(T(v)) + "</button>"; }).join("") +
      '</div><output id="audit-result"></output><p>' + esc(T(audit.reason)) + '</p><a href="' + audit.href + '">' + esc(T(audit.link)) + " →</a>";
    var output = $("#audit-result");
    output.textContent = audit.result(selected);
    var buttons = $$("button", el);
    buttons.forEach(function (b, i) {
      b.addEventListener("click", function () {
        auditChoice[curMethod] = i;
        buttons.forEach(function (button, j) { button.setAttribute("aria-pressed", String(i === j)); });
        output.textContent = audit.result(i);
      });
    });
  }
  function renderMethods() {
    $("#methods").innerHTML = METHODS.map(function (m) {
      return '<button class="chip" data-m="' + m.id + '" aria-pressed="' + (m.id === curMethod) + '">' + esc(T(m.name)) + "</button>";
    }).join("");
    var m = METHODS.filter(function (x) { return x.id === curMethod; })[0];
    var sys = m.regime === "systems";
    $("#method-card").innerHTML =
      '<div><span class="mlabel" style="color:var(--cyan)">' + (lang === "zh" ? "数据来源 μ" : "DATA SOURCE μ") + '</span><div class="mval">' + esc(T(m.mu)) + "</div>" +
      '<span class="regime" style="color:' + (sys ? "var(--coral)" : "var(--blue)") + '">' +
      (sys ? (lang === "zh" ? "在线采样 · 记录策略版本" : "ONLINE · RECORD THE POLICY VERSION") : (lang === "zh" ? "固定数据 · 保存标签与分母" : "OFFLINE · SAVE LABELS AND DENOMINATOR")) + "</span></div>" +
      '<div><span class="mlabel" style="color:var(--amber)">' + (lang === "zh" ? "TOKEN 权重 ψ" : "TOKEN WEIGHT ψ") + '</span><div class="mval overflow-x">' + tex(m.psi, false) + '</div><p class="muted" style="margin-top:14px;font-size:15px">' + esc(T(m.note)) + "</p></div>";
    $$("#methods .chip").forEach(function (b) { b.addEventListener("click", function () {
      curMethod = b.dataset.m;
      renderMethods();
      $('#methods [data-m="' + curMethod + '"]').focus({ preventScroll: true });
    }); });
    renderMath($("#method-card"));
    renderAudit();
  }

  // --- stack
  var curLayer = 0;
  function renderLayers() {
    $("#layers").innerHTML = LAYERS.map(function (L, i) {
      return '<button class="layer" style="--c:' + L.c + '" data-l="' + i + '" aria-pressed="' + (i === curLayer) + '">' +
        '<span class="ix">0' + (i + 1) + '</span><span class="nm">' + esc(T(L.name)) + '</span><span class="sub">' + esc(T(L.does)) + "</span></button>";
    }).join("");
    $$("#layers .layer").forEach(function (b) {
      b.addEventListener("click", function () { curLayer = +b.dataset.l; renderLayers(); });
    });
    var L = LAYERS[curLayer];
    var d = $("#layer-detail");
    d.style.setProperty("--c", L.c);
    d.innerHTML = '<span class="tag" style="color:' + L.c + '">' + (lang === "zh" ? "第 " + (curLayer + 1) + " 层" : "Layer 0" + (curLayer + 1)) + "</span>" +
      "<h3>" + esc(T(L.name)) + '</h3><p class="mono" style="font-size:13.5px;color:var(--muted)">' + esc(T(L.does)) + "</p>" +
      '<div class="tools">' + L.tools.map(function (t) { return "<span>" + esc(t) + "</span>"; }).join("") + "</div>" +
      '<ul class="notes">' + L.notes.map(function (n) { return "<li>" + md(T(n)) + "</li>"; }).join("") + "</ul>";
  }

  // --- calculators
  function slider(id, label, min, max, step, val, fmt) {
    return '<div class="row"><label for="' + id + '">' + label + '</label><input type="range" id="' + id + '" min="' + min + '" max="' + max + '" step="' + step + '" value="' + val + '"><output id="' + id + '-o"></output></div>';
  }
  function bars(rows, max, log) {
    return rows.map(function (r) {
      var w = log ? Math.max(0.5, 100 * Math.log10(1 + r.v) / Math.log10(1 + max)) : Math.max(0.4, 100 * r.v / max);
      return '<div class="bar" style="--c:' + r.c + '"><span class="k">' + esc(r.k) + '</span><div class="track"><div class="fill" style="width:' + w.toFixed(2) + '%"></div></div><span class="v">' + r.s + "</span></div>";
    }).join("");
  }
  function fill(inp) { var p = (inp.value - inp.min) / (inp.max - inp.min) * 100; inp.style.setProperty("--p", p + "%"); }
  function gb(x) { return x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2); }

  var DK = [512, 1024, 2048, 3072, 4096, 5120, 7168, 8192, 12288, 16384];
  function setupCalcs() {
    var L = lang === "zh";
    // LoRA
    var el = $("#calc-lora");
    var st = { dk: el.dataset.dk || 4, r: el.dataset.r || 8 };
    el.innerHTML = slider("lo-dk", "d = k", 0, DK.length - 1, 1, st.dk) + slider("lo-r", "rank r", 1, 256, 1, st.r) +
      '<div class="big-number" id="lo-pct"></div><p class="fine" id="lo-txt"></p>';
    function upLoRA() {
      var d = DK[+$("#lo-dk").value], r = +$("#lo-r").value;
      el.dataset.dk = $("#lo-dk").value; el.dataset.r = r;
      $("#lo-dk-o").textContent = d; $("#lo-r-o").textContent = r;
      var tr = r * (d + d), full = d * d, pct = 100 * tr / full;
      $("#lo-pct").innerHTML = (pct < 1 ? pct.toFixed(2) : pct.toFixed(1)) + "%<small>" + (L ? "可训练" : "trainable") + "</small>";
      $("#lo-txt").textContent = (L ? "每个投影矩阵：" : "Per projection: ") + tr.toLocaleString() + (L ? " 个可训练参数，对比 " : " trainable vs ") + full.toLocaleString() + (L ? "（全量）。" : " (full).");
      $$("#calc-lora input").forEach(fill);
    }
    $$("#calc-lora input").forEach(function (i) { i.addEventListener("input", upLoRA); }); upLoRA();

    // memory per parameter
    var em = $("#calc-mem");
    var psi0 = em.dataset.psi || 7;
    em.innerHTML = slider("me-psi", L ? "模型 Ψ (B)" : "model Ψ (B)", 0.5, 72, 0.5, psi0) + '<div class="bars" id="me-bars"></div><p class="fine">' +
      (L ? "权重与优化器状态，未计激活；LoRA/QLoRA 另加 adapter 及其优化器状态。QLoRA 的 NF4 约 0.5 字节/参数（含量化常数略高）。" :
        "Weights and optimizer state, before activations; LoRA/QLoRA add adapters and their optimizer state. NF4 is about 0.5 byte/param (slightly more with quantization constants).") + "</p>";
    function upMem() {
      var p = +$("#me-psi").value; em.dataset.psi = p; $("#me-psi-o").textContent = p + "B";
      var rows = [{ k: L ? "全参数 Adam" : "Full FT (Adam)", v: 16 * p, c: "var(--coral)" }, { k: L ? "LoRA bf16 基座" : "LoRA, bf16 base", v: 2 * p, c: "var(--amber)" }, { k: L ? "QLoRA NF4 基座" : "QLoRA, NF4 base", v: 0.5 * p, c: "var(--teal)" }];
      rows.forEach(function (r) { r.s = "≈ " + gb(r.v) + " GB"; });
      $("#me-bars").innerHTML = bars(rows, 16 * p);
      fill($("#me-psi"));
    }
    $("#me-psi").addEventListener("input", upMem); upMem();

    // ZeRO
    var ez = $("#calc-zero");
    var zs = { psi: ez.dataset.psi || 7.5, n: ez.dataset.n || 6 };
    var NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
    ez.innerHTML = slider("ze-psi", L ? "模型 Ψ (B)" : "model Ψ (B)", 0.5, 200, 0.5, zs.psi) + slider("ze-n", L ? "GPU 数 N" : "GPUs N", 0, NS.length - 1, 1, zs.n) +
      '<div class="bars" id="ze-bars"></div><p class="fine">' + (L ? "K = 12（混合精度 Adam）。默认值 Ψ = 7.5B、N = 64 即 ZeRO 论文示例：120 / 31.4 / 16.6 / 1.9 GB。对数刻度。" :
        "K = 12 (mixed-precision Adam). Defaults Ψ = 7.5B, N = 64 reproduce the ZeRO paper: 120 / 31.4 / 16.6 / 1.9 GB. Log scale.") + "</p>";
    function upZero() {
      var p = +$("#ze-psi").value, n = NS[+$("#ze-n").value], K = 12;
      ez.dataset.psi = p; ez.dataset.n = $("#ze-n").value;
      $("#ze-psi-o").textContent = p + "B"; $("#ze-n-o").textContent = n;
      var rows = [
        { k: "DDP", v: (4 + K) * p, c: "var(--coral)" },
        { k: "ZeRO-1", v: 4 * p + K * p / n, c: "var(--amber)" },
        { k: "ZeRO-2", v: 2 * p + (2 + K) * p / n, c: "var(--violet)" },
        { k: "ZeRO-3 / FSDP2", v: (4 + K) * p / n, c: "var(--teal)" }];
      rows.forEach(function (r) { r.s = gb(r.v) + " GB"; });
      $("#ze-bars").innerHTML = bars(rows, rows[0].v, true);
      $$("#calc-zero input").forEach(fill);
    }
    $$("#calc-zero input").forEach(function (i) { i.addEventListener("input", upZero); }); upZero();

    // step time
    var es = $("#calc-step");
    var sv = es.dataset.v ? JSON.parse(es.dataset.v) : { g: 60, r: 8, t: 30, w: 12 };
    es.innerHTML = slider("st-g", L ? "生成 T_gen" : "T_gen (s)", 1, 120, 1, sv.g) + slider("st-r", L ? "奖励 T_rew" : "T_rew (s)", 0, 60, 1, sv.r) +
      slider("st-t", L ? "训练 T_train" : "T_train (s)", 1, 120, 1, sv.t) + slider("st-w", L ? "同步 T_w" : "T_w (s)", 0, 60, 1, sv.w) +
      '<div class="gantt" id="st-gantt"></div><div class="legend"><span><i style="background:var(--teal)"></i>' + (L ? "生成" : "generate") + '</span><span><i style="background:var(--amber)"></i>' + (L ? "奖励" : "reward") +
      '</span><span><i style="background:var(--blue)"></i>' + (L ? "训练" : "train") + '</span><span><i style="background:var(--coral)"></i>' + (L ? "权重同步" : "weight sync") + '</span></div><p class="fine" id="st-txt"></p>';
    function upStep() {
      var g = +$("#st-g").value, r = +$("#st-r").value, t = +$("#st-t").value, w = +$("#st-w").value;
      es.dataset.v = JSON.stringify({ g: g, r: r, t: t, w: w });
      $("#st-g-o").textContent = g + "s"; $("#st-r-o").textContent = r + "s"; $("#st-t-o").textContent = t + "s"; $("#st-w-o").textContent = w + "s";
      var seq = g + r + t + w, pipe = Math.max(g + r, t) + w, M = seq;
      function blk(x0, d, c, lbl) { return d <= 0 ? "" : '<div class="blk" style="left:' + (100 * x0 / M) + "%;width:" + (100 * d / M) + "%;background:" + c + '">' + lbl + "</div>"; }
      var saved = pipe - (Math.max(g + r, t / 2) + w);
      $("#st-gantt").innerHTML =
        '<div class="lane"><span>' + (L ? "串行" : "sequential") + '</span><div class="tl">' + blk(0, g, "var(--teal)", "gen") + blk(g, r, "var(--amber)", "") + blk(g + r, t, "var(--blue)", "train") + blk(g + r + t, w, "var(--coral)", "") + "</div></div>" +
        '<div class="lane"><span>' + (L ? "流水化·生成" : "pipelined · gen") + '</span><div class="tl">' + blk(0, g, "var(--teal)", "gen") + blk(g, r, "var(--amber)", "") + "</div></div>" +
        '<div class="lane"><span>' + (L ? "流水化·训练" : "pipelined · train") + '</span><div class="tl">' + blk(0, t, "var(--blue)", "train") + blk(Math.max(g + r, t), w, "var(--coral)", "") + "</div></div>";
      $("#st-txt").innerHTML = (L ? "串行 " : "Sequential ") + "<b class='acc'>" + seq + "s</b> · " + (L ? "流水化 ≈ " : "pipelined ≈ ") + "<b class='acc'>" + pipe + "s</b> (" + (seq / pipe).toFixed(2) + "×). " +
        (L ? "假设允许一步滞后、两侧资源独立、同步串行。训练耗时减半，稳态每步还能省 " + saved + " 秒。" : "Assume one step of lag, independent resources and serial weight sync. Halving training time would save another " + saved + " s per steady-state step.");
      $$("#calc-step input").forEach(fill);
    }
    $$("#calc-step input").forEach(function (i) { i.addEventListener("input", upStep); }); upStep();
  }

  // --- loop diagram (SVG)
  function renderLoop() {
    var L = lang === "zh";
    var nodes = [
      { x: 300, y: 70, t: L ? "提示 / 任务" : "Prompts / tasks", s: "", c: "#8c94a8" },
      { x: 500, y: 175, t: L ? "Rollout 引擎" : "Rollout engine", s: "vLLM · SGLang", c: "#3fe0b8" },
      { x: 500, y: 345, t: L ? "奖励 · 环境 · 验证器" : "Reward · env · verifier", s: "", c: "#ffb547" },
      { x: 300, y: 450, t: L ? "优势估计" : "Advantage", s: "GAE · group norm", c: "#a98bff" },
      { x: 100, y: 345, t: L ? "学习器更新" : "Learner update", s: "FSDP2 · DeepSpeed · Megatron", c: "#5f9dff" },
      { x: 100, y: 175, t: L ? "发布权重" : "Publish weights", s: L ? "版本 v+1" : "version v+1", c: "#ff6f73" }
    ];
    var s = '<svg class="loop-svg" viewBox="-20 0 640 520" role="img" aria-label="RL loop"><defs><filter id="glow"><feGaussianBlur stdDeviation="3"/></filter></defs>';
    s += '<ellipse cx="300" cy="260" rx="200" ry="190" fill="none" stroke="rgba(255,255,255,0.08)"/>';
    s += '<path id="orbit" d="M300,70 A200,190 0 1,1 299.9,70" fill="none" stroke="none"/>';
    s += '<circle r="5" fill="#fff" filter="url(#glow)"><animateMotion dur="7s" repeatCount="indefinite"><mpath href="#orbit"/></animateMotion></circle>';
    s += '<circle r="2.5" fill="#fff"><animateMotion dur="7s" repeatCount="indefinite"><mpath href="#orbit"/></animateMotion></circle>';
    s += '<text x="300" y="255" text-anchor="middle" fill="#5b6478" font-size="13" letter-spacing="3">' + (L ? "一个 RL 步" : "ONE RL STEP") + "</text>";
    s += '<text x="300" y="278" text-anchor="middle" fill="#5b6478" font-size="11">μ = π_θ</text>';
    nodes.forEach(function (n) {
      s += '<g><rect x="' + (n.x - 95) + '" y="' + (n.y - 30) + '" width="190" height="' + (n.s ? 60 : 44) + '" rx="10" fill="#0a0d15" stroke="' + n.c + '" stroke-opacity="0.7"/>';
      s += '<text x="' + n.x + '" y="' + (n.y - (n.s ? 6 : -1)) + '" text-anchor="middle" fill="' + n.c + '" font-size="13.5" font-family="Inter, Noto Sans SC, sans-serif" font-weight="500">' + esc(n.t) + "</text>";
      if (n.s) s += '<text x="' + n.x + '" y="' + (n.y + 15) + '" text-anchor="middle" fill="#8c94a8" font-size="10.5">' + esc(n.s) + "</text>";
      s += "</g>";
    });
    s += "</svg>";
    $("#loop-diagram").innerHTML = s;
    $("#tracks").innerHTML = TRACKS.map(function (t) {
      return '<div class="ptrack" style="--c:' + t.c + '"><div class="sym">' + tex(t.s) + '</div><div class="nm">' + esc(T(t.n)) + "</div><p>" + esc(T(t.d)) + "</p></div>";
    }).join("");
    renderMath($("#tracks"));
  }

  // --- tables
  function renderTables() {
    table($("#tbl-step"), [bi("Case", "案例"), bi("Setup", "配置"), bi("Result", "结果"), bi("Lesson", "说明")], STEP_ROWS);
    table($("#tbl-async"), [bi("Mechanism", "机制"), bi("What it constrains", "它实际约束什么"), bi("What it does NOT guarantee", "它不保证什么")], ASYNC_ROWS);
    var p = document.createElement("p"); p.className = "fine"; p.style.cssText = "padding:14px 18px;margin:0;border-top:1px solid var(--line)"; p.textContent = T(ASYNC_FW);
    $("#tbl-async").appendChild(p);
    table($("#tbl-cons"), [bi("Error source", "误差来源"), bi("What to do", "需要解决什么"), bi("Representative mechanism", "代表性机制")], CONS_ROWS);
    table($("#tbl-free"), [bi("Freedom", "自由度"), bi("Typical research change", "典型研究改动"), bi("Control you actually need", "实际需要的控制")], FREE_ROWS);
    table($("#tbl-entry"), [bi("Route", "路线"), bi("Built-in entry points", "内置入口"), bi("Beyond that, you modify", "超出接口后要改哪里")], ENTRY_ROWS);
  }

  // --- landscape
  var curFilter = "all";
  function renderLandscape() {
    $("#filters").innerHTML = FILTERS.map(function (f) { return '<button class="chip" data-f="' + f[0] + '" aria-pressed="' + (f[0] === curFilter) + '">' + esc(T(f[1])) + "</button>"; }).join("");
    $$("#filters .chip").forEach(function (b) { b.addEventListener("click", function () { curFilter = b.dataset.f; renderLandscape(); }); });
    $("#frameworks").innerHTML = FRAMEWORKS.map(function (f) {
      var on = curFilter === "all" || f.tags.indexOf(curFilter) >= 0;
      return '<div class="card accent-top fw' + (on ? "" : " dim") + '" style="--c:' + f.c + '"><div class="name">' + esc(f.n) + '</div><div class="be">' + esc(f.be) + "</div><p>" + esc(T(f.d)) + "</p></div>";
    }).join("");
    $("#landscape-extra").innerHTML = LAND_EXTRA.map(function (x) {
      return '<div class="card" style="--c:' + x.c + '"><span class="tag">' + esc(T(x.t)) + '</span><p style="font-size:14px">' + esc(T(x.b)) + "</p></div>";
    }).join("");
  }

  // --- decision
  var q1 = null, q2 = null;
  function renderDecision() {
    $("#q2").className = "q " + (q1 === "yes" ? "on" : "off");
    $$("[data-q1]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.q1 === q1)); });
    $$("[data-q2]").forEach(function (b) { b.disabled = q1 !== "yes"; b.setAttribute("aria-pressed", String(b.dataset.q2 === q2)); });
    var key = q1 === "no" ? "offline" : q1 === "yes" && q2 === "yes" ? "reuse" : q1 === "yes" && q2 === "no" ? "own" : null;
    var a = $("#answer");
    if (!key) {
      a.innerHTML = '<span class="tag">' + (lang === "zh" ? "试算" : "Try it") + "</span><h3>" + (lang === "zh" ? "一次异步 GRPO 改动" : "An asynchronous GRPO change") + '</h3><p class="muted">' +
        (lang === "zh" ? "在线采样先选「是」。若只需修改组内优势，第二问也可以选「是」。若接口看不到缺失的回答，切换第二问，比较需要接管的环节。" : "Choose Yes for online sampling. A new advantage formula may fit an existing hook. Switch the second answer if that hook never sees the dropped responses.") + "</p>";
      a.style.removeProperty("--c");
      return;
    }
    var A = ANSWERS[key];
    a.style.setProperty("--c", A.c);
    a.innerHTML = '<span class="tag" style="color:' + A.c + '">' + (lang === "zh" ? "建议" : "Recommendation") + "</span><h3>" + esc(T(A.t)) + "</h3><ul>" + A.items.map(function (i) { return "<li>" + md(T(i)) + "</li>"; }).join("") + "</ul>";
  }
  $$("[data-q1]").forEach(function (b) { b.addEventListener("click", function () { q1 = b.dataset.q1; if (q1 === "no") q2 = null; renderDecision(); }); });
  $$("[data-q2]").forEach(function (b) { b.addEventListener("click", function () { q2 = b.dataset.q2; renderDecision(); }); });

  function renderCompose() {
    $("#special").innerHTML = SPECIAL.map(function (x) { return '<div class="card accent-top" style="--c:' + x.c + '"><span class="tag">' + esc(T(x.t)) + '</span><p style="font-size:14px">' + esc(T(x.b)) + "</p></div>"; }).join("");
    function checklist(el, items, key) {
      var done = {};
      try { done = JSON.parse(localStorage.getItem(key) || "{}"); } catch (e) {}
      el.innerHTML = items.map(function (x, i) { return '<li data-i="' + i + '" class="' + (done[i] ? "done" : "") + '"><span class="bx"></span><span>' + md(T(x)) + "</span></li>"; }).join("");
      $$("li", el).forEach(function (li) {
        li.addEventListener("click", function () {
          li.classList.toggle("done"); done[li.dataset.i] = li.classList.contains("done");
          try { localStorage.setItem(key, JSON.stringify(done)); } catch (e) {}
        });
      });
    }
    checklist($("#contract"), CONTRACT, "pt101-contract");
    checklist($("#codecheck"), CODECHECK, "pt101-codecheck");
    $("#mods").innerHTML = MODS.map(function (m) { return '<div style="--c:' + m[1] + ';border-color:color-mix(in srgb,' + m[1] + ' 35%, transparent)">' + m[0] + "<small>" + esc(T(m[2])) + "</small></div>"; }).join("");
    var hl = [4, 7, 8];
    $("#pseudo").innerHTML = PSEUDO.map(function (l, i) { return hl.indexOf(i) >= 0 ? '<span class="hl">' + esc(l) + "</span>" : esc(l); }).join("\n");
    $("#takeaways-list").innerHTML = TAKEAWAYS.map(function (x, i) {
      return '<div class="tk" style="--c:' + x.c + '"><span class="ix">0' + (i + 1) + "</span><h3>" + esc(T(x.t)) + "</h3><p>" + esc(T(x.b)) + "</p></div>";
    }).join("");
  }

  // ============================================================ ANATOMY
  var AN = window.ANATOMY || null;
  var CIRC = ["", "①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩", "⑪", "⑫", "⑬"];
  var curAtom = null, curRecipe = "slime", curPos = 9, curCell = null, picked = { 8: true, 9: true, 10: true };
  var PRESETS = [
    { id: "grpo", n: bi("New advantage + surrogate", "新优势 + 新目标"), pos: [7, 8] },
    { id: "ent", n: bi("Entropy / full KL", "熵 / 全词表 KL"), pos: [8, 9, 10] },
    { id: "replay", n: bi("Prioritized replay", "优先级回放"), pos: [1, 4, 5, 6] },
    { id: "agent", n: bi("Agent rollout + reward", "Agent rollout + 奖励"), pos: [2, 3, 5] },
    { id: "q", n: bi("Q-critic + target", "Q critic + target"), pos: [11, 12, 13] }
  ];
  function fwName(id) { for (var i = 0; i < AN.FW.length; i++) if (AN.FW[i].id === id) return T(AN.FW[i].n); return id; }
  function posOf(n) { for (var i = 0; i < AN.POS.length; i++) if (AN.POS[i].n === n) return AN.POS[i]; return null; }
  function lvKey(l) { return l === null || l === undefined ? null : String(l); }
  function badge(l, extra) {
    var k = lvKey(l);
    if (k === null) return '<span class="lv nr"' + (extra || "") + '>·</span>';
    var L = AN.LEVELS[k];
    return '<span class="lv" style="--c:' + L.c + '"' + (extra || "") + ">" + L.k + "</span>";
  }
  function atomName(id) { for (var i = 0; i < AN.ATOMS.length; i++) if (AN.ATOMS[i].id === id) return T(AN.ATOMS[i].n); return id; }

  function renderAtoms() {
    var h = "";
    Object.keys(AN.GROUPS).forEach(function (g) {
      var G = AN.GROUPS[g];
      h += '<div class="atom-g"><span class="gl" style="color:' + G.c + '">' + esc(T(G.n)) + "</span>";
      AN.ATOMS.filter(function (a) { return a.g === g; }).forEach(function (a) {
        h += '<button class="chip atom" style="--c:' + G.c + '" data-atom="' + a.id + '" aria-pressed="' + (curAtom === a.id) + '">' + esc(T(a.n)) + "</button>";
      });
      h += "</div>";
    });
    $("#atoms").innerHTML = h;
    $$("#atoms .atom").forEach(function (b) { b.addEventListener("click", function () { curAtom = curAtom === b.dataset.atom ? null : b.dataset.atom; renderAtoms(); renderRecipes(); }); });
  }
  function renderRecipes() {
    var cols = ["exec", "gen", "orch", "model"];
    var h = '<table class="recipes"><thead><tr><th>' + (lang === "zh" ? "路线" : "Route") + "</th>" +
      cols.map(function (g) { return "<th>" + esc(T(AN.GROUPS[g].n)) + "</th>"; }).join("") + "</tr></thead><tbody>";
    AN.RECIPES.forEach(function (r) {
      var has = !curAtom || cols.some(function (g) { return r[g].indexOf(curAtom) >= 0; });
      h += '<tr data-r="' + r.id + '" class="' + (has ? "" : "dim") + (r.id === curRecipe ? " on" : "") + '"><td>' + esc(fwName(r.id)) + "</td>" + cols.map(function (g) {
        return "<td>" + (r[g].length ? r[g].map(function (a) {
          return '<span class="atom-tag' + (curAtom === a ? " hit" : "") + '" style="--c:' + AN.GROUPS[g].c + '">' + esc(atomName(a)) + "</span>";
        }).join("") : '<span class="faint">—</span>') + "</td>";
      }).join("") + "</tr>";
    });
    $("#recipes").innerHTML = h + "</tbody></table>";
    $$("#recipes tr[data-r]").forEach(function (tr) { tr.addEventListener("click", function () { curRecipe = tr.dataset.r; renderRecipes(); }); });
    var R = null; AN.RECIPES.forEach(function (r) { if (r.id === curRecipe) R = r; });
    var zh = lang === "zh";
    $("#recipe-detail").innerHTML = '<span class="tag" style="color:var(--amber)">' + (zh ? "配方" : "Recipe") + "</span><h3>" + esc(fwName(R.id)) + "</h3>" +
      '<dl class="kv"><dt>' + (zh ? "数据面" : "Data plane") + "</dt><dd>" + md(T(R.data)) + "</dd><dt>" + (zh ? "权重 / 布局" : "Weights / placement") + "</dt><dd>" + md(T(R.sync)) + "</dd></dl>" +
      '<p class="edge-h">' + (zh ? "组合边界" : "Composition limits") + '</p><ul class="edge">' + R.edge.map(function (e) { return "<li>" + md(T(e)) + "</li>"; }).join("") + "</ul>";
  }

  function renderAxes() {
    $("#axes").innerHTML = AN.AXES.map(function (A) {
      return '<div class="axis" style="--c:' + A.c + '"><div class="ah"><span class="tag">' + esc(T(A.t)) + '</span><p class="who">' + md(T(A.who)) + '</p></div><div class="poles n' + A.poles.length + '">' + A.poles.map(function (p, i) {
        return (i ? '<span class="vs">↔</span>' : "") + '<div class="pole"><b>' + esc(T(p.n)) + '</b><p class="gain">＋ ' + md(T(p.g)) + '</p><p class="pay">− ' + md(T(p.p)) + "</p></div>";
      }).join("") + "</div></div>";
    }).join("");
    // map: x = connective layer (thin → platform); lanes = backbones shipped
    var W = 1000, Hh = 330, x0 = 70, x1 = 960, yMg = 120, yHf = 220, zh = lang === "zh";
    var s = '<svg viewBox="0 0 ' + W + " " + Hh + '" class="anat-svg" role="img" aria-label="map">';
    s += '<line x1="' + x0 + '" y1="' + yMg + '" x2="' + x1 + '" y2="' + yMg + '" class="lane"/><line x1="' + x0 + '" y1="' + yHf + '" x2="' + x1 + '" y2="' + yHf + '" class="lane"/>';
    s += '<text x="' + x0 + '" y="' + (yMg - 14) + '" class="lane-t">' + (zh ? "Megatron 底座" : "Megatron backbone") + "</text>";
    s += '<text x="' + x0 + '" y="' + (yHf + 26) + '" class="lane-t">' + (zh ? "HF 模型 · FSDP2 / ZeRO 底座" : "HF model · FSDP2 / ZeRO backbone") + "</text>";
    s += '<line x1="' + x0 + '" y1="300" x2="' + x1 + '" y2="300" class="axisl"/><path d="M' + (x1 - 8) + ' 295 L' + x1 + ' 300 L' + (x1 - 8) + ' 305" class="axisl" fill="none"/>';
    s += '<text x="' + x0 + '" y="322" class="ax-t">' + (zh ? "薄连接层：数学离后端只隔几个文件" : "thin connective layer: few files between math and backend") + '</text><text x="' + x1 + '" y="322" text-anchor="end" class="ax-t">' + (zh ? "平台：多后端、多角色、多模式" : "platform: many backends, roles, modes") + "</text>";
    AN.MAP.forEach(function (m, i) {
      var x = x0 + 30 + m.x * (x1 - x0 - 60), top = m.b.indexOf("mg") >= 0 ? yMg : yHf, bot = m.b.indexOf("hf") >= 0 ? yHf : yMg;
      s += '<line x1="' + x + '" y1="' + top + '" x2="' + x + '" y2="' + bot + '" class="span"/>';
      if (m.b.indexOf("mg") >= 0) s += '<circle cx="' + x + '" cy="' + yMg + '" r="7" class="dot mg"/>';
      if (m.b.indexOf("hf") >= 0) s += '<circle cx="' + x + '" cy="' + yHf + '" r="7" class="dot hf"/>';
      s += '<text x="' + x + '" y="' + (top - 18 - (i % 2) * 24) + '" text-anchor="middle" class="fw-t">' + esc(fwName(m.id)) + "</text>";
    });
    $("#anat-map").innerHTML = s + "</svg>";
  }

  function renderFormula() {
    var el = $("#anat-formula"), zh = lang === "zh";
    el.innerHTML = '<div class="formula">' + AN.FORMULA.map(function (f) { return tex(f, true); }).join("") + '</div><div class="pos-chips">' +
      AN.POS.map(function (P) {
        return '<button class="chip pc" data-pos="' + P.n + '" style="--c:' + AN.GROUPS_POS[P.g].c + '" aria-pressed="' + (curPos === P.n) + '">' + CIRC[P.n] + " " + esc(T(P.t)) + "</button>";
      }).join("") + "</div>";
    renderMath(el);
    $$(".ft", el).forEach(function (n) {
      var m = /\bf(\d+)\b/.exec(n.className); if (!m) return;
      n.dataset.pos = m[1];
      var g = posOf(+m[1]).g; n.style.setProperty("--c", AN.GROUPS_POS[g].c);
      if (+m[1] === curPos) n.classList.add("on");
    });
    el.onclick = function (e) {
      var t = e.target.closest(".ft, .pc"); if (!t) return;
      selectPos(+t.dataset.pos, true);
    };
    el.onmouseover = function (e) {
      $$(".ft.hov", el).forEach(function (n) { n.classList.remove("hov"); });
      var t = e.target.closest(".ft"); if (t) t.classList.add("hov");
    };
    el.onmouseleave = function () { $$(".ft.hov", el).forEach(function (n) { n.classList.remove("hov"); }); };
  }
  function selectPos(n, scroll) {
    curPos = n; curCell = null;
    $$("#anat-formula .ft").forEach(function (x) { x.classList.toggle("on", +x.dataset.pos === n); });
    $$("#anat-formula .pc").forEach(function (x) { x.setAttribute("aria-pressed", String(+x.dataset.pos === n)); });
    renderAddr(); renderAddrDetail();
  }
  function renderLadder() {
    $("#ladder").innerHTML = ["0", "1", "2", "3", "4", "own"].map(function (k) {
      var L = AN.LEVELS[k];
      return '<div class="rung" style="--c:' + L.c + '"><span class="lv" style="--c:' + L.c + '">' + L.k + "</span><b>" + esc(T(L.n)) + "</b><small>" + esc(T(L.d)) + "</small></div>";
    }).join("") + '<div class="rung" style="--c:var(--faint)"><span class="lv nr">·</span><b>' + (lang === "zh" ? "未审查" : "Not reviewed") + "</b><small>" +
      (lang === "zh" ? "源码审查未覆盖；使用前请自行核对。" : "Not covered by the source review; check before relying on it.") + "</small></div>";
  }
  function renderAddr() {
    var zh = lang === "zh", h = '<table class="addr"><thead><tr><th class="ck"></th><th>' + (zh ? "位置" : "Position") + "</th>" +
      AN.FW.map(function (f) { return '<th class="fwc">' + esc(T(f.n)) + "</th>"; }).join("") + "</tr></thead><tbody>";
    var lastG = null;
    AN.POS.forEach(function (P) {
      if (P.g !== lastG) {
        lastG = P.g;
        h += '<tr class="grp"><td colspan="' + (AN.FW.length + 2) + '" style="color:' + AN.GROUPS_POS[P.g].c + '">' + esc(T(AN.GROUPS_POS[P.g].n)) + "</td></tr>";
      }
      h += '<tr data-p="' + P.n + '" class="' + (curPos === P.n ? "on" : "") + '" style="--c:' + AN.GROUPS_POS[P.g].c + '"><td class="ck"><input type="checkbox" aria-label="pick" data-pick="' + P.n + '"' + (picked[P.n] ? " checked" : "") + "></td>" +
        '<td class="pn"><span class="ix">' + CIRC[P.n] + "</span>" + esc(T(P.t)) + "<small>" + esc(T(P.d)) + "</small></td>" +
        AN.FW.map(function (f) {
          var cell = P.cells[f.id], l = cell ? cell[0] : null, on = curCell && curCell[0] === P.n && curCell[1] === f.id;
          return '<td class="cell' + (on ? " sel" : "") + '"><button data-cell="' + P.n + "|" + f.id + '" aria-label="' + esc(fwName(f.id)) + '">' + badge(l) + "</button></td>";
        }).join("") + "</tr>";
    });
    $("#addr").innerHTML = h + "</tbody></table>";
    $$("#addr [data-cell]").forEach(function (b) {
      b.addEventListener("click", function () { var p = b.dataset.cell.split("|"); curPos = +p[0]; curCell = [+p[0], p[1]]; renderFormulaMarks(); renderAddr(); renderAddrDetail();
        var d = $("#addr-detail").getBoundingClientRect(); if (d.top < 60 || d.top > window.innerHeight - 80) $("#addr-detail").scrollIntoView({ behavior: "smooth", block: "start" }); });
    });
    $$("#addr .pn").forEach(function (td) { td.addEventListener("click", function () { selectPos(+td.parentNode.dataset.p, false); renderFormulaMarks(); }); });
    $$("#addr [data-pick]").forEach(function (c) { c.addEventListener("change", function () { picked[+c.dataset.pick] = c.checked; renderFit(); }); });
  }
  function renderFormulaMarks() {
    $$("#anat-formula .ft").forEach(function (x) { x.classList.toggle("on", +x.dataset.pos === curPos); });
    $$("#anat-formula .pc").forEach(function (x) { x.setAttribute("aria-pressed", String(+x.dataset.pos === curPos)); });
  }
  function renderAddrDetail() {
    var P = posOf(curPos), zh = lang === "zh", el = $("#addr-detail"), G = AN.GROUPS_POS[P.g];
    el.style.setProperty("--c", G.c);
    var head = '<span class="tag" style="color:' + G.c + '">' + esc(T(G.n)) + '</span><h3><span class="ix">' + CIRC[P.n] + "</span> " + esc(T(P.t)) + ' <span class="tx">' + tex(P.term) + '</span></h3><p class="muted">' + esc(T(P.d)) + "</p>";
    var list = curCell ? [curCell[1]] : AN.FW.map(function (f) { return f.id; });
    var body = '<div class="addr-list">' + list.map(function (id) {
      var cell = P.cells[id];
      var txt = cell ? md(lang === "zh" ? cell[2] : cell[1]) : '<span class="faint">' + (zh ? "源码审查未覆盖这一位置。" : "Not covered by the source review.") + "</span>";
      var L = cell ? AN.LEVELS[lvKey(cell[0])] : null;
      return '<div class="ai"><div class="an">' + badge(cell ? cell[0] : null) + "<b>" + esc(fwName(id)) + "</b>" + (L ? "<small>" + esc(T(L.n)) + "</small>" : "") + "</div><div class=\"at\">" + txt + "</div></div>";
    }).join("") + "</div>";
    if (curCell) body += '<p class="fine" style="margin-top:12px"><a href="#" data-allrow="1">' + (zh ? "← 查看这一行的所有框架" : "← all routes for this position") + "</a></p>";
    el.innerHTML = head + body;
    renderMath(el);
    var a = $("[data-allrow]", el); if (a) a.addEventListener("click", function (e) { e.preventDefault(); curCell = null; renderAddr(); renderAddrDetail(); });
  }
  function renderPresets() {
    $("#presets").innerHTML = PRESETS.map(function (p) {
      var on = p.pos.length === Object.keys(picked).filter(function (k) { return picked[k]; }).length && p.pos.every(function (n) { return picked[n]; });
      return '<button class="chip" data-preset="' + p.id + '" aria-pressed="' + on + '">' + esc(T(p.n)) + ' <span class="faint">' + p.pos.map(function (n) { return CIRC[n]; }).join("") + "</span></button>";
    }).join("") + '<button class="chip" data-preset="clear">' + (lang === "zh" ? "清空" : "Clear") + "</button>";
    $$("#presets [data-preset]").forEach(function (b) {
      b.addEventListener("click", function () {
        picked = {};
        PRESETS.forEach(function (p) { if (p.id === b.dataset.preset) p.pos.forEach(function (n) { picked[n] = true; }); });
        $$("#addr [data-pick]").forEach(function (c) { c.checked = !!picked[+c.dataset.pick]; });
        renderFit();
      });
    });
  }
  function renderFit() {
    renderPresets();
    var zh = lang === "zh", el = $("#fit");
    var sel = AN.POS.filter(function (P) { return picked[P.n]; });
    if (!sel.length) {
      el.innerHTML = '<span class="tag">' + (zh ? "排名" : "Ranking") + "</span><p class=\"muted\">" + (zh ? "还没有选择位置。勾选上表的复选框，或点一个预设。" : "Nothing picked yet. Tick rows in the table above, or choose a preset.") + "</p>";
      return;
    }
    var rows = AN.FW.filter(function (f) { return f.id !== "own"; }).map(function (f) {
      var ls = sel.map(function (P) { var c = P.cells[f.id]; return c ? c[0] : null; });
      var known = ls.filter(function (l) { return l !== null && l !== "own" && l !== "na"; });
      var unk = ls.length - known.length;
      var mx = known.length ? Math.max.apply(null, known) : -1, sum = known.reduce(function (a, b) { return a + b; }, 0);
      return { f: f, ls: ls, mx: mx, sum: sum, unk: unk };
    });
    rows.sort(function (a, b) { return (a.unk > 0) - (b.unk > 0) || a.mx - b.mx || a.sum - b.sum || a.unk - b.unk; });
    var full = rows.filter(function (r) { return r.unk === 0; });
    var best = full.length ? full[0].mx : null;
    var msg;
    if (best === null) msg = zh ? "没有一条路线的这些位置都被审查覆盖：先读源码再选。" : "No route has every picked position covered by the review: read the source before choosing.";
    else if (best <= 1) msg = (zh ? "这些改动可以完全停留在配置与 hook 内：" : "These changes stay inside config and hooks on: ") + full.filter(function (r) { return r.mx === best; }).map(function (r) { return T(r.f.n); }).join(zh ? "、" : ", ") + (zh ? "。复用它的运行时。" : ". Reuse its runtime.");
    else if (best <= 3) msg = (zh ? "最浅路线需要 " : "The shallowest route needs ") + AN.LEVELS[best].k + " (" + T(AN.LEVELS[best].n) + (zh ? ")：" : "): ") + full.filter(function (r) { return r.mx === best; }).map(function (r) { return T(r.f.n); }).join(zh ? "、" : ", ") + (zh ? "。维护一个小改动，比迁移整个生态便宜。" : ". A small, owned change beats migrating ecosystems.");
    else msg = zh ? "所有被审查的路线都要跨越边界（L4）：自己持有 learner，复用训练执行层、推理引擎与权重传输。" : "Every reviewed route crosses boundaries (L4): own the learner, and reuse the execution backend, the engine and weight transfer.";
    el.innerHTML = '<span class="tag" style="color:var(--amber)">' + (zh ? "排名 · 按最深层级" : "Ranking · by deepest level") + '</span><p class="fit-msg">' + esc(msg) + '</p><div class="fit">' +
      rows.map(function (r) {
        return '<div class="fr' + (r.unk ? " unk" : "") + '"><span class="fn">' + esc(T(r.f.n)) + '</span><span class="segs">' + r.ls.map(function (l, i) {
          return badge(l, ' title="' + CIRC[sel[i].n] + '"');
        }).join("") + '</span><span class="fm">' + (r.unk ? (zh ? r.unk + " 处未审查" : r.unk + " not reviewed") : (zh ? "最深 " : "max ") + AN.LEVELS[r.mx].k) + "</span></div>";
      }).join("") +
      '<div class="fr own"><span class="fn">' + esc(fwName("own")) + '</span><span class="segs">' + sel.map(function () { return badge("own"); }).join("") + '</span><span class="fm">' + (zh ? "成本在适配层" : "cost: adapters") + "</span></div></div>";
  }
  function renderTraces() {
    var zh = lang === "zh";
    $("#traces").innerHTML = AN.TRACES.map(function (x) {
      return '<div class="card accent-top trace" style="--c:' + x.c + '"><span class="tag">' + esc(T(x.tag)) + " · " + x.pos.map(function (n) { return CIRC[n]; }).join("") + "</span><h3>" + esc(T(x.t)) + '</h3><p class="best"><b>' + (zh ? "最浅路线" : "Shallowest route") + "</b> " + md(T(x.best)) + '</p><ol>' +
        x.steps.map(function (s) { return "<li>" + md(T(s)) + "</li>"; }).join("") + '</ol><p class="warn">' + md(T(x.warn)) + "</p></div>";
    }).join("");
  }
  function renderAnatomy() {
    if (!AN || !$("#anatomy")) return;
    renderAtoms(); renderRecipes(); renderAxes(); renderFormula(); renderLadder(); renderAddr(); renderAddrDetail(); renderFit(); renderTraces();
  }

  // ============================================================ VIDEO
  var CH = window.CHAPTERS || { chapters: [], total: {} };
  var filmLang = lang;
  var film = $("#film-video");
  function setFilm(l, keepTime) {
    var t = keepTime ? film.currentTime : 0;
    var frac = keepTime && CH.total[filmLang] ? t / CH.total[filmLang] : 0;
    filmLang = l;
    $$("[data-film]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.film === l)); });
    var other = l === "en" ? "zh" : "en";
    film.innerHTML = '<source src="media/full_' + l + '.mp4" type="video/mp4">' +
      '<track kind="subtitles" srclang="' + (l === "en" ? "en" : "zh") + '" label="' + (l === "en" ? "English" : "中文") + '" src="media/full_' + l + "." + l + '.vtt" default>' +
      '<track kind="subtitles" srclang="' + (other === "en" ? "en" : "zh") + '" label="' + (other === "en" ? "English" : "中文") + '" src="media/full_' + l + "." + other + '.vtt">';
    film.poster = "media/full_poster_" + l + ".jpg";
    film.load();
    if (frac > 0) film.addEventListener("loadedmetadata", function f() { film.currentTime = frac * film.duration; film.removeEventListener("loadedmetadata", f); });
    $("#dl-film").href = "media/full_" + l + ".mp4";
    $("#dl-srt-en").href = "media/full_" + l + ".en.srt";
    $("#dl-srt-zh").href = "media/full_" + l + ".zh.srt";
    $("#film-label").textContent = l === "en" ? "Deep dive · English · " + mmss(CH.total.en || 0) : "完整版 · 中文字幕版 · " + mmss(CH.total.zh || 0);
    renderChapters();
  }
  function renderChapters() {
    var box = $("#chapters");
    var head = box.querySelector(".head").outerHTML;
    box.innerHTML = head + CH.chapters.map(function (c, i) {
      return '<div class="chap" data-i="' + i + '" tabindex="0" role="button"><span class="t">' + mmss(c.start[filmLang]) + '</span><span class="p">' + esc(c.part[lang] || (lang === "zh" ? "开场" : "Opening")) +
        '</span><span class="n">' + esc(c.title[lang]) + "</span></div>";
    }).join("");
    $$(".chap", box).forEach(function (el) {
      function go() { var c = CH.chapters[+el.dataset.i]; film.currentTime = c.start[filmLang] + 0.05; film.play(); }
      el.addEventListener("click", go);
      el.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    });
    markChapter();
  }
  function markChapter() {
    var t = film.currentTime || 0, idx = 0;
    CH.chapters.forEach(function (c, i) { if (c.start[filmLang] <= t + 0.2) idx = i; });
    $$(".chap").forEach(function (el, i) { el.classList.toggle("active", i === idx); });
  }
  film.addEventListener("timeupdate", markChapter);
  function fitChapters() {
    var box = $("#chapters"), fr = film.parentNode;
    box.style.maxHeight = window.innerWidth > 1080 ? fr.getBoundingClientRect().height + "px" : "420px";
  }
  window.addEventListener("resize", fitChapters);
  film.addEventListener("loadedmetadata", fitChapters);
  setTimeout(fitChapters, 50);
  $$("[data-film]").forEach(function (b) { b.addEventListener("click", function () { setFilm(b.dataset.film, true); }); });

  var tmode = "one";
  function renderTranscript() {
    $("#transcript").innerHTML = CH.chapters.map(function (c, i) {
      var body;
      if (tmode === "both") {
        body = '<div class="bil">' + c.beats.map(function (b) { return "<p>" + esc(b.en) + "</p><p>" + esc(b.zh) + "</p>"; }).join("") + "</div>";
      } else {
        body = c.beats.map(function (b) { return "<p>" + esc(b[lang]) + "</p>"; }).join("");
      }
      return "<details><summary><span class=\"i\">" + (i < 10 ? "0" : "") + i + '</span><span class="tt">' + esc(c.title[lang]) + '</span><a class="go" href="#films" data-seek="' + i + '">▶ ' + mmss(c.start[filmLang]) + "</a></summary><div class=\"body\">" + body + "</div></details>";
    }).join("");
    $$("[data-seek]").forEach(function (a) {
      a.addEventListener("click", function (e) {
        e.stopPropagation();
        var c = CH.chapters[+a.dataset.seek]; film.currentTime = c.start[filmLang] + 0.05; film.play();
      });
    });
  }
  $$("[data-tmode]").forEach(function (b) {
    b.addEventListener("click", function () {
      tmode = b.dataset.tmode;
      $$("[data-tmode]").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      renderTranscript();
    });
  });

  var trailer = $("#trailer-video");
  function setTrailer(l) {
    $$("[data-trailer]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.trailer === l)); });
    var playing = !trailer.paused;
    trailer.innerHTML = '<source src="media/promo_' + l + '.mp4" type="video/mp4">' +
      '<track kind="subtitles" srclang="' + (l === "en" ? "en" : "zh") + '" label="' + (l === "en" ? "English" : "中文") + '" src="media/promo_' + l + '.vtt">';
    trailer.load();
    if (playing) trailer.play();
  }
  $$("[data-trailer]").forEach(function (b) { b.addEventListener("click", function () { setTrailer(b.dataset.trailer); }); });

  // ============================================================ chrome
  var nav = $("#nav"), prog = $("#progress");
  var sections = $$("section[id]");
  var navLinks = $$(".nav-links a");
  var navSections = navLinks.map(function (a) { return $(a.getAttribute("href")); });
  function onScroll() {
    var y = window.scrollY, h = document.documentElement.scrollHeight - window.innerHeight;
    prog.style.width = (h > 0 ? 100 * y / h : 0) + "%";
    nav.classList.toggle("scrolled", y > 20);
    var cur = null;
    navSections.forEach(function (s) { if (s.getBoundingClientRect().top < window.innerHeight * 0.35) cur = s.id; });
    navLinks.forEach(function (a) { a.classList.toggle("active", a.getAttribute("href") === "#" + cur); });
  }
  window.addEventListener("scroll", onScroll, { passive: true }); onScroll();

  var io = "IntersectionObserver" in window ? new IntersectionObserver(function (es) {
    es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
  }, { rootMargin: "0px 0px -8% 0px" }) : null;
  $$(".rv").forEach(function (el) { if (io) io.observe(el); else el.classList.add("in"); });

  // ============================================================ boot
  function renderAll() {
    renderMethods(); renderLayers(); setupCalcs(); renderLoop(); renderTables(); renderLandscape(); renderAnatomy(); renderDecision(); renderCompose();
    renderTranscript();
    renderChapters();
    renderMath(document);
  }
  onLang(window.setupPostTraining());
  if (window.setupRLPD && window.rlpdLabData) onLang(window.setupRLPD(window.rlpdLabData));
  onLang(function () { renderAll(); });
  setLang(lang);
  onScroll();
  setFilm(lang, false);
  setTrailer(lang);
  if (!window.katex) window.addEventListener("load", function () { renderMath(document); });
})();
