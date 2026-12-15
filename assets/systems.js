// Standalone engineering examples. The guide and its media remain independent.
window.setupPostTraining = function () {
  "use strict";
  const $ = id => document.getElementById(id);
  let language;
  const t = pair => pair[language === "zh" ? 1 : 0];

  const stages = [
    ["Collect", "采样"], ["Supervise", "反馈"], ["Buffer", "组批与回放"],
    ["Learn", "学习"], ["Release", "发布"]
  ];
  const objectives = [
    {
      rule: ["Loss falls, but the model stops before answering. Are prompt tokens getting credit, or did the answer shift by one?", "损失在降，模型却一开口就停止。是提示词也被拿来训练，还是回答标签错移了一位？"],
      steps: [
        ["Freeze the dataset, template and tokenizer.", "固定数据集、对话模板与分词器版本。"],
        ["Mark the response spans in each example.", "标出每个样本里回答的范围。"],
        ["Pack sequences with document boundaries and loss masks.", "打包样本时保留文档边界和损失掩码。"],
        ["Normalize cross-entropy over all selected tokens.", "按全局有效 token 数归一化交叉熵。"],
        ["Save the checkpoint with the exact tokenizer and template.", "把权重与匹配的分词器、模板一起保存。"]
      ],
      check: ["Decode the shifted labels for one packed batch. Exclude prompts and padding and verify the first response token.", "解码一批移位后的标签，确认回答首词参与训练，提示和填充位置已排除。"],
      more: ["Audit targets", "检查移位后的目标"], href: "#sft-loss"
    },
    {
      rule: ["Long problems score worse after switching to asynchronous rollouts. Did the queue drop long responses, or did the learner score them under a different distribution?", "改成异步采样后，长题得分下降。长回答是进队时被丢弃，还是学习器用了不同的概率分布给它们打分？"],
      steps: [
        ["Sample a group. Save policy version, token IDs and behavior logprobs.", "为每组记录策略版本、token ID 和采样时的对数概率。"],
        ["Join each reward to its original response ID.", "按回答 ID 关联奖励，保留失败和超时状态。"],
        ["Reassemble each group. Track dropped samples and policy lag.", "按提示还原样本组，检查样本缺失和版本差。"],
        ["Compute group advantages and the masked policy loss.", "在组内计算优势，按回答掩码计算策略损失。"],
        ["Publish weights after validation. Record the version that workers load.", "验证后发布权重，记录采样端实际加载的版本。"]
      ],
      check: ["Compare logprobs on identical weights, tokens, masks and sampling rules first. Then check for stale policies in the queue.", "先用同一权重、token、掩码和采样规则核对两端对数概率，再检查队列中的版本滞后。"],
      more: ["Filter the queue", "查看滞后筛选"], href: "#rollout"
    },
    {
      rule: ["Replay contains a successful insertion. Did the residual policy correct the alignment, or did the operator finish the task?", "回放里有一条插接成功记录。是残差策略修正了偏差，还是操作员接手完成了任务？"],
      steps: [
        ["Record the observation, frozen prior and correction at decision time.", "记录决策时刻的观察、冻结先验输出与修正量。"],
        ["Align outcomes, terminal flags and human interventions.", "对齐结果、回合终止标记与人工接管。"],
        ["Keep issued targets and intervals. Sample online data alongside demonstrations.", "保留下发目标与应用区间，按比例混合在线数据和示范。"],
        ["Update critics and the correction policy while keeping the prior frozen.", "更新价值网络与残差策略，保持基础策略冻结。"],
        ["Check the candidate offline, then load at an episode boundary.", "离线检查候选策略，在新回合开始时加载。"]
      ],
      check: ["Replay an interrupted chunk. Verify the action source and next observation line up with each actual execution interval.", "回放一段被打断的动作，核对动作来源和下一时刻观察是否与应用区间对应。"],
      more: ["Inspect an episode", "检查回合"], href: "#episode"
    }
  ];

  function renderObjective(index) {
    const current = objectives[index];
    $("objective-rule").textContent = t(current.rule);
    $("data-path").replaceChildren(...current.steps.map((step, i) => {
      const li = document.createElement("li");
      const label = document.createElement("b");
      label.textContent = t(stages[i]);
      li.append(label, t(step));
      return li;
    }));
    $("accept-rule").textContent = t(current.check);
    $("objective-more").textContent = t(current.more) + " ↓";
    $("objective-more").href = current.href;
  }

  function sampleRow(cells, disposition) {
    const row = document.createElement("tr");
    cells.forEach(value => { row.insertCell().textContent = value; });
    row.lastElementChild.className = disposition;
    return row;
  }

  function renderMask(index) {
    const tokens = ["U", "2+2?", "A", "4", "EOS", "PAD"];
    const baseline = ["×", "×", "×", "4", "EOS", "×"];
    const labels = index === 1 ? [...tokens.slice(0,-1), "×"]
                 : index === 2 ? [...baseline.slice(1), "×"] : baseline;
    $("mask-rows").replaceChildren(...tokens.map((input, i) => {
      const target = labels[i+1];
      const state = target !== baseline[i+1] ? "issue" : target && target !== "×" ? "kept" : "";
      return sampleRow([i, input, labels[i], target ?? "—"], state);
    }));
    const observations = [
      ["At t=2 the assistant marker predicts 4. At t=3 the answer predicts EOS. Both supervised positions are aligned.", "位置 2 读到助手标记，预测 4。位置 3 读到答案，预测 EOS。两个监督位置都对齐了。"],
      ["At t=0 and t=1, loss also rewards reproducing the prompt and assistant marker. Half of the four targets now come from the template or question.", "位置 0 和 1 也要预测用户问题和助手标记。四个监督目标里有一半来自问题或模板。"],
      ["The data loader shifted the labels before the model shifted them again. The target 4 moved from t=2 to t=1. At t=2 the model is trained to stop immediately.", "数据加载时已左移一次，模型内部再移一次。答案 4 从位置 2 提前到了位置 1，助手标记之后的目标变成了立即停止。"]
    ];
    $("mask-result").textContent = t(observations[index]);
  }

  function renderLag(index) {
    const limit = [0, 1, 2, 4][index];
    // Length, generation version, prompt, reward. A freshness check alone
    // cannot make a mixed-policy group suitable for a particular learner.
    const samples = [[64,12,"A",0], [128,11,"A",0], [1024,11,"A",1],
                     [192,11,"B",0], [1536,10,"B",0], [2048,8,"B",1]];
    const learner = 12;
    const retained = samples.filter(([,version]) => learner - version <= limit);
    const long = rows => rows.filter(([tokens]) => tokens >= 1024).length;
    const total = rows => rows.reduce((sum,[tokens]) => sum + tokens, 0);
    $("lag-rows").replaceChildren(...samples.map(([tokens, version, group, reward]) => {
      const gap = learner - version;
      const keep = gap <= limit;
      const action = keep ? t(["Keep", "保留"]) : t(["Drop", "丢弃"]);
      return sampleRow([group, tokens, "v" + version, reward, gap, action], keep ? "kept" : "issue");
    }));
    const rewards = group => retained.filter(row => row[2] === group).map(row => row[3]);
    const complete = ["A", "B"].filter(group => rewards(group).length === 3).length;
    const b = rewards("B");
    const detail = b.length === 0
      ? t(["No B responses remain.", "B 题已全部丢失。"])
      : b.length < 3
        ? t(["B lost its only success. Centering the remaining rewards gives only zeros.", "B 题唯一成功的回答被丢弃，剩余奖励减去组均值后全是 0。"])
        : t(["The successful B response has centered reward 1 − ⅓ = ⅔.", "B 题成功回答的中心化奖励是 1 − ⅓ = ⅔。"]);
    $("group-result").textContent = t([
      `Complete groups · ${complete}/2. B rewards [${b.join(", ")}]. `,
      `完整组 ${complete}/2。B 题奖励 [${b.join(", ")}]。`
    ]) + detail;
    const responses = retained.length + "/" + samples.length;
    const tokens = total(retained) + "/" + total(samples);
    const share = rows => long(rows) + "/" + rows.length;
    $("lag-result").textContent = t([
      `Retained ${responses} responses and ${tokens} tokens. Long responses account for ${share(samples)} before filtering and ${share(retained)} afterward.`,
      `保留 ${responses} 条回答，共 ${tokens} 个 token。筛选前长回答占 ${share(samples)}，筛选后占 ${share(retained)}。`
    ]);
  }

  function renderScene(index) {
    // SVG units in the constructed straight-line example. Both centers lie
    // inside the x span of the shot, so only the vertical separation matters.
    const y = index === 0 ? 100 : 48;
    const distance = Math.abs(y - 100);
    const radii = 23 + 10;
    const hit = distance <= radii;
    const yes = t(["Yes", "会"]), no = t(["No", "不会"]);
    const chosen = hit ? yes : no;
    const rejected = hit ? no : yes;
    $("obstacle").setAttribute("transform", "translate(206 " + y + ")");
    $("scene-answer").textContent = t([
      `Expected answer · ${chosen}. The path ${hit ? "intersects" : "clears"} the obstacle’s expanded radius.`,
      `目标回答 · ${chosen}。球路${hit ? "穿过" : "避开"}了扩大后的障碍物范围。`
    ]);
    $("vision-target").textContent = chosen;
    $("scene-control").textContent = hit
      ? t(["A fixed “yes” passes this image too. Move the obstacle off the line and compare.", "固定回答「会」也能答对这一张。把障碍物移开，再看这条规则。"])
      : t(["The fixed “yes” fails here. It gets 1/2 images right and passes 0/1 pairs. A model must change its answer to pass both.", "固定回答「会」在这里出错了。单图得分 1/2，但整对通过数为 0/1。模型必须随画面改口，才可能两张都答对。"]);
    $("vision-pair").textContent = t([
      `Preferred “${chosen}”  /  Rejected “${rejected}”`,
      `优选回答「${chosen}」  /  拒选回答「${rejected}」`
    ]);
    $("vision-check").textContent = `d = ${distance} ${hit ? "≤" : ">"} ${radii}   ·   ${chosen} → 1   /   ${rejected} → 0`;
  }

  function renderVision(index) {
    document.querySelectorAll(".vision-view").forEach((el, i) => { el.hidden = index !== i; });
  }

  const corrections = [
    {
      title: ["Learn the approach before optimizing contact", "从示范学会接近目标，接触时再修正"],
      question: ["Low offline error can hide an easier split. Do near-duplicate windows from one episode appear in training and evaluation?", "离线误差低，闭环却无法接近目标。先排查评测集是否混入了训练回合里相邻的窗口，再判断先验是否学会了接近。"],
      loss: ["Pair camera frames and joints with the demonstrated action chunk. A behavior-cloning baseline can minimize absolute action error over valid steps only.", "把相机帧、关节状态与示范动作块配对。行为克隆基线可以只在有效动作步上最小化预测动作与示范的绝对误差。"],
      runtime: ["Align streams by time, mark padded tails and fit normalization on training episodes. Split by whole episode before slicing windows.", "按时间对齐多路观测，标记末尾填充，归一化统计量只从训练集估计。先按完整回合划分数据，再切训练窗口。"],
      check: ["On held-out starts, measure action error and closed-loop success separately. Break down failures before contact and during insertion.", "在留出的起始状态上，分别测动作误差和闭环成功率。把未接近目标与已接触但插入失败分开计数。"]
    },
    {
      title: ["Learn a correction while keeping the prior fixed", "冻结动作先验，学习接触后的修正量"],
      question: ["Does the best adjustment depend on the observation? If a constant offset works as well, fix calibration before paying for a learned correction.", "如果同一方向的固定修正也能达到相同效果，应先检查标定。只有偏差随状态变化，学习条件修正才有额外价值。"],
      loss: ["Train critics on issued actions and terminal outcomes using temporal-difference error. The residual actor seeks higher predicted return with a penalty for large changes to the prior.", "用实际下发动作与终局结果构造时序差分目标，训练价值网络。残差策略提高预测回报，同时惩罚过大的先验偏移。"],
      runtime: ["Keep the observation, base action, applied correction, duration and next observation together. Mix online successes and failures with demonstrations by source quota.", "把观察、基础动作、已应用的修正、持续时间和下一观察一起存储。保留在线失败样本，按来源配额混入示范。"],
      check: ["Compare the frozen prior, the best fixed correction selected on training data, and the learned residual on identical fresh starts. Report success and time to target.", "固定一组新起点，对照冻结先验、仅用训练集选出的最佳固定修正和学习到的残差策略。比较成功率与达标时间。"]
    },
    {
      title: ["Keep the operator’s correction separate from the policy proposal", "人接手后的成功，不能全算给原策略"],
      question: ["If combined success rises, did the policy improve or did the operator intervene more often? Separate the two outcomes before sampling replay.", "总成功率提高，可能是策略变好了，也可能是人接手得更勤。先按动作来源分开评测，再决定哪些片段进入回放。"],
      loss: ["Use the operator’s issued command for the critic. For imitation, compare the actor only with the part of the correction it can represent. Keep the full operator action in the recording.", "价值网络使用人工实际下发的命令。若加模仿损失，只比较残差策略可表达的那部分修正。原始人工动作完整保留。"],
      runtime: ["Mark the source and the intervention interval. A takeover alone does not end an episode. Keep success labels separate, exclude resets and never connect transitions across missing observations.", "标记动作来源与接管区间。接管本身不结束回合，终局成败另行确认。剔除复位动作，观察缺失时不跨越断点拼接转移。"],
      check: ["With the same initial conditions, track unassisted success, success after intervention and takeover rate. Compare replay with and without labeled corrections at a fixed budget.", "相同起点下分开统计自主成功、接管后成功与接管率。固定训练预算，对照保留和移除人工纠正样本的回放方案。"]
    },
    {
      title: ["Query a teacher on the learner’s own failed folds", "让教师在学生实际遇到的翻折失败状态上纠错"],
      question: ["Did recovery improve because of more labels or because those labels covered a new part of the state space? Keep the teacher budget fixed.", "恢复率若有提高，是标注变多，还是终于覆盖了学生常犯错的状态？让两种方案使用相同的教师预算。"],
      loss: ["Use states visited by the current student policy. Ask a teacher for recovery actions and minimize the distance to those actions on valid recovery steps.", "从当前学生策略实际访问的状态出发，让教师给出恢复动作。只在有效恢复步上，最小化学生动作与教师目标之间的距离。"],
      runtime: ["Preserve state IDs, student and teacher versions, and the recovery window. Refresh the visited states after policy changes and track the cost of teacher queries.", "绑定状态 ID、师生策略版本和恢复窗口。更新策略后重新采集它会进入的状态，单列教师调用与采集成本。"],
      check: ["At equal teacher budget, compare static demonstration distillation with relabeling on student rollouts. Evaluate both recovery from held-out errors and complete folds.", "固定教师标注预算，比较静态示范蒸馏和学生在线轨迹重标注。分别统计留出失败状态的恢复率与整件衣物的折叠成功率。"]
    }
  ];
  function renderCorrection(index) {
    for (const key of ["title", "question", "loss", "runtime", "check"]) {
      $("correction-" + key).textContent = t(corrections[index][key]);
    }
  }

  function renderEpisode(index) {
    const pin = index === 0;
    $("loaded-version").textContent = pin ? "v0" : "v1";
    $("loaded-version").classList.toggle("mixed", !pin);
    $("version-status").textContent = pin
      ? t(["Pass · Both calls in A use v0. At the start of B, the inference worker reads the new release and loads v1.", "通过 · 回合 A 的两次请求都用 v0。到回合 B 开始时，推理端才读取新发布记录并加载 v1。"])
      : t(["Mixed versions · A starts on v0 and ends on v1. A single episode-level label would misattribute one of its two calls.", "版本混用 · 回合 A 先用 v0 再用 v1。此时只给整条轨迹标一个版本号，无论填哪版都会错记一次请求。"]);
  }

  // Dual-Franka USB insertion. Main campaign only, medians over three seeds.
  const fleet = [
    { model: "ACT", time: [39.1, 12.5, 6.5], speedup: 9.0 },
    { model: "WAM", time: [43.0, 12.1, 4.4], speedup: 11.0 },
    { model: "π0.5", time: [58.5, 22.5, 26.9], speedup: 4.2 }
  ];
  const csv = [
    "frozen_prior,train_seeds,held_out_target,median_s_1_pair,median_s_4_pairs,median_s_16_pairs,median_64_trial_speedup_16_vs_1",
    ...fleet.map(row => [row.model, 3, "0.75", ...row.time, row.speedup].join(","))
  ].join("\r\n");
  $("fleet-csv").href = "data:text/csv;charset=utf-8," + encodeURIComponent("\ufeff" + csv);

  function renderFleet(index) {
    const { model, time, speedup } = fleet[index];
    $("fleet-decision").textContent = time[2] > time[1]
      ? t(["In two of three seeds, four pairs passed earlier while sixteen finished the full run sooner. Every trial after the first pass counts toward the budget but contributes nothing to the time to target. Which checkpoint passed first?", "三个种子中有两个是 4 对先过线、16 对先跑完全程。过线后每节省一秒，都能缩短全程用时，却不会改变首达时间。要解释反转，得先找出两组各自过线的快照。"])
      : t(["Here 16 pairs win on both clocks. Switch to π0.5 to check whether the same choice survives a change in the frozen prior.", "这组结果里，按两种目标都应选 16 对。切换到 π0.5，检查换掉冻结先验后，这条经验还是否成立。"]);
    $("fleet-bars").replaceChildren(...time.map((seconds, i) => {
      const pairs = [1, 4, 16][i];
      const bar = document.createElement("div");
      const label = document.createElement("span");
      const meter = document.createElement("span");
      const value = document.createElement("b");
      label.textContent = pairs + t([i === 0 ? " pair" : " pairs", " 对"]);
      meter.className = "fleet-time";
      meter.style.setProperty("--length", (seconds / 60 * 100) + "%");
      value.textContent = seconds.toFixed(1) + " s";
      bar.append(label, meter, value);
      return bar;
    }));
    $("budget-speedup").textContent = speedup.toFixed(1) + "×";
    const difference = Math.abs(time[2] - time[1]).toFixed(1);
    $("fleet-result").textContent = time[2] > time[1]
      ? t(["With " + model + ", 16 pairs finished the budget sooner than 4 on all three seeds, but reached the target " + difference + " s later by median time.", "使用 " + model + "，16 对在三个种子上都比 4 对更早采满 64 条，但首次达标时间的中位数晚了 " + difference + " 秒。"])
      : t(["With " + model + ", 16 pairs reached the target before 4 on all three seeds. The difference in median time is " + difference + " s.", "使用 " + model + "，16 对在三个种子上都比 4 对更早达标，两组时间的中位数相差 " + difference + " 秒。"]);
  }

  function renderClock(index) {
    const times = index === 0 ? [40.2, 12.7, 4.1] : [62.7, 36.8, 18.9];
    $("clock-result").textContent = t([
      "Two-seed median to 75% · 1 / 4 / 16 pairs · ",
      "两种子达标用时中位数 · 1 / 4 / 16 对 · "
    ]) + times.map(value => value.toFixed(1) + " s").join(" / ");
    const lead = (times[1] - times[2]).toFixed(1);
    $("clock-difference").textContent = index === 0
      ? t([`After warm-up the 16-pair median leads the 4-pair median by ${lead} s. This clock measures a process that stays warm.`, `预热后，16 对的达标时间中位数比 4 对早 ${lead} 秒。这个口径适合已经预热的常驻进程。`])
      : t([`Counting warm-up, the lead grows to ${lead} s. The two runs per fleet spent about 24.1 s on average warming up four pairs and 14.8 s warming up sixteen. Each two-value median is also a mean.`, `计入预热后，领先扩大到 ${lead} 秒。每组只有两个种子，中位数也等于均值。用两种口径相减，4 对平均预热约 24.1 秒，16 对约 14.8 秒。`]);
  }

  // A sensitivity calculation kept separate from the measured fleet data and CSV.
  // Work in hundredths of a second so the break-even point is exact.
  const example = [
    { pairs: 4, cost: 1055, scores: [20, 25, 26, 26] },
    { pairs: 16, cost: 405, scores: [19, 23, 24, 26] }
  ];
  const seconds = value => (value / 100).toFixed(2) + " s";
  function showGap(id, value) {
    const output = $(id);
    output.dataset.outcome = value > 0 ? "later" : value < 0 ? "earlier" : "tie";
    const magnitude = seconds(Math.abs(value));
    output.textContent = value > 0 ? t([magnitude + " later", "晚 " + magnitude])
      : value < 0 ? t([magnitude + " earlier", "早 " + magnitude]) : t(["Tie", "同时"]);
  }

  function renderPass(index) {
    const target = Number($("pass-choices").children[index].textContent.split("/")[0]);
    const delay = Math.round($("first-gap").valueAsNumber * 100);
    $("gap-label").textContent = seconds(delay);
    const table = document.createElement("table");
    table.setAttribute("aria-label", t(["Illustrative checkpoint scores and times", "示例快照的成功数和相对时间"]));
    const header = table.createTHead().insertRow();
    const heading = (row, text, scope) => {
      const cell = document.createElement("th");
      cell.scope = scope;
      cell.textContent = text;
      row.append(cell);
    };
    heading(header, t(["Trials", "条数"]), "col");
    [16, 32, 48, 64].forEach(n => heading(header, n, "col"));
    const body = table.createTBody();
    const [small, large] = example.map(({pairs, cost, scores}, i) => {
      const row = body.insertRow();
      heading(row, pairs + t([" pairs", " 对"]), "row");
      const pass = scores.findIndex(score => score >= target);
      const times = scores.map((_, k) => (i ? delay : 0) + k * cost);
      scores.forEach((score, k) => {
        const cell = row.insertCell();
        const time = document.createElement("small");
        time.textContent = seconds(times[k]);
        cell.append(String(score), time);
        if (k === pass) {
          cell.className = "first-pass";
          cell.setAttribute("aria-label", t(["First pass", "首次达标"]) + " · " + score + "/32 · " + time.textContent);
        }
      });
      return { pass, times };
    });
    $("pass-table").replaceChildren(table);
    const equalBudget = large.times[small.pass] - small.times[small.pass];
    const extra = large.times[large.pass] - large.times[small.pass];
    showGap("pass-gap", equalBudget + extra);
    showGap("budget-gap", large.times.at(-1) - small.times.at(-1));
    const signed = gap => (gap / 100).toFixed(2).replace("-", "−");
    $("pass-sum").textContent = `${signed(equalBudget)} + ${signed(extra)} = ${signed(equalBudget + extra)} s`;
    const margin = seconds(Math.abs(equalBudget));
    const position = equalBudget > 0 ? t([margin + " behind", "落后 " + margin])
      : equalBudget < 0 ? t([margin + " ahead", "领先 " + margin]) : t(["even", "与 4 对同时到达"]);
    const checkpoint = 16 * (large.pass + 1);
    $("pass-reason").textContent = t([
      `At trial 32, sixteen pairs are ${position}. ` + (extra
        ? `Their 23 successes fall short of ${target}. Passing at trial ${checkpoint} adds ${seconds(extra)} to their time.`
        : "Both fleets pass at this checkpoint. No additional round counts toward the target."),
      `到第 32 条时，16 对${position}。` + (extra
        ? `此时只成功 23 例，未达到 ${target} 例。等到第 ${checkpoint} 条才过线，首达时间还要加上 ${seconds(extra)}。`
        : "两组在这个快照都已过线，后续轮次不计入首达时间。")
    ]);
  }

  function openAnalysis() {
    if (location.hash === "#pi05") $("pi05").open = true;
  }
  openAnalysis();
  window.addEventListener("hashchange", openAnalysis);

  function bindChoice(id, render) {
    const controls = Array.from($(id).querySelectorAll("button"));
    let index = controls.findIndex(el => el.getAttribute("aria-pressed") === "true");
    controls.forEach((button, i) => button.addEventListener("click", () => {
      index = i;
      controls.forEach((el, j) => el.setAttribute("aria-pressed", String(i === j)));
      render(i);
    }));
    return () => render(index);
  }
  const updatePass = bindChoice("pass-choices", renderPass);
  $("first-gap").addEventListener("input", updatePass);
  const refresh = [
    bindChoice("objective-choices", renderObjective),
    bindChoice("mask-choices", renderMask),
    bindChoice("lag-choices", renderLag),
    bindChoice("scene-choices", renderScene),
    bindChoice("vision-choices", renderVision),
    bindChoice("correction-choices", renderCorrection),
    bindChoice("version-choices", renderEpisode),
    bindChoice("fleet-choices", renderFleet),
    updatePass,
    bindChoice("clock-choices", renderClock)
  ];
  return lang => {
    language = lang;
    refresh.forEach(fn => fn());
  };
};
