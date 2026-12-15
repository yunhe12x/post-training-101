// Python excerpts and readings are generated together from the downloadable CPU lab.
window.setupRLPD = function (data) {
  "use strict";
  const { code, runs } = data;
  const $ = id => document.getElementById(id);
  const source = "https://github.com/yunhe12x/post-training-101/blob/main/labs/rlpd/";
  const parts = Array.from(document.querySelectorAll("#rlpd [data-part]"));
  const steps = Array.from($("rl-steps").children);
  const buttons = Array.from($("rl-runs").children);
  const symbols = Array.from($("rl-symbols").children);
  const editor = $("rl-code").closest(".rl-editor");
  const pane = $("rl-code").parentElement;
  const expand = $("rl-expand");
  const related = { action: "projection", replay: "ingest", target: "subset",
                    critic: "ensemble", actor: "sample", schedule: "main" };
  let part = "target", index = 1, run = "hil", lang, alternate = false;
  const t = (zh, en) => lang === "zh" ? zh : en;
  const small = x => x.toFixed(4);
  const active = (group, select) => group.forEach((b, i) => {
    b.setAttribute("aria-pressed", String(select(b, i)));
  });

  function annotate() {
    // The handover stays fixed when comparing different runs below the editor.
    const { last, online, q, pi, window: trace } = runs.hil;
    const x = trace[1];
    $("rl-steps").hidden = part !== "target";
    active(steps, (_, i) => i === index);
    let reading, calculation, meaning;
    switch (part) {
      case "action":
        reading = t("人工命令超出单步范围", "The correction exceeds one step");
        calculation = small(x.issued_0) + " → " + small(x.projected_0) + "  (BC)";
        meaning = t(
          "第 5 步，Q 网络保留第一个关节的原始命令。只有模仿损失把它投影到本步可达范围。两数都按残差上限归一化，夹爪沿用先验。",
          "At step 5 the critic sees the issued command. Only the imitation target is projected. Both values are normalized by the residual bound. The policy leaves grippers unchanged.");
        break;
      case "replay":
        reading = t("两池各抽一半", "Equal draws from both pools");
        calculation = `${last.prior_draws} + ${last.online_draws} → ${last.unique_rows} ` + t("条不同转移", "unique rows");
        meaning = t(
          `最后一批含 ${last.offline_rows} 行离线示范和 ${last.takeover_rows} 行接管。接管同时进入示范池和在线池，两池都有放回抽样。`,
          `The last batch has ${last.offline_rows} offline and ${last.takeover_rows} takeover rows. Takeovers enter both pools. Each pool samples with replacement.`);
        break;
      case "target": {
        const step = trace[index];
        reading = "y = " + small(step.target);
        calculation = `${step.reward} + ${step.discount.toFixed(5)} × ${small(step.min_next_q)}`;
        meaning = [
          t("策略下发的命令得到零即时奖励。下一动作从当前策略重新采样，不能把下一行的人工动作当成策略输出。",
            "The issued policy action gets zero immediate reward. Sample the next action from the current policy. The recorded human override belongs to the next row."),
          t(`操作者接手，任务仍在继续。按命令实际持续的 ${step.elapsed_ms.toFixed(2)} ms 折扣。误把接管标成终止，会把目标压到 0。`,
            `The operator takes over. The task continues, so the discount uses the ${step.elapsed_ms.toFixed(2)} ms execution interval. Marking takeover as terminal would erase the target.`),
          t("末区间收到唯一一次成功确认。终止掩码把未来价值清零，复位后的观测不能进入这条转移。",
            "Success is confirmed once. The terminal mask removes all future value. A reset observation must never enter this transition.")
        ][index] + t(" 这里用训练后的网络重算，目标不加熵。", " Recomputed after training without backup entropy.");
        break;
      }
      case "critic":
        reading = t("所有 Q 头学同一个目标", "All heads share one target");
        calculation = `${runs.hil.ensemble} Q  ·  ${runs.hil.subset} → min  ·  τ = ${runs.hil.tau}`;
        meaning = t("接管版用两个独立的 LayerNorm 网络。下一动作由当前策略给出，目标网络取较小值。在线 Q 用已下发的命令回归，再平滑更新目标网络。",
          "Two independent LayerNorm critics score issued commands. The current actor supplies the next action for both target heads. Take their minimum and update both target networks by averaging weights.");
        break;
      case "actor":
        reading = t("保留从 Q 到动作的梯度", "Keep the action gradient");
        calculation = "dQ / da × da / dθ";
        meaning = t("冻结 Q 的权重，保留动作上的梯度。策略优化 Q、熵、教师投影误差和残差幅度。温度 α 使用分离后的 log π 单独更新。",
          "Freeze critic weights but keep the path through actions. The actor balances value, entropy, imitation and correction size. Temperature uses detached log probabilities.");
        break;
      case "schedule":
        reading = t("按在线转移分配更新", "Budget by online transitions");
        calculation = `${online} × ${runs.hil.utd} = ${q} Q · ${pi} π`;
        meaning = t("每次 Critic 更新都重抽批次。接管写入两个池，只给更新预算贡献一次。策略更新沿用最近一批状态，下一回合才切换行为版本。",
          "Resample for each critic step. A takeover in two pools earns one transition of credit. The actor reuses the latest batch. Collection switches snapshots between episodes.");
    }
    $("rl-reading").textContent = reading;
    $("rl-calculation").textContent = calculation;
    $("rl-meaning").textContent = meaning;
  }

  function sizeCode() {
    const open = editor.classList.contains("open");
    expand.hidden = !open && pane.scrollHeight <= pane.clientHeight + 1;
    expand.setAttribute("aria-expanded", String(open));
    expand.textContent = open ? t("收起代码 ↑", "Collapse code ↑") : t("展开完整代码 ↓", "Show all lines ↓");
  }
  expand.addEventListener("click", () => {
    const open = editor.classList.toggle("open");
    sizeCode();
    if (!open && editor.getBoundingClientRect().top < 0) editor.scrollIntoView({behavior: "instant"});
  });
  new ResizeObserver(sizeCode).observe($("rl-code"));

  function drawCode() {
    const view = code[alternate ? related[part] : part];
    symbols[0].textContent = code[part].label;
    symbols[1].textContent = code[related[part]].label;
    active(symbols, (_, i) => i === Number(alternate));
    active(parts, b => b.dataset.part === part);
    $("rl-file").href = source + view.path + "#L" + view.start + "-L" + view.end;
    $("rl-file").textContent = `${view.path} · L${view.start}–${view.end} ↗`;
    $("rl-code").replaceChildren(...view.lines.map(({ html, mark }, i) => {
      const row = document.createElement("span");
      row.dataset.line = view.start + i;
      row.className = mark ? "rl-line marked" : "rl-line";
      row.innerHTML = html; // Escaped and tokenized by export_rlpd.py
      return row;
    }));
    editor.classList.remove("open");
    pane.scrollTo(0, 0);
    sizeCode();
    annotate();
  }

  function drawRun() {
    const r = runs[run];
    active(buttons, b => b.dataset.run === run);
    $("rl-budget").textContent = t(
      `${r.online} 条在线转移 · ${r.q} 次 Q 更新 · ${r.pi} 次策略更新`,
      `${r.online} online transitions · ${r.q} Q steps · ${r.pi} policy steps`);
    const actor = r.actor_min ? "min" : "mean";
    $("rl-recipe").textContent = t(
      `${r.ensemble} 个 Q 中取 ${r.subset} 个算目标 · Actor 用 ${actor} Q · TD 目标${r.entropy ? "加" : "不加"}熵`,
      `Target samples ${r.subset} of ${r.ensemble} Qs · actor uses ${actor} Q · backup entropy ${r.entropy ? "on" : "off"}`);
    $("rl-report").href = source + "examples/" + run + ".json";
    const grid = $("rl-results");
    const names = [t("冻结先验", "Frozen"), t("固定修正", "Fixed"), t("残差策略", "Actor")];
    grid.replaceChildren();
    function cell(tag, label, cls) {
      const el = document.createElement(tag);
      el.className = cls;
      el.textContent = label;
      grid.append(el);
      return el;
    }
    ["", t("左偏", "Left"), t("右偏", "Right"), t("成功", "Total")].forEach(label => cell("span", label, "rl-axis"));
    ["frozen", "fixed", "actor"].forEach((key, i) => {
      cell("span", names[i], "rl-method");
      for (const side of ["left", "right"]) {
        const cases = r.paired.filter(x => x.side === side);
        const count = cases.filter(x => x[key]).length;
        const strip = cell("span", "", "rl-cases " + key);
        strip.role = "img";
        strip.title = (side === "left" ? t("左偏", "Left") : t("右偏", "Right")) + " · " + count + "/" + cases.length;
        strip.setAttribute("aria-label", strip.title);
        for (const item of cases) {
          const dot = document.createElement("i");
          if (item[key]) dot.className = "hit";
          strip.append(dot);
        }
      }
      cell("b", r.paired.filter(x => x[key]).length + "/" + r.paired.length, "rl-count " + key);
    });
    const count = (key, side) => r.paired.filter(x => x.side === side && x[key]).length;
    const left = count("actor", "left"), right = count("actor", "right");
    $("rl-finding").textContent = t(
      `残差策略左偏成功 ${left}/16，右偏成功 ${right}/16。固定修正在独立开发集选定，右偏成功 ${count("fixed","right")}/16。`,
      `The actor solves ${left}/16 left and ${right}/16 right offsets. The constant correction, chosen on separate development resets, solves ${count("fixed","right")}/16 right offsets.`);
  }

  parts.forEach(b => b.addEventListener("click", () => { part = b.dataset.part; alternate = false; drawCode(); }));
  symbols.forEach((b, i) => b.addEventListener("click", () => { alternate = i === 1; drawCode(); }));
  steps.forEach((b, i) => b.addEventListener("click", () => { index = i; annotate(); }));
  buttons.forEach(b => b.addEventListener("click", () => { run = b.dataset.run; drawRun(); }));
  let reset;
  $("rl-copy").addEventListener("click", async function () {
    const lines = Array.from($("rl-code").children, el => el.textContent);
    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      this.textContent = t("已复制", "Copied");
    } catch {
      window.getSelection().selectAllChildren($("rl-code"));
      this.textContent = t("请手动复制", "Copy selection");
    }
    clearTimeout(reset);
    reset = setTimeout(() => { this.textContent = t("复制代码", "Copy code"); }, 2000);
  });
  drawCode();
  return language => {
    lang = language;
    sizeCode();
    $("rl-copy").textContent = t("复制代码", "Copy code");
    annotate();
    drawRun();
  };
};
