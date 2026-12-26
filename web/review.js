"use strict";

const opticalReview = (() => {
  const field = id => document.getElementById(id);
  const num = (v, digits = 3) => Number.isFinite(v) ? String(Number(v.toFixed(digits))) : "—";
  const percent = v => num(v * 100, 2) + "%";
  const pair = xs => xs?.length === 2 ? xs.map(v => num(v, 4)).join(" – ") + " μm" : "—";
  const cohort = field("opticalCohort"), weight = field("opticalWeight"), error = field("opticalError");
  const download = field("exportOpticalReview");
  const metrics = [["长度", "length_um"], ["表观宽度", "width_um"]];
  const bands = Array.from({length: 18}, (_, i) => i * 10 + "° – " + (i + 1) * 10 + "°");

  function drawRose(info) {
    const svg = field("opticalRose");
    const peak = Math.max(...info.fractions);
    const pos = (deg, r) => [170 + r*Math.cos(deg*Math.PI/180), 150 + r*Math.sin(deg*Math.PI/180)];
    const point = (deg, r) => pos(deg, r).map(v => v.toFixed(3)).join(" ");
    let parts = "";
    for (const f of [.25, .5, .75, 1]) {
      parts += '<circle cx="170" cy="150" r="' + 116*Math.sqrt(f) + '" class="opt-ring"/>';
    }
    for (let deg = 0; deg < 360; deg += 30) {
      const [x, y] = pos(deg, 136);
      parts += '<path class="opt-ring" d="M170 150 L' + point(deg, 116) + '"/>' +
        '<text x="' + x + '" y="' + y + '">' + deg % 180 + '°</text>';
    }
    if (!peak) {
      parts += '<text x="170" y="150" class="opt-empty">无有效主轴</text>';
    } else {
      for (const [i, share] of info.fractions.entries()) {
        if (share <= 0) continue;
        const r = 116 * Math.sqrt(share / peak);
        for (const offset of [0, 180]) {
          const degree = i * 10 + offset;
          parts += '<path class="opt-sector" d="M170 150 L' + point(degree, r) +
            ' A' + r + ' ' + r + ' 0 0 1 ' + point(degree+10, r) +
            ' Z"><title>' + bands[i] + ' · ' + percent(share) + '</title></path>';
        }
      }
      if (info.angle_deg != null) {
        parts += '<path class="opt-axis" d="M' + point(info.angle_deg, 120) + ' L' +
          point(info.angle_deg + 180, 120) + '"/>';
      }
    }
    svg.innerHTML = parts;
    field("roseLegend").textContent = peak ?
      "每 10° 一组，对向镜像绘制。扇形面积表示占比，最外圈为 " + percent(peak) +
      (info.angle_deg != null ? "，橙线为主方向。" : "，方向抵消时请查看分布。") : "视野内没有可用于取向统计的骨架。";
  }

  function comparison(label, bounds) {
    return "<div><span>" + label + "</span><b>" + pair(bounds) + "</b></div>";
  }

  function sensitivity(median) {
    if (!Number.isFinite(median) || !error.validity.valid || !Number.isFinite(error.valueAsNumber)) return null;
    const fraction = error.valueAsNumber/100;
    return [median*(1-fraction), median*(1+fraction)];
  }

  function render() {
    const report = state.result?.optical_review;
    const valid = error.validity.valid && Number.isFinite(error.valueAsNumber);
    download.disabled = !report || !valid;
    error.setAttribute("aria-invalid", String(!valid));
    if (!report) return;
    const g = report[cohort.value], axis = g[weight.value];
    const messages = report.warnings.slice();
    if (g.axis_n && axis.effective_n < 10) messages.push("取向有效样本数小于 10，少数对象可能主导方向。");
    if (!valid) messages.push("标尺扰动请填写 0–30 之间的百分数。");
    field("opticalWarnings").hidden = !messages.length;
    field("opticalWarnings").textContent = messages.join(" ");
    field("axisCount").textContent = g.axis_n + " / " + g.n + " 个有效方向";
    field("edgeCount").textContent = report.edge_n + " / " + report.all.n + " 触边";
    const scale = state.result.scale_status;
    field("reviewScale").textContent = (state.result.analysis_roi?.name || "全图") +
      " · " + report.bounds_px[2] + " × " + report.bounds_px[3] + " px · " + num(scale.um_per_pixel, 6) + " μm/px";
    const direction = axis.angle_deg == null ? "—" : num(Number(axis.angle_deg.toFixed(1)) % 180, 1) + "°";
    field("axisMetrics").innerHTML = [
      ["二维因子 R₂", num(axis.factor)], ["主方向", direction], ["有效样本数", num(axis.effective_n, 1)]
    ].map(([label,val]) => "<div><span>" + label + "</span><b>" + val + "</b></div>").join("");
    drawRose(axis);
    field("roseTable").innerHTML = bands.map((label,i) => "<tr><td>" + label + "</td><td>" +
      (g.axis_n ? percent(g.by_object.fractions[i]) : "—") + "</td><td>" +
      (g.axis_n ? percent(g.by_length.fractions[i]) : "—") + "</td></tr>").join("");
    field("opticalSizes").innerHTML = metrics.map(([label,k]) => "<tr><th>" + label +
      "</th><td>" + g[k].n + "</td><td>" + num(g[k].p10) + "</td><td>" + num(g[k].median) +
      "</td><td>" + num(g[k].p90) + "</td></tr>").join("");
    field("opticalIntervals").innerHTML = metrics.map(([label,k]) => comparison(label,g[k].median_ci95)).join("");
    field("opticalSensitivity").innerHTML = metrics.map(([label,k]) => comparison(label,sensitivity(g[k].median))).join("");
  }

  function exportReview() {
    const result = state.result, report = result?.optical_review;
    if (!report || download.disabled || state.viewerBusy) return;
    const g = report[cohort.value], axis = g[weight.value];
    const rows = [
      ["image","roi","x_px","y_px","width_px","height_px","um_per_pixel","scale_source"],
      [result.name,result.analysis_roi?.name || "full",...report.bounds_px,result.scale_status.um_per_pixel,result.scale_status.source],
      ["cohort","weight","total","n","edge_total","valid_axes","effective_n","factor_2d","principal_angle_deg","scale_change_pct"],
      [cohort.value,weight.value,report.all.n,g.n,report.edge_n,g.axis_n,axis.effective_n,axis.factor,axis.angle_deg,error.valueAsNumber],
      ["metric","n","p10","median","p90","median_ci95_low","median_ci95_high","scale_low","scale_high"],
      ...metrics.map(([,k]) => [k,g[k].n,g[k].p10,g[k].median,g[k].p90,
        ...(g[k].median_ci95 || [null,null]),...(sensitivity(g[k].median) || [null,null])]),
      ["start_deg","end_deg_exclusive","object_fraction","length_fraction"],
      ...bands.map((_,i) => [i*10,i*10+10,g.axis_n ? g.by_object.fractions[i] : null,g.axis_n ? g.by_length.fractions[i] : null]),
      ["method","axial PCA, clockwise from +x; median intervals conditional on field and detection; scale perturbation holds objects fixed"],
      ["warnings",field("opticalWarnings").textContent],
      ["settings",JSON.stringify(report.settings)],["detection",JSON.stringify(result.detection_settings)],
      ["preprocessing",JSON.stringify(result.preprocess_settings)],
    ];
    const cell = v => {
      if (typeof v === "number") return String(v);
      let text = String(v ?? "");
      if (/^\s*[=+@-]/.test(text)) text = "'" + text;
      return '"' + text.replaceAll('"','""') + '"';
    };
    const csv = rows.map(row => row.map(cell).join(",")).join("\r\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));
    link.download = "OptCNT-orientation.csv";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  }

  async function example() {
    if (state.session || state.viewerBusy) return;
    const canvas = document.createElement("canvas");
    canvas.width = 1000; canvas.height = 700;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ececec";
    ctx.fillRect(0,0,1000,700);
    ctx.strokeStyle = "#161616";
    ctx.lineCap = "round";
    for (let i = 0; i < 24; i++) {
      const x = (i%5)*200 + 30;
      const y = Math.floor(i/5)*130 + 36;
      ctx.lineWidth = 3 + (i%3)*2;
      ctx.beginPath();
      ctx.moveTo(i%5===0 ? 0 : x,y);
      ctx.lineTo(x + 130, y + (i%4===0 ? -22 : 37));
      ctx.stroke();
    }
    ctx.fillStyle = "#161616";
    ctx.fillRect(848,652,100,5);
    const blob = await new Promise(resolve => canvas.toBlob(resolve,"image/png"));
    if (!blob || state.session || state.viewerBusy) return;
    const session = await uploadSingleImage(new File([blob],"取向合成示例-100px等于10μm.png",{type:"image/png"}));
    if (!session || session !== state.session) return;
    els.scalePixelsInput.value = "100";
    els.scaleUmInput.value = "10";
    state.pendingScaleLine = {start:{x:848,y:654},end:{x:948,y:654}};
    scaleDraftChanged();
    if (await applyScale()) {
      switchDrawer("parameters");
      showToast("已载入合成线条，100 px = 10 μm。点击完整检测后查看“取向与复核”。", "success", 7500);
    }
  }

  cohort.addEventListener("change",render);
  weight.addEventListener("change",render);
  error.addEventListener("input",render);
  download.addEventListener("click",exportReview);
  field("opticalDemo").addEventListener("click",example);
  return { render };
})();
