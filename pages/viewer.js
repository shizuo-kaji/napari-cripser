// The figures replay the results in demo.json. Values are integer hundredths, so that
// a threshold can meet the birth or death of an interval exactly.
const demo = JSON.parse(document.querySelector("#demo").textContent);
const number = v => (v / 100).toFixed(2).replace("-", "−");
const press = (buttons, chosen) => {
  for (const b of buttons) b.setAttribute("aria-pressed", b === chosen);
};

(() => {
  const root = document.querySelector(".viewer");
  const $ = selector => root.querySelector(selector);
  const [height, width] = demo.retina.shape;
  const bytes = Uint8Array.from(atob(demo.retina.image), c => c.charCodeAt(0));
  const values = new Int16Array(bytes.buffer);
  const level = $("#level"), minimum = $("#minimum"), mask = $("#mask");
  mask.checked = true; // Firefox restores the previous state after a reload.
  const LOW = Number(level.min), HIGH = Number(level.max);
  const state = { dim: 1, row: 0, t: Number(level.value), show: "pair" };

  const life = pair => pair[1] === null ? Infinity : pair[1] - pair[0];
  const living = pair => pair[0] <= state.t && (pair[1] === null || state.t < pair[1]);
  const pairs = () => demo.retina.pairs[state.dim];
  // Pairs are sorted by lifetime, so that a minimum keeps the first ones.
  const kept = () => {
    const all = pairs(), end = all.findIndex(p => life(p) < Number(minimum.value));
    return end < 0 ? all : all.slice(0, end);
  };

  // The plot spans all values. Intervals without a death lie in the band above it.
  const box = { left: 46, right: 468, top: 34, bottom: 206, band: 14 };
  const x = v => box.left + (v - LOW) / (HIGH - LOW) * (box.right - box.left);
  const y = v => v === null ? box.band : box.bottom - (v - LOW) / (HIGH - LOW) * (box.bottom - box.top);
  const grid = $(".grid");
  for (let v = -4000; v <= 3000; v += 2000) {
    grid.insertAdjacentHTML("beforeend", `<path d="M${x(v)} ${box.top}V${box.bottom}M${box.left} ${y(v)}H${box.right}"/>
      <text x="${x(v)}" y="${box.bottom + 17}">${v < 0 ? "−" : ""}${Math.abs(v) / 100}</text>
      <text class="side" x="${box.left - 7}" y="${y(v) + 4}">${v < 0 ? "−" : ""}${Math.abs(v) / 100}</text>`);
  }
  grid.insertAdjacentHTML("beforeend", `<path d="M${box.left} ${box.band}H${box.right}"/>
    <text class="side" x="${box.left - 7}" y="${box.band + 5}">∞</text>
    <text class="axis" x="${box.right}" y="${box.bottom - 7}">Birth</text>
    <text class="axis up" transform="translate(${box.left + 13} ${box.top + 2}) rotate(-90)">Death</text>`);
  $(".diagonal").setAttribute("d", `M${x(LOW)} ${y(LOW)}L${x(HIGH)} ${y(HIGH)}`);

  const canvas = $("canvas"), context = canvas.getContext("2d");
  const picture = context.createImageData(width, height);
  picture.data.fill(255);
  const gray = Uint8Array.from(values, v => Math.max(0, Math.min(255, (v + 2600) / 4600 * 255)));

  /** The sums of the lifetimes in square blocks, at most as many as there are pairs. */
  function lifetimeMap() {
    const most = Math.min(4096, pairs().length);
    let block = 1;
    while (Math.ceil(height / block) * Math.ceil(width / block) > most) block++;
    const columns = Math.ceil(width / block);
    const sums = new Float64Array(columns * Math.ceil(height / block));
    for (const p of kept()) {
      if (p[1] === null) continue;
      const [r, c] = state.dim ? [p[4], p[5]] : [p[2], p[3]];
      sums[Math.floor(r / block) * columns + Math.floor(c / block)] += life(p);
    }
    const peak = Math.max(...sums) || 1;
    return (r, c) => sums[Math.floor(r / block) * columns + Math.floor(c / block)] / peak;
  }

  function drawImage() {
    const strength = state.show === "map" ? lifetimeMap() : null;
    for (let i = 0; i < values.length; i++) {
      let color = [gray[i], gray[i], gray[i]];
      if (mask.checked && values[i] <= state.t) {
        color = [33, 138, 252].map((c, k) => .5 * c + .5 * color[k]);
      }
      if (strength) {
        const s = strength(Math.floor(i / width), i % width);
        const high = Math.max(0, 2 * s - 1), alpha = s < .5 ? 1.5 * s : .75 + .25 * high;
        const tint = [255, 51 + 166 * high, 77 + 127 * high];
        color = tint.map((c, k) => alpha * c + (1 - alpha) * color[k]);
      }
      picture.data.set(color, 4 * i);
    }
    context.putImageData(picture, 0, 0);
  }

  const dots = list => list.map(p => `M${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}h0`).join("");

  function drawLevel() {
    const shown = kept();
    drawImage();
    $(".points").setAttribute("d", dots(shown.filter(p => !living(p))));
    $(".living").setAttribute("d", dots(shown.filter(living)));
    $(".limits").setAttribute("d", `M${box.left} ${y(state.t)}H${x(state.t)}V${box.band - 12}`);
    const area = $(".alive-area");
    area.setAttribute("x", box.left);
    area.setAttribute("y", box.band - 12);
    area.setAttribute("width", x(state.t) - box.left);
    area.setAttribute("height", y(state.t) - box.band + 12);
    const count = shown.filter(living).length;
    $("#alive").textContent = count;
    level.value = state.t;
    level.setAttribute("aria-valuetext", `${number(state.t)}, ${count} alive`);
    $("#level-value").textContent = number(state.t);
    root.style.setProperty("--t", (state.t - LOW) / (HIGH - LOW));
    $(".cycle").classList.toggle("faint", !shown[state.row] || !living(shown[state.row]));
  }

  function drawPair() {
    const shown = kept(), pair = shown[state.row];
    $("#rank").textContent = pair ? `${state.row + 1} / ${shown.length}` : "0 / 0";
    for (const name of [".chosen", ".birth", ".death", ".cycle"]) $(name).toggleAttribute("hidden", !pair);
    for (const role of [0, 1]) {
      const place = pair && pair[role] !== null;
      const text = place ? `${number(pair[role])} at (${pair[2 + 2 * role]}, ${pair[3 + 2 * role]})` : pair ? "never" : "–";
      $(role ? "#death" : "#birth").textContent = text;
      $(`[data-set="${role}"]`).disabled = !place;
    }
    if (!pair) return;
    $(".chosen").setAttribute("cx", x(pair[0]));
    $(".chosen").setAttribute("cy", y(pair[1]));
    $(".birth").setAttribute("transform", `translate(${pair[3]} ${pair[2]})`);
    $(".death").toggleAttribute("hidden", pair[1] === null);
    $(".death").setAttribute("transform", `translate(${pair[5]} ${pair[4]})`);
    let path = "";
    if (state.dim) {
      for (const [r, c, moves] of demo.retina.cycles[state.row]) {
        path += `M${c} ${r}` + [...moves].map(m => ["v1", "h1", "v-1", "h-1"][m]).join("");
      }
    }
    const cycle = $(".cycle");
    if (cycle.getAttribute("d") === path) return;
    cycle.setAttribute("d", path);
    cycle.setAttribute("pathLength", 1);
    // Restart the animation that draws the cycle.
    cycle.classList.remove("draw");
    cycle.getBoundingClientRect();
    cycle.classList.add("draw");
  }

  function drawAll() {
    const shown = kept(), all = state.show === "all" ? shown : [];
    state.row = Math.max(0, Math.min(state.row, shown.length - 1));
    $(".births").setAttribute("d", all.map(p => `M${p[3]} ${p[2]}h0`).join(""));
    $(".deaths").setAttribute("d", all.filter(p => p[1] !== null).map(p => `M${p[5]} ${p[4]}h0`).join(""));
    $("#minimum-value").textContent = number(Number(minimum.value));
    minimum.setAttribute("aria-valuetext", `${number(Number(minimum.value))}, ${shown.length} pairs`);
    // The number of living pairs changes only at births and deaths.
    const change = new Map([[LOW, 0], [HIGH, 0]]);
    for (const [birth, death] of shown) {
      change.set(birth, (change.get(birth) || 0) + 1);
      if (death !== null) change.set(death, (change.get(death) || 0) - 1);
    }
    let count = 0, line = "";
    const steps = [...change].sort((a, b) => a[0] - b[0]).map(([v, d]) => [v, count += d]);
    const peak = Math.max(1, ...steps.map(s => s[1]));
    for (const [v, n] of steps) line += `H${((v - LOW) / (HIGH - LOW) * 1000).toFixed(1)}V${(96 - 90 * n / peak).toFixed(1)}`;
    $(".curve path").setAttribute("d", `M0 96${line}V96Z`);
    drawLevel();
    drawPair();
  }

  let frame = 0;
  const play = $(".play");
  function stop() {
    cancelAnimationFrame(frame);
    frame = 0;
    play.classList.remove("playing");
    root.classList.remove("waiting");
    play.setAttribute("aria-label", "Sweep the threshold");
  }
  function sweep(from, to, duration, done) {
    let start;
    const step = now => {
      start ??= now;
      const part = Math.min(1, (now - start) / duration);
      state.t = Math.round(from + (to - from) * part);
      drawLevel();
      if (part < 1) frame = requestAnimationFrame(step);
      else done();
    };
    frame = requestAnimationFrame(step);
  }

  play.addEventListener("click", () => {
    const playing = play.classList.contains("playing");
    stop();
    if (playing) return;
    play.classList.add("playing");
    play.setAttribute("aria-label", "Stop the sweep");
    const from = state.t >= HIGH ? LOW : state.t;
    sweep(from, HIGH, 9000 * (HIGH - from) / (HIGH - LOW), stop);
  });
  level.addEventListener("input", () => { stop(); state.t = Number(level.value); drawLevel(); });
  minimum.addEventListener("input", () => { stop(); drawAll(); });
  mask.addEventListener("change", drawImage);
  for (const button of root.querySelectorAll("[data-dim]")) {
    button.addEventListener("click", () => {
      stop();
      press(root.querySelectorAll("[data-dim]"), button);
      Object.assign(state, { dim: Number(button.dataset.dim), row: 0 });
      drawAll();
    });
  }
  for (const button of root.querySelectorAll("[data-show]")) {
    button.addEventListener("click", () => {
      stop();
      press(root.querySelectorAll("[data-show]"), button);
      // The blue mask would tint the colors of the map.
      if ((button.dataset.show === "map") !== (state.show === "map")) mask.checked = button.dataset.show !== "map";
      state.show = button.dataset.show;
      drawAll();
    });
  }
  for (const button of root.querySelectorAll("[data-step]")) {
    button.addEventListener("click", () => {
      stop();
      const count = kept().length;
      if (count) state.row = (state.row + Number(button.dataset.step) + count) % count;
      drawLevel();
      drawPair();
    });
  }
  for (const button of root.querySelectorAll("[data-set]")) {
    button.addEventListener("click", () => {
      stop();
      state.t = kept()[state.row][Number(button.dataset.set)];
      drawLevel();
    });
  }
  $(".curve").addEventListener("click", e => {
    stop();
    const area = e.currentTarget.getBoundingClientRect();
    state.t = Math.round(LOW + (e.clientX - area.left) / area.width * (HIGH - LOW));
    drawLevel();
  });

  const plot = $(".plot"), hover = $(".hover");
  function nearest(e) {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(plot.getScreenCTM().inverse());
    let best = -1, distance = 26;
    kept().forEach((pair, i) => {
      const d = Math.hypot(x(pair[0]) - p.x, y(pair[1]) - p.y);
      if (d < distance) [best, distance] = [i, d];
    });
    return best;
  }
  plot.addEventListener("pointermove", e => {
    const pair = kept()[nearest(e)];
    hover.setAttribute("visibility", pair ? "visible" : "hidden");
    plot.classList.toggle("over", Boolean(pair));
    if (!pair) return;
    hover.setAttribute("cx", x(pair[0]));
    hover.setAttribute("cy", y(pair[1]));
  });
  plot.addEventListener("pointerleave", () => hover.setAttribute("visibility", "hidden"));
  plot.addEventListener("click", e => {
    const row = nearest(e);
    if (row < 0) return;
    stop();
    state.row = row;
    // Show the interval from its birth, when the cycle is complete.
    if (!living(kept()[row])) state.t = kept()[row][0];
    drawLevel();
    drawPair();
  });

  // Once, let the threshold rise until the longest loop closes.
  if (!document.hidden && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const target = state.t;
    state.t = LOW;
    root.classList.add("waiting");
    sweep(LOW, target, 1900, () => {
      stop();
      $(".cycle").removeAttribute("d");
      drawPair();
    });
  }
  drawAll();
})();

(() => {
  const figure = document.querySelector(".paint");
  const { rows, pixel, counts } = demo.contact;
  const cells = figure.querySelector(".cells"), button = figure.querySelector("button");
  cells.style.setProperty("--columns", rows[0].length);
  rows.forEach((row, i) => [...row].forEach((value, j) => {
    const cell = document.createElement("span");
    if (value === "1") cell.className = "on";
    if (i === pixel[0] && j === pixel[1]) cell.className = "target";
    cells.append(cell);
  }));
  let painted = false;
  function render() {
    button.textContent = painted ? "Undo the stroke" : "Paint (81, 30)";
    cells.querySelector(".target").classList.toggle("on", painted);
    for (const cell of figure.querySelectorAll("[data-count]")) {
      cell.textContent = counts[Number(painted)][cell.dataset.count];
    }
  }
  button.addEventListener("click", () => { painted = !painted; render(); });
  render();
  figure.hidden = false;
})();

for (const button of document.querySelectorAll("[data-connect]")) {
  button.addEventListener("click", () => {
    press(document.querySelectorAll("[data-connect]"), button);
    for (const bars of document.querySelectorAll("[data-bars]")) {
      bars.toggleAttribute("hidden", bars.dataset.bars !== button.dataset.connect);
    }
  });
}
