const $ = (id) => document.getElementById(id);
const whole = (n) => Math.round(n).toLocaleString("en-US");
const signed = (n) => `${n < 0 ? "−" : "+"}${whole(Math.abs(n))}`;
const range = (low, high) => `${signed(low)} to ${signed(high)}`;
const day = (iso, options = { day: "numeric", month: "short" }) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", { ...options, timeZone: "UTC" });

function table(id, head, rows) {
  const cells = (tag, row) => row.map((cell) => `<${tag}>${cell}</${tag}>`).join("");
  $(id).innerHTML = `<table><thead><tr>${cells("th", head)}</tr></thead><tbody>${
    rows.map((row) => `<tr>${cells("td", row)}</tr>`).join("")}</tbody></table>`;
}

const svg = (width, height, label, body) =>
  `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${label}">${body}</svg>`;
// Bars to the left or right of zero. Each row has a name and one or more values.
function changes(id, rows, label, left = 200) {
  const W = 880, h = 22, row = rows[0].bars.length * (h + 2) + 18, values = rows.flatMap((r) => r.bars.map((b) => b.value));
  const low = Math.min(0, ...values), high = Math.max(0, ...values), start = left + 70;
  const x = (value) => start + ((value - low) / (high - low)) * (W - start - 70);
  const body = rows.map((r, i) => r.bars.map((bar, n) => {
    const y = i * row + 8 + n * (h + 2), a = x(Math.min(0, bar.value)), b = x(Math.max(0, bar.value)), c = Math.min(4, b - a);
    const shape = bar.value < 0
      ? `M${b},${y}H${a + c}q${-c},0 ${-c},${c}V${y + h - c}q0,${c} ${c},${c}H${b}Z`
      : `M${a},${y}H${b - c}q${c},0 ${c},${c}V${y + h - c}q0,${c} ${-c},${c}H${a}Z`;
    const at = bar.value < 0 ? `x="${a - 8}" text-anchor="end"` : `x="${b + 8}"`;
    return `<path d="${shape}" fill="var(${bar.fill})" tabindex="0" data-tip="${bar.tip}"/><text class="strong" ${at} y="${y + 16}">${signed(bar.value)}</text>`;
  }).join("") + `<text class="strong" x="0" y="${i * row + 8 + (r.bars.length * (h + 2)) / 2 + 4}">${r.name}</text>`).join("");
  $(id).innerHTML = svg(W, rows.length * row, `${label}. The table below has the numbers.`,
    `${body}<line class="grid" x1="${x(0)}" x2="${x(0)}" y1="0" y2="${rows.length * row}"/>`);
}

const { ways, costs, by_cost: byCost, groups, effects, scores, orders, periods } = REPORT;
const percent = (share, digits = 0) => `${(100 * share).toFixed(digits)}%`;
const [everyone, rule, model] = ways;
const lastDay = (iso) => day(new Date(Date.parse(`${iso}T00:00:00Z`) - 864e5).toISOString().slice(0, 10), { day: "numeric", month: "short", year: "numeric" });

$("lead").textContent = `${percent(REPORT.return_rate)} of Cash on Delivery orders come back, and the store pays for shipping both ways. A call before shipping stops some of them. ` +
  `Calling only the risky orders saves ${percent(model.value / everyone.value - 1)} more than calling everyone, with ${percent(1 - model.calls / everyone.calls)} fewer calls.`;
$("period").textContent = `Tested on ${whole(orders.test)} orders from ${day(periods.test[0])} to ${lastDay(periods.test[1])}. The model learned from ${whole(orders.train)} earlier orders and did not see these.`;

// The decision
{
  const [a, b] = [REPORT.model_against_everyone, REPORT.model_against_rule];
  $("h-ways").textContent = `The model saves about ${whole(model.value)} SAR a month`;
  $("ways-text").innerHTML = `A call costs ${costs.call} SAR and a stopped return saves ${costs.saved}. If a call stops ${percent(costs.stopped)} of returns, it pays when the chance of a return ` +
    `is above <strong>${percent(REPORT.call_from)}</strong>, so the store calls those orders only. That is ${whole(b.value)} SAR a month more than a simple rule (${range(b.low, b.high)}) ` +
    `and ${whole(a.value)} more than calling everyone (${range(a.low, a.high)}). The rule is free and gets most of the way, so it is a good first step.`;
  changes("c-ways", ways.map((w, i) => ({ name: ["Call everyone", "Simple rule", "Model"][i], bars: [{ value: w.value, fill: i === 2 ? "--kept" : "--lost",
    tip: `${w.name}\n${whole(w.calls)} calls a month\n${signed(w.value)} SAR` }] })), "Riyals saved each month by each way of choosing", 130);
  table("t-ways", ["Way", "Calls each month", "Returned among the called", "Share of all returns", "Saved, SAR", "Range"], ways.map((w) =>
    [w.name, whole(w.calls), percent(w.rate), percent(w.caught), signed(w.value), range(w.low, w.high)]));
  $("ways-note").textContent = `The range is the 95% interval. It covers chance in the orders, not a wrong assumption about the calls.`;
  const dear = byCost.find((c) => c.everyone < 0);
  $("cost-text").textContent = `At ${dear.cost} SAR a call, calling everyone loses ${whole(-dear.everyone)} SAR a month and the model still earns ${whole(dear.model)}. ` +
      `For each cost, the simple rule here is the one that did best in the two months before the test.`;
  table("t-cost", ["Cost of a call, SAR", "Call from", "Call everyone", "Best simple rule", "Model"], byCost.map((c) =>
    [c.cost, percent(c.from), signed(c.everyone), signed(c.rule), signed(c.model)]));
}

// How the facts were chosen
{
  const { answers, steps, mistakes } = REPORT.study, out = steps.filter((s) => !s.stays), no = answers.filter((a) => !a.yes), kept = steps.length - out.length;
  const list = (rows) => rows.map((r) => r.name.toLowerCase()).join(" and "), facts = mistakes.facts, most = facts.find((f) => f.name.startsWith("Never"));
  $("h-study").textContent = `${answers.length} questions, ${steps.length} candidates, ${kept} facts in the model`;
  $("ask-text").textContent = `Each question compares return rates in the training months. "Yes" means that chance alone would give such a difference less than 1 time in 100. ` +
    `Only a yes goes to step 2, the largest difference first.`;
  table("t-ask", ["Question", "Lowest rate", "Highest rate", "Answer"], answers.map((a) =>
    [a.question, `${percent(a.low_rate)} ${a.low}`, `${percent(a.high_rate)} ${a.high}`, a.yes ? "Yes" : "No"]));
  $("add-text").innerHTML = `The candidates enter the model one by one, each on top of those that stayed, and are checked on two months that the model did not learn from. It stays only if the error clearly falls, so the whole range is above zero. ` +
    (out.length ? `<strong>${out[0].name}</strong> was a yes in step 1, but it does not clearly improve the prediction, so it stays out.` : "");
  table("t-add", ["Added", "Fall in the error", "Range", "AUC", "Saved each month, SAR", "Stays"], steps.map((s) =>
    [s.name, percent(s.fall, 2), `${percent(s.low, 2).replace("-", "−")} to ${percent(s.high, 2)}`, s.auc.toFixed(3), signed(s.saving), s.stays ? "Yes" : "No"]));
  $("add-note").textContent = `The error is the squared distance between the chance and what happened. AUC is how often a returned order gets a higher risk than a delivered one: 0.5 is guessing.`;
  $("miss-text").textContent = `In the same two months the model does not call ${whole(mistakes.orders)} orders, and ${whole(mistakes.missed)} of them come back. ${percent(most.missed)} of these returns ` +
    `are from customers who only accepted orders before. That looks like the reason, until you check the good orders: ${percent(most.good)} of them have it too.`;
  table("t-miss", ["Fact", "In the missed returns", "In the good orders", "Really different"], facts.map((f) =>
    [f.name, percent(f.missed), percent(f.good), f.different ? "Yes" : "No"]));
  $("miss-action").innerHTML = facts.some((f) => f.different) ? "" : `<strong>Decision:</strong> none of these facts separates the two groups, so writing them in another way will not help much. ` +
    `Better predictions need new data, such as whether the customer answered the courier, or orders refused in other channels.`;
}

// The prediction
{
  const last = groups[groups.length - 1], W = 880, H = 250, base = 215, step = (W - 60) / groups.length, wide = 46;
  const top = Math.ceil(Math.max(...groups.flatMap((g) => [g.score, g.returned])) * 10) / 10, y = (share) => base - (share / top) * (base - 20);
  $("h-groups").textContent = `When the model says ${percent(last.score)}, about ${percent(last.returned)} come back`;
  $("groups-text").textContent = `The decision compares the chance with ${percent(REPORT.call_from)}, so the chance itself must be right, not only the order from safe to risky. ` +
    `In every tenth of the test orders the prediction is within ${Math.ceil(100 * Math.max(...groups.map((g) => Math.abs(g.score - g.returned))))} points of what happened.`;
  let body = "";
  for (let share = 0; share <= top + 1e-9; share += 0.1)
    body += `<line class="grid" x1="50" x2="${W}" y1="${y(share)}" y2="${y(share)}"/><text x="42" y="${y(share) + 4}" text-anchor="end">${percent(share)}</text>`;
  groups.forEach((g, i) => {
    const x = 60 + i * step + (step - wide) / 2, t = y(g.returned);
    body += `<path d="M${x},${base}V${t + 4}q0,-4 4,-4H${x + wide - 4}q4,0 4,4V${base}Z" fill="var(--prepaid)" tabindex="0" ` +
      `data-tip="Tenth ${i + 1}\nReturned ${percent(g.returned, 1)}\nPredicted ${percent(g.score, 1)}"/>` +
      `<rect x="${x - 6}" y="${y(g.score) - 2}" width="${wide + 12}" height="4" rx="2" fill="var(--cod)" stroke="var(--surface)" stroke-width="1" pointer-events="none"/>` +
      `<text x="${x + wide / 2}" y="${base + 18}" text-anchor="middle">${i + 1}</text>`;
  });
  $("c-groups").innerHTML = svg(W, H, "Returned and predicted share for each tenth of the orders. The table below has the numbers.", body);
  table("t-groups", ["Tenth", "Predicted", "Returned"], groups.map((g, i) => [i + 1, percent(g.score, 1), percent(g.returned, 1)]));
  const [ordinary, ...rest] = effects;
  table("t-effects", ["The order", "Chance of a return", "Against the ordinary order"], [[ordinary.name, percent(ordinary.chance), ""]].concat(
    rest.sort((a, b) => b.chance - a.chance).map((e) => [e.name, percent(e.chance), `${signed(100 * (e.chance - ordinary.chance))} points`])));
  $("effects-note").textContent = `The ordinary order goes to Riyadh with a full address, from a Meta ad, for a customer who accepted one order before. ` +
    `These facts help to predict. They do not prove what causes a return.`;
}

// The calculator: the test orders with new costs
{
  const inputs = { orders: $("i-orders"), call: $("i-call"), stopped: $("i-stopped"), saved: $("i-saved") };
  inputs.orders.value = Math.round(everyone.calls); inputs.call.value = costs.call; inputs.stopped.value = 100 * costs.stopped; inputs.saved.value = costs.saved;
  const update = () => {
    if (!$("costs").checkValidity()) { $("try-text").textContent = "Fill in the four numbers to see the result."; $("t-try").innerHTML = ""; return; }
    const [monthly, call, stopped, saved] = Object.values(inputs).map((input) => Number(input.value));
    const gain = (stopped / 100) * saved, from = call / gain, scale = monthly / scores.length;
    const rows = [["Call everyone", () => true], ["Simple rule", (s) => s[2]], ["Model", (s) => s[0] / 10000 > from]].map(([name, who]) => {
      const chosen = scores.filter(who), returned = chosen.filter((s) => s[1]).length;
      return { name, calls: chosen.length * scale, value: scale * (returned * gain - chosen.length * call) };
    });
    const best = rows.reduce((a, b) => (b.value > a.value ? b : a)), none = best.value <= 0 || !best.calls;
    $("try-text").innerHTML = none ? "<strong>Do not call.</strong> At these costs no way of choosing pays off."
      : `The model calls when the chance of a return is above <strong>${percent(from, 1)}</strong>. The best result here: <strong>${best.name.toLowerCase()}</strong>, ${signed(best.value)} SAR a month.`;
    table("t-try", ["Way", "Calls each month", "Saved each month, SAR"], rows.map((r) => [r.name, whole(r.calls), signed(r.value)]));
  };
  $("costs").addEventListener("input", update);
  $("costs").addEventListener("submit", (event) => event.preventDefault());
  update();
}

$("next-text").innerHTML = `<strong>Test the call first.</strong> The ${percent(costs.stopped)} is an assumption, and below ${percent(REPORT.stopped_limit)} the model's calls lose money. ` +
  `Call half of the risky orders, chosen at random, and compare the returns of the two halves. About ${whole(REPORT.test_half)} orders in each half are enough, ` +
  `which is ${Math.ceil(2 * REPORT.test_half / REPORT.risky_each_day)} days of orders for this store. Later, keep a small random group without calls. The calls change the result, so a model trained on called orders would learn the wrong risk.`;
$("limits").textContent = `The calculation assumes that a call stops the same share of returns at every level of risk, that no good order is lost because of a call, ` +
  `and that a returned product is sold again at full price.`;

// One tooltip for every mark, by mouse or keyboard
const tip = $("tip");
function show(event) {
  const mark = event.target.closest?.("[data-tip]");
  tip.hidden = !mark;
  if (!mark) return;
  tip.textContent = mark.dataset.tip;
  const box = mark.getBoundingClientRect();
  const x = event.clientX || box.left + box.width / 2, y = event.clientY || box.top;
  tip.style.left = `${Math.max(8, Math.min(x + 12, innerWidth - tip.offsetWidth - 8))}px`;
  tip.style.top = `${Math.max(8, y - tip.offsetHeight - 10)}px`;
}
document.addEventListener("pointermove", show);
document.addEventListener("focusin", show);
document.addEventListener("focusout", () => { tip.hidden = true; });
