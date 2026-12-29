// Each field: [name, label, default value]
const TOOLS = [
  { id: "first_order", name: "First order",
    hint: "dy/dx = f(x,y). Mfano: x+y, -2*y, 3*x**2",
    fields: [["f", "f(x,y)", "x+y"]],
    ic: [["x0", "x0", "0"], ["y0", "y(x0)", "1"]] },
  { id: "second_order", name: "Second order",
    hint: "a·y'' + b·y' + c·y = f(x). Weka 0 kama hakuna f(x).",
    fields: [["a", "a", "1"], ["b", "b", "-5"], ["c", "c", "6"], ["f", "f(x)", "0"]],
    ic: [["x0", "x0", "0"], ["y0", "y(x0)", "1"], ["dy0", "y'(x0)", "0"]] },
  { id: "cooling", name: "Newton's cooling",
    hint: "Joto la mwanzo > joto lililopimwa > joto la mazingira.",
    fields: [["T0", "Joto la mwanzo T(0)", "90"], ["Ts", "Joto la mazingira", "25"],
             ["T1", "Joto lililopimwa", "60"], ["time1", "Muda wa kipimo (dakika)", "10"],
             ["target", "Muda unaotakiwa (dakika)", "30"]] },
  { id: "euler", name: "Euler na RK4",
    hint: "y' = f(x,y). Linaonyesha Euler, RK4 na jibu halisi.",
    fields: [["f", "f(x,y)", "x+y"], ["x0", "x0", "0"], ["y0", "y(x0)", "1"],
             ["h", "Hatua h", "0.1"], ["xe", "x unayotaka y yake", "0.2"]] },
  { id: "laplace", name: "Laplace",
    hint: "a·y'' + b·y' + c·y = f(t). Kwa first order weka a = 0.",
    fields: [["a", "a", "1"], ["b", "b", "3"], ["c", "c", "2"], ["f", "f(t)", "2"],
             ["y0", "y(0)", "0"], ["dy0", "y'(0)", "0"]] },
  { id: "laplace_fixed", name: "Laplace (assignment)",
    hint: "Swali lililowekwa: y'' + 3y' + 2y = 2, y(0) = 0, y'(0) = 0.", fields: [] },
  { id: "tests", name: "Majaribio",
    hint: "Programu inajipima yenyewe kwa maswali 7 yenye majibu yanayojulikana.", fields: [] },
];

const $ = (id) => document.getElementById(id);
const tabs = $("tabs"), form = $("form"), out = $("output"), graph = $("graph");
let current = TOOLS[0];

function field([name, label, value]) {
  return `<label>${label}<input type="text" name="${name}" value="${value}" autocomplete="off"></label>`;
}

function select(tool) {
  current = tool;
  [...tabs.children].forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === tool.id));
  $("tool-title").textContent = tool.name;
  $("tool-hint").textContent = tool.hint;
  let html = tool.fields.map(field).join("");
  if (tool.ic) {
    html += `<label class="check"><input type="checkbox" id="ic"> Nina initial condition</label>` +
            `<div class="ic" id="ic-box" hidden>${tool.ic.map(field).join("")}</div>`;
  }
  html += `<button class="run" type="submit">Tatua</button>`;
  form.innerHTML = html;
  const box = $("ic-box");
  if (box) $("ic").addEventListener("change", (e) => { box.hidden = !e.target.checked; });
  graph.hidden = true;
}

TOOLS.forEach((tool) => {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = tool.name;
  b.dataset.id = tool.id;
  b.addEventListener("click", () => select(tool));
  tabs.appendChild(b);
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const values = {};
  new FormData(form).forEach((v, k) => { values[k] = v; });
  const ic = Boolean($("ic") && $("ic").checked);
  const btn = form.querySelector(".run");
  btn.disabled = true;
  out.textContent = "Inahesabu...";
  graph.hidden = true;
  try {
    const res = await fetch(`/api/${current.id}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values, ic }),
    });
    if (!res.ok) throw new Error("bad status");
    const data = await res.json();
    out.textContent = data.output || "(hakuna matokeo)";
    if (data.image) {
      graph.src = `${data.image}?t=${Date.now()}`;
      graph.hidden = false;
    }
  } catch (err) {
    out.textContent = "Siwezi kufikia mfumo. Hakikisha umewasha server kwa amri: python python server.py";
  } finally {
    btn.disabled = false;
  }
});

select(current);