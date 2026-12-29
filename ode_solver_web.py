"""
ATC DIFFERENTIAL EQUATION SOLVER TOOLKIT (Browser via Streamlit)
Module: Differential Equations (GSU 07312)
Pure Python code - no manual HTML, CSS, or JS files.

Install:
    pip install streamlit sympy numpy matplotlib

Run (in PyCharm Terminal):
    streamlit run ode_solver_web.py
"""

import math
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

x = sp.Symbol("x", real=True)
t = sp.Symbol("t", positive=True)
s = sp.Symbol("s", positive=True)
y = sp.Function("y")

SAFE_NAMES = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "exp": sp.exp, "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt,
    "pi": sp.pi, "E": sp.E,
}


def parse_expr(raw: str, extra=None, default="0"):
    text = (raw or "").strip() or default
    text = text.replace("^", "**")
    names = dict(SAFE_NAMES)
    names["x"] = x
    if extra:
        names.update(extra)
    return sp.sympify(text, locals=names)


def parse_exact(raw: str):
    val = parse_expr(raw, default="0")
    if not val.is_number:
        raise ValueError("Weka namba au sehemu halali (mfano: 2, -0.5, 1/3).")
    return sp.nsimplify(val, rational=True)


def fmt_eq(sol) -> str:
    text = str(sol.rhs).replace("**", "^").replace("exp(", "e^(")
    return f"{sol.lhs} = {text}"


def euler(f, t0, y0, h, n):
    times, values = [t0], [y0]
    ct, cy = t0, y0
    for _ in range(n):
        cy = cy + h * f(ct, cy)
        ct = ct + h
        times.append(ct)
        values.append(cy)
    return np.array(times), np.array(values)


def rk4(f, t0, y0, h, n):
    times, values = [t0], [y0]
    ct, cy = t0, y0
    for _ in range(n):
        k1 = f(ct, cy)
        k2 = f(ct + h / 2, cy + h * k1 / 2)
        k3 = f(ct + h / 2, cy + h * k2 / 2)
        k4 = f(ct + h, cy + h * k3)
        cy = cy + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        ct = ct + h
        times.append(ct)
        values.append(cy)
    return np.array(times), np.array(values)


st.set_page_config(page_title="ATC ODE Solver Toolkit", layout="wide")
st.title("ATC DIFFERENTIAL EQUATION SOLVER TOOLKIT")
st.caption("Module: Differential Equations (GSU 07312) — Pure Python (Streamlit)")

mode = st.sidebar.selectbox(
    "Chagua sehemu",
    [
        "1. Oda ya 1 (First-Order)",
        "2. Oda ya 2 (Second-Order)",
        "3. Newton's Law of Cooling + Grafu",
        "4. Laplace Transform",
        "5. Euler & RK4 (Jumla)",
        "6. Majaribio ya Kiotomatiki",
    ],
)

if mode.startswith("1."):
    rhs_raw = st.text_input("f(x, y) ambapo dy/dx = f(x, y)", "2*x")
    use_ic = st.checkbox("Tumia masharti ya awali (Initial Condition)")
    x0_raw = st.text_input("x0", "0", disabled=not use_ic)
    y0_raw = st.text_input("y(x0)", "1", disabled=not use_ic)

    if st.button("Tatua"):
        try:
            rhs = parse_expr(rhs_raw, extra={"y": y(x)})
            ode = sp.Eq(sp.diff(y(x), x), rhs)
            gen = sp.dsolve(ode, y(x))
            st.write("**General solution:**", fmt_eq(gen))
            if use_ic:
                part = sp.dsolve(ode, y(x), ics={y(parse_exact(x0_raw)): parse_exact(y0_raw)})
                st.write("**Particular solution:**", fmt_eq(part))
                res = sp.simplify(sp.diff(part.rhs, x) - rhs.subs(y(x), part.rhs))
                st.write("**Verification (LHS - RHS):**", str(res))
        except Exception as exc:
            st.error(str(exc))

elif mode.startswith("2."):
    col1, col2, col3 = st.columns(3)
    a_raw = col1.text_input("a (si sifuri)", "1")
    b_raw = col2.text_input("b", "-5")
    c_raw = col3.text_input("c", "6")
    forcing_raw = st.text_input("f(x)", "0")

    if st.button("Tatua Oda ya 2"):
        try:
            a = parse_exact(a_raw)
            if a == 0:
                raise ValueError("a lazima isiwe sifuri.")
            b = parse_exact(b_raw)
            c = parse_exact(c_raw)
            forcing = parse_expr(forcing_raw, default="0")
            ode = sp.Eq(a * sp.diff(y(x), x, 2) + b * sp.diff(y(x), x) + c * y(x), forcing)
            m = sp.Symbol("m")
            poly = a * m**2 + b * m + c
            roots = sp.solve(poly, m)
            sol = sp.dsolve(ode, y(x))
            st.write("**Characteristic equation:**", f"{poly} = 0")
            st.write("**Roots:**", str(roots))
            st.write("**General solution:**", fmt_eq(sol))
        except Exception as exc:
            st.error(str(exc))

elif mode.startswith("3."):
    col1, col2, col3 = st.columns(3)
    T0 = col1.number_input("T(0) [°C]", value=90.0)
    Ts = col2.number_input("T_surrounding [°C]", value=25.0)
    T1 = col3.number_input("T_measured [°C]", value=60.0)
    col4, col5 = st.columns(2)
    t1 = col4.number_input("t_measured [min]", min_value=0.1, value=10.0)
    target = col5.number_input("t_target [min]", min_value=0.1, value=30.0)

    if st.button("Kokotoa na Chora Grafu"):
        if not (T0 > T1 > Ts):
            st.error("Hakikisha T0 > T_measured > T_surrounding.")
        else:
            k = math.log((T0 - Ts) / (T1 - Ts)) / t1
            exact_val = Ts + (T0 - Ts) * math.exp(-k * target)

            def f(_, temp):
                return -k * (temp - Ts)

            st.write(f"**k** = `{k:.8f}` /min | **Exact T({target:g})** = `{exact_val:.6f} °C`")

            fig, ax = plt.subplots(figsize=(8, 4))
            grid = np.linspace(0, target, max(2, int(target * 10) + 1))
            ax.plot(grid, Ts + (T0 - Ts) * np.exp(-k * grid), label="Analytical", linewidth=2)

            rows = []
            for h, marker in ((1.0, "o"), (0.5, "x")):
                n = max(1, int(round(target / h)))
                te, ye = euler(f, 0.0, T0, h, n)
                tr, yr = rk4(f, 0.0, T0, h, n)
                rows.append({
                    "h": h,
                    "Euler": round(float(ye[-1]), 6),
                    "Euler Error": float(f"{abs(ye[-1] - exact_val):.6g}"),
                    "RK4": round(float(yr[-1]), 6),
                    "RK4 Error": float(f"{abs(yr[-1] - exact_val):.6g}"),
                })
                ax.plot(te, ye, marker=marker, ls="--", label=f"Euler h={h}")
                ax.plot(tr, yr, marker=marker, ls=":", label=f"RK4 h={h}")

            ax.set_title("Newton's Law of Cooling: Analytical, Euler and RK4")
            ax.set_xlabel("Time (minutes)")
            ax.set_ylabel("Temperature (°C)")
            ax.grid(True)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(rows, use_container_width=True)

elif mode.startswith("4."):
    col1, col2, col3 = st.columns(3)
    a_raw = col1.text_input("a", "1")
    b_raw = col2.text_input("b", "3")
    c_raw = col3.text_input("c", "2")
    forcing_raw = st.text_input("f(t)", "2")
    col4, col5 = st.columns(2)
    y0_raw = col4.text_input("y(0)", "0")
    dy0_raw = col5.text_input("y'(0)", "0")

    if st.button("Tatua kwa Laplace"):
        try:
            a = parse_exact(a_raw)
            b = parse_exact(b_raw)
            c = parse_exact(c_raw)
            forcing = parse_expr(forcing_raw, extra={"t": t}, default="0")
            y0 = parse_exact(y0_raw)
            dy0 = parse_exact(dy0_raw) if a != 0 else sp.Integer(0)

            Ysym = sp.Symbol("Y")
            F = sp.laplace_transform(forcing, t, s, noconds=True)
            lhs = a * (s**2 * Ysym - s * y0 - dy0) + b * (s * Ysym - y0) + c * Ysym
            Y_expr = sp.factor(sp.solve(sp.Eq(lhs, F), Ysym)[0])
            ans = sp.simplify(sp.inverse_laplace_transform(Y_expr, s, t).subs(sp.Heaviside(t), 1))

            st.write("**Y(s):**", str(Y_expr))
            st.write("**Partial fractions:**", str(sp.apart(Y_expr, s)))
            st.write("**y(t):**", str(ans))
        except Exception as exc:
            st.error(str(exc))

elif mode.startswith("5."):
    rhs_raw = st.text_input("f(x, y)", "x + y")
    col1, col2, col3, col4 = st.columns(4)
    x0 = col1.number_input("x0", value=0.0)
    y0 = col2.number_input("y0", value=1.0)
    h = col3.number_input("h", min_value=1e-4, value=0.1)
    xe = col4.number_input("x_end", value=0.5)

    if st.button("Kokotoa Euler & RK4"):
        try:
            if xe <= x0:
                raise ValueError("x_end lazima iwe kubwa kuliko x0.")
            ys = sp.Symbol("y")
            rhs = parse_expr(rhs_raw, extra={"y": ys})
            n = max(1, int(round((xe - x0) / h)))
            h_eff = (xe - x0) / n
            fn = sp.lambdify((x, ys), rhs, "math")
            f = lambda xv, yv: float(fn(xv, yv))

            xs, ye = euler(f, x0, y0, h_eff, n)
            _, yr = rk4(f, x0, y0, h_eff, n)

            table = [
                {"n": i, "x": round(float(xs[i]), 4), "Euler": round(float(ye[i]), 6), "RK4": round(float(yr[i]), 6)}
                for i in range(n + 1)
            ]
            st.dataframe(table, use_container_width=True)
        except Exception as exc:
            st.error(str(exc))

else:
    if st.button("Endesha Majaribio Yote"):
        checks = []
        sol = sp.dsolve(sp.Eq(sp.diff(y(x), x), 2 * x), y(x), ics={y(0): 1}).rhs
        checks.append(("y'=2x, y(0)=1", sp.simplify(sol - (x**2 + 1)) == 0))

        sol = sp.dsolve(sp.Eq(sp.diff(y(x), x) + 2 * y(x), 6), y(x), ics={y(0): 1}).rhs
        checks.append(("y'+2y=6, y(0)=1", sp.simplify(sol - (3 - 2 * sp.exp(-2 * x))) == 0))

        m = sp.Symbol("m")
        checks.append(("Roots m^2-5m+6", sorted(sp.solve(m**2 - 5 * m + 6, m)) == [2, 3]))
        checks.append(("Roots m^2-4m+4", sp.solve(m**2 - 4 * m + 4, m) == [2]))
        checks.append(("Roots m^2+4", set(sp.solve(m**2 + 4, m)) == {2 * sp.I, -2 * sp.I}))

        Y = 2 / (s * (s + 1) * (s + 2))
        ly = sp.inverse_laplace_transform(Y, s, t).subs(sp.Heaviside(t), 1)
        expected = 1 - 2 * sp.exp(-t) + sp.exp(-2 * t)
        checks.append(("Laplace IVP", sp.simplify(ly - expected) == 0))

        k = math.log(65.0 / 35.0) / 10.0
        val = 25.0 + 65.0 * math.exp(-k * 30.0)
        exp_val = 25 + 65 * (7 / 13) ** 3
        checks.append(("Cooling T(30)", abs(val - exp_val) < 1e-10))

        passed = sum(1 for _, ok in checks if ok)
        for name, ok in checks:
            st.write(f"{'PASS' if ok else 'FAIL'} — {name}")
        st.success(f"Jumla: {passed}/{len(checks)} zimefaulu.")

