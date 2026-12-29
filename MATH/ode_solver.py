"""
ATC DIFFERENTIAL EQUATION SOLVER TOOLKIT
Module: Differential Equations (GSU 07312)

Requires: sympy, numpy, matplotlib

Run:
    python ode_solver.py

Expressions use Python/SymPy notation:
    x**2, sin(x), exp(-2*x), 3*x + 1
"""

import math
import sympy as sp
import numpy as np
import matplotlib

try:
    import matplotlib.pyplot as plt
except Exception:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

x = sp.Symbol("x", real=True)
t = sp.Symbol("t", positive=True)   # positive => no Heaviside(t) in Laplace results
s = sp.Symbol("s", positive=True)
y = sp.Function("y")

SAFE_NAMES = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "exp": sp.exp, "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt,
    "pi": sp.pi, "E": sp.E,
}


def read_expression(prompt, extra=None, default=None):
    """Read an expression and parse it with SymPy. Repeats until valid."""
    names = dict(SAFE_NAMES)
    names["x"] = x
    if extra:
        names.update(extra)
    while True:
        raw = input(prompt).strip()
        if not raw and default is not None:
            raw = default
        raw = raw.replace("^", "**")
        try:
            return sp.sympify(raw, locals=names)
        except Exception as exc:
            print(f"Invalid expression: {exc}")
            print("Examples: 2*x, x**2, exp(-x), sin(x), 3*x + 1")


def read_float(prompt, default=None):
    while True:
        raw = input(prompt).strip()
        if not raw and default is not None:
            return float(default)
        try:
            return float(raw)
        except ValueError:
            print("Please enter a valid number.")


def read_exact(prompt, default=None):
    """Read a number and return it as an exact SymPy number (e.g. 0.5 -> 1/2)."""
    return sp.nsimplify(read_float(prompt, default), rational=True)


def print_line():
    print("-" * 68)


def show(sol):
    text = str(sol.rhs).replace("**", "^").replace("exp(", "e^(")
    print(f"{sol.lhs} = {text}")


# ----------------------------------------------------------------------
# PART A
# ----------------------------------------------------------------------
def solve_first_order():
    print_line()
    print("PART A: FIRST-ORDER DIFFERENTIAL EQUATION")
    print("Enter dy/dx = f(x,y). Use x and y in your expression.")
    print("Example: 2*x or -2*y or x+y")
    rhs = read_expression("Enter f(x,y): ", extra={"y": y(x)})
    try:
        ode = sp.Eq(sp.diff(y(x), x), rhs)
        general = sp.dsolve(ode, y(x))
        print("\nGeneral solution:")
        show(general)

        choice = input("\nDo you have an initial condition? (y/n): ").strip().lower()
        if choice == "y":
            x0 = read_exact("Enter x0: ")
            y0 = read_exact("Enter y(x0): ")
            particular = sp.dsolve(ode, y(x), ics={y(x0): y0})
            print("\nParticular solution:")
            show(particular)
            print("\nVerification (substitute into the ODE):")
            candidate = particular.rhs
            residual = sp.simplify(sp.diff(candidate, x) - rhs.subs(y(x), candidate))
            print("Left side minus right side =", residual)
            print("A zero result means the solution satisfies the equation.")
    except Exception as exc:
        print("The equation could not be solved by the selected symbolic method.")
        print("Details:", exc)


# ----------------------------------------------------------------------
# PART B
# ----------------------------------------------------------------------
def solve_second_order():
    print_line()
    print("PART B: SECOND-ORDER LINEAR EQUATION")
    print("Equation: a*y'' + b*y' + c*y = f(x)")
    a = read_exact("Enter a (non-zero): ")
    while a == 0:
        print("a must not be zero for a second-order equation.")
        a = read_exact("Enter a: ")
    b = read_exact("Enter b: ")
    c = read_exact("Enter c: ")
    forcing = read_expression("Enter f(x) (0 for homogeneous): ", default="0")
    ode = sp.Eq(a * sp.diff(y(x), x, 2) + b * sp.diff(y(x), x) + c * y(x), forcing)

    m = sp.Symbol("m")
    char_poly = a * m**2 + b * m + c
    roots = sp.solve(char_poly, m)
    discriminant = sp.simplify(b * b - 4 * a * c)

    print("\nCharacteristic equation:")
    sp.pprint(sp.Eq(char_poly, 0))
    print("Characteristic roots:", roots)
    if discriminant > 0:
        print("Case: two distinct real roots.")
    elif discriminant == 0:
        print("Case: repeated real root.")
    else:
        print("Case: complex conjugate roots.")

    try:
        solution = sp.dsolve(ode, y(x))
        print("\nGeneral solution (complementary plus particular where applicable):")
        show(solution)
        if input("\nApply initial conditions? (y/n): ").strip().lower() == "y":
            x0 = read_exact("Enter x0: ")
            y0 = read_exact("Enter y(x0): ")
            dy0 = read_exact("Enter y'(x0): ")
            particular = sp.dsolve(
                ode, y(x),
                ics={y(x0): y0, sp.diff(y(x), x).subs(x, x0): dy0},
            )
            print("\nSolution satisfying initial conditions:")
            show(particular)
    except Exception as exc:
        print("Could not obtain a symbolic solution for this input:", exc)


# ----------------------------------------------------------------------
# PART D (menu option 4)
# ----------------------------------------------------------------------
def laplace_assignment():
    print_line()
    print("PART D: LAPLACE TRANSFORM ASSIGNMENT PROBLEM")
    print("Solve y'' + 3y' + 2y = 2, y(0)=0, y'(0)=0.")
    # L{y''} = s^2 Y - s y(0) - y'(0);  L{y'} = sY - y(0);  L{2} = 2/s
    Ysym = sp.Symbol("Y")
    equation_Y = sp.Eq((s**2 + 3 * s + 2) * Ysym, 2 / s)
    Y_expr = sp.factor(sp.solve(equation_Y, Ysym)[0])
    print("\nTransformed equation:")
    sp.pprint(equation_Y)
    print("\nY(s):")
    sp.pprint(Y_expr)
    print("\nPartial fractions:")
    sp.pprint(sp.apart(Y_expr, s))
    answer = sp.inverse_laplace_transform(Y_expr, s, t)
    answer = sp.simplify(answer.subs(sp.Heaviside(t), 1))
    print("\nInverse Laplace transform y(t):")
    sp.pprint(answer)
    print("\nLong-term limit:")
    print("lim y(t) as t -> infinity =", sp.limit(answer, t, sp.oo))
    return answer


# ----------------------------------------------------------------------
# PART C (menu option 3)
# ----------------------------------------------------------------------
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


def cooling_model():
    print_line()
    print("PART C: NEWTON'S LAW OF COOLING")
    print("Press Enter to use the assignment's given data.")

    def ask():
        return (
            read_float("Initial sample temperature T(0) [90]: ", 90),
            read_float("Surrounding temperature [25]: ", 25),
            read_float("Measured temperature [60]: ", 60),
            read_float("Time of measured temperature in minutes [10]: ", 10),
            read_float("Time at which temperature is required [30]: ", 30),
        )

    T0, Ts, T1, time1, target_time = ask()
    while time1 <= 0 or target_time <= 0 or T0 <= T1 or T1 <= Ts:
        print("Use positive times and data satisfying T0 > T_measured > T_surroundings.")
        T0, Ts, T1, time1, target_time = ask()

    k = math.log((T0 - Ts) / (T1 - Ts)) / time1

    def f(time, temp):
        return -k * (temp - Ts)

    def exact(time):
        return Ts + (T0 - Ts) * math.exp(-k * time)

    print(f"Cooling constant k = {k:.8f} per minute")
    print(f"Analytical temperature at {target_time:g} minutes = "
          f"{exact(target_time):.6f} °C")
    print(f"\nNumerical comparison at t = {target_time:g} minutes:")

    results = []
    steps = (1.0, 0.5)
    for h in steps:
        n = int(round(target_time / h))
        _, ye = euler(f, 0.0, T0, h, n)
        _, yr = rk4(f, 0.0, T0, h, n)
        e_err = abs(ye[-1] - exact(target_time))
        r_err = abs(yr[-1] - exact(target_time))
        results.append((h, ye[-1], e_err, yr[-1], r_err))
        print(f"h={h:4.2f}: Euler={ye[-1]:.6f}, error={e_err:.6g}; "
              f"RK4={yr[-1]:.6f}, error={r_err:.6g}")

    grid = np.linspace(0, target_time, max(2, int(target_time * 10) + 1))
    plt.figure(figsize=(9, 5.5))
    plt.plot(grid, [exact(v) for v in grid], label="Analytical solution", linewidth=2)
    for h, marker in zip(steps, ("o", "x")):
        n = int(round(target_time / h))
        te, ye = euler(f, 0.0, T0, h, n)
        tr, yr = rk4(f, 0.0, T0, h, n)
        plt.plot(te, ye, marker=marker, linestyle="--", label=f"Euler h={h}")
        plt.plot(tr, yr, marker=marker, linestyle=":", label=f"RK4 h={h}")
    plt.title("Newton's Law of Cooling: Analytical, Euler and RK4")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Temperature (°C)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("cooling_comparison.png", dpi=180)
    print("\nGraph saved as cooling_comparison.png")
    try:
        plt.show()
    except Exception:
        pass
    plt.close()
    return results, k, exact(target_time)


# ----------------------------------------------------------------------
# PART F (menu option 6): Euler and RK4 for any y' = f(x, y)
# ----------------------------------------------------------------------
def euler_rk4_general():
    print_line()
    print("PART F: EULER AND RK4 FOR y' = f(x,y)")
    print("Example: x + y   or   -2*y   or   x*y   or   y - x**2 + 1")
    ys = sp.Symbol("y")
    rhs = read_expression("Enter f(x,y): ", extra={"y": ys})
    x0 = read_float("Enter x0: ")
    y0 = read_float("Enter y(x0): ")
    h = read_float("Enter step size h: ")
    while h <= 0:
        print("h must be positive.")
        h = read_float("Enter step size h: ")
    xe = read_float("Enter the x value where y is required: ")
    while xe <= x0:
        print("The required x must be greater than x0.")
        xe = read_float("Enter the x value where y is required: ")

    n = int(round((xe - x0) / h))
    fn = sp.lambdify((x, ys), rhs, "math")

    def f(xv, yv):
        return float(fn(xv, yv))

    xe_vals, ye = euler(f, x0, y0, h, n)
    xr_vals, yr = rk4(f, x0, y0, h, n)

    exact = None
    ode = sp.Eq(sp.diff(y(x), x), rhs.subs(ys, y(x)))
    for hint in ("separable", "1st_linear", "Bernoulli"):
        try:
            sol = sp.dsolve(
                ode, y(x), hint=hint,
                ics={y(sp.nsimplify(x0)): sp.nsimplify(y0)},
            ).rhs
            exact = sp.lambdify(x, sol, "math")
            print("\nExact solution:")
            show(sp.Eq(y(x), sol))
            break
        except Exception:
            continue

    print(f"\nSteps: n = {n}, h = {h:g}")
    header = f"{'n':>3} {'x':>8} {'Euler':>14} {'RK4':>14}"
    if exact:
        header += f" {'Exact':>14}"
    print(header)
    for i in range(n + 1):
        row = f"{i:>3} {xe_vals[i]:>8.4f} {ye[i]:>14.6f} {yr[i]:>14.6f}"
        if exact:
            row += f" {float(exact(xe_vals[i])):>14.6f}"
        print(row)

    print(f"\nEuler  y({xe:g}) = {ye[-1]:.6f}")
    print(f"RK4    y({xe:g}) = {yr[-1]:.6f}")
    if exact:
        ex = float(exact(xe_vals[-1]))
        print(f"Exact  y({xe:g}) = {ex:.6f}")
        print(f"Euler error = {abs(ye[-1] - ex):.6g}")
        print(f"RK4 error   = {abs(yr[-1] - ex):.6g}")
    else:
        print("(No closed-form exact solution found by the selected methods.)")


# ----------------------------------------------------------------------
# PART G (menu option 7): Laplace transform solver for a*y'' + b*y' + c*y = f(t)
# ----------------------------------------------------------------------
def laplace_general():
    print_line()
    print("PART G: LAPLACE TRANSFORM SOLVER")
    print("Equation: a*y'' + b*y' + c*y = f(t)   (use a = 0 for first order)")
    print("f(t) examples: 0, 2, exp(-t), sin(t), 8*t")
    a = read_exact("Enter a: ")
    b = read_exact("Enter b: ")
    c = read_exact("Enter c: ")
    if a == 0 and b == 0:
        print("a and b cannot both be zero.")
        return None
    forcing = read_expression("Enter f(t): ", extra={"t": t}, default="0")
    y0 = read_exact("Enter y(0): ")
    dy0 = read_exact("Enter y'(0) (0 if first order): ", 0) if a != 0 else sp.Integer(0)

    Ysym = sp.Symbol("Y")
    F = sp.laplace_transform(forcing, t, s, noconds=True)
    lhs = a * (s**2 * Ysym - s * y0 - dy0) + b * (s * Ysym - y0) + c * Ysym
    equation_Y = sp.Eq(lhs, F)
    Y_expr = sp.factor(sp.solve(equation_Y, Ysym)[0])

    print("\nL{f(t)} = F(s) =", F)
    print("\nTransformed equation:")
    sp.pprint(equation_Y)
    print("\nY(s) =", Y_expr)
    print("\nPartial fractions:")
    sp.pprint(sp.apart(Y_expr, s))
    try:
        answer = sp.inverse_laplace_transform(Y_expr, s, t)
        answer = sp.simplify(answer.subs(sp.Heaviside(t), 1))
        print("\nInverse Laplace transform:")
        show(sp.Eq(sp.Function("y")(t), answer))
        check = sp.simplify(
            a * sp.diff(answer, t, 2) + b * sp.diff(answer, t) + c * answer - forcing
        )
        print("Check (left side minus f(t)) =", check)
        return answer
    except Exception as exc:
        print("Could not invert Y(s):", exc)
        return None


# ----------------------------------------------------------------------
# PART E (menu option 5)
# ----------------------------------------------------------------------
def exact_cooling_value():
    k = math.log(65.0 / 35.0) / 10.0
    return 25.0 + 65.0 * math.exp(-k * 30.0)


def run_tests():
    print_line()
    print("PART E: AUTOMATED TEST CASES")
    checks = []

    sol = sp.dsolve(sp.Eq(sp.diff(y(x), x), 2 * x), y(x), ics={y(0): 1}).rhs
    checks.append(("First order: y'=2x, y(0)=1",
                   sp.simplify(sol - (x**2 + 1)) == 0, "y = x**2 + 1"))

    sol = sp.dsolve(sp.Eq(sp.diff(y(x), x) + 2 * y(x), 6), y(x), ics={y(0): 1}).rhs
    checks.append(("First order: y'+2y=6, y(0)=1",
                   sp.simplify(sol - (3 - 2 * sp.exp(-2 * x))) == 0,
                   "y = 3 - 2*exp(-2*x)"))

    m = sp.Symbol("m")
    checks.append(("Second order: distinct real roots",
                   sorted(sp.solve(m**2 - 5 * m + 6, m)) == [2, 3], "roots = 2, 3"))
    checks.append(("Second order: repeated real root",
                   sp.solve(m**2 - 4 * m + 4, m) == [2], "root = 2 (multiplicity 2)"))
    checks.append(("Second order: complex roots",
                   set(sp.solve(m**2 + 4, m)) == {2 * sp.I, -2 * sp.I}, "roots = +/- 2i"))

    Y = 2 / (s * (s + 1) * (s + 2))
    ly = sp.inverse_laplace_transform(Y, s, t).subs(sp.Heaviside(t), 1)
    expected = 1 - 2 * sp.exp(-t) + sp.exp(-2 * t)
    checks.append(("Laplace transform initial-value problem",
                   sp.simplify(ly - expected) == 0, "y = 1 - 2e**(-t) + e**(-2t)"))

    expected_cooling = 25 + 65 * (7 / 13) ** 3
    checks.append(("Newton cooling at 30 minutes",
                   abs(exact_cooling_value() - expected_cooling) < 1e-10,
                   f"T(30) = {expected_cooling:.6f} deg C"))

    print(f"{'Test case':48} {'Status':10} Expected result")
    print("-" * 100)
    passed_count = 0
    for name, passed, expected_result in checks:
        passed_count += int(passed)
        print(f"{name:48} {'PASS' if passed else 'FAIL':10} {expected_result}")
    print(f"\nResult: {passed_count}/{len(checks)} tests passed.")


def main():
    while True:
        print("\n" + "=" * 68)
        print("        ATC DIFFERENTIAL EQUATION SOLVER TOOLKIT")
        print("=" * 68)
        print("1. Solve a first-order differential equation")
        print("2. Solve a second-order linear differential equation")
        print("3. Newton's law of cooling (Euler and RK4 + graph)")
        print("4. Laplace transform assignment problem")
        print("5. Run test cases")
        print("6. Euler and RK4 for any y' = f(x,y)")
        print("7. Laplace transform solver for any a*y'' + b*y' + c*y = f(t)")
        print("0. Exit")
        try:
            choice = input("Select an option (0-7): ").strip()
        except EOFError:
            break
        if choice == "1":
            solve_first_order()
        elif choice == "2":
            solve_second_order()
        elif choice == "3":
            cooling_model()
        elif choice == "4":
            laplace_assignment()
        elif choice == "5":
            run_tests()
        elif choice == "6":
            euler_rk4_general()
        elif choice == "7":
            laplace_general()
        elif choice == "0":
            print("Thank you for using the ATC ODE Solver Toolkit.")
            break
        else:
            print("Invalid choice. Enter a number from 0 to 7.")


if __name__ == "__main__":
    main()

