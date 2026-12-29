from flask import Flask, render_template, request, jsonify
import traceback

# Import functions from your original Python file
from ode_solver import (
    solve_first_order,
    solve_second_order,
    cooling_model,
    laplace_assignment,
    run_tests,
    euler_rk4_general,
    laplace_general
)

app = Flask(__name__)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# API: SOLVE DIFFERENTIAL EQUATIONS
# --------------------------------------------------

@app.route("/api/solve", methods=["POST"])
def solve_equation():

    try:

        data = request.get_json(silent=True) or {}

        mode = data.get("mode")

        # ------------------------------------------
        # OPTION 1: FIRST ORDER DIFFERENTIAL EQUATION
        # ------------------------------------------

        if mode == "first":

            result = solve_first_order(data)

        # ------------------------------------------
        # OPTION 2: SECOND ORDER DIFFERENTIAL EQUATION
        # ------------------------------------------

        elif mode == "second":

            result = solve_second_order(data)

        # ------------------------------------------
        # OPTION 3: NEWTON'S LAW OF COOLING
        # ------------------------------------------

        elif mode == "cooling":

            result = cooling_model(data)

        # ------------------------------------------
        # OPTION 4: LAPLACE ASSIGNMENT
        # ------------------------------------------

        elif mode == "assignment":

            result = laplace_assignment(data)

        # ------------------------------------------
        # OPTION 5: AUTOMATED TEST CASES
        # ------------------------------------------

        elif mode == "tests":

            result = run_tests()

        # ------------------------------------------
        # OPTION 6: EULER AND RK4
        # ------------------------------------------

        elif mode == "numerical":

            result = euler_rk4_general(data)

        # ------------------------------------------
        # OPTION 7: GENERAL LAPLACE SOLVER
        # ------------------------------------------

        elif mode == "laplace":

            result = laplace_general(data)

        else:

            return jsonify({
                "success": False,
                "error": "Invalid solving option selected."
            }), 400

        return jsonify({
            "success": True,
            "result": result
        })

    except Exception as error:

        traceback.print_exc()

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/api/status", methods=["GET"])
def system_status():

    return jsonify({
        "success": True,
        "message": "ATC Differential Equation Solver is running.",
        "module": "Differential Equations",
        "module_code": "GSU 07312"
    })


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )