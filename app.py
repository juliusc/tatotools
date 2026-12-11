import math

from collections import defaultdict

from flask import Flask, render_template, jsonify, redirect, request, send_from_directory
import requests
import json
import os

import numpy as np
import cvxpy as cp

import lib
import optimization

app = Flask(__name__)

API_BASE_URL = "https://api.g2.galactictycoons.com/public"

os.makedirs("data/base", exist_ok=True)
os.makedirs("data/warehouse", exist_ok=True)


@app.errorhandler(Exception)
def handle_app_error(e):
    return jsonify(error=type(e).__name__, message=str(e)), e.status_code


# Store timestamp in session to persist across pages
@app.route('/')
def index():
    return redirect("/plan")

@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'),'favicon.ico', mimetype='image/vnd.microsoft.icon')


@app.route('/apikey')
def apikey():
    return render_template('apikey.html')


@app.route('/settings')
def settings():
    return render_template('settings.html')


@app.route('/plan')
def plan():
    return render_template('plan.html')


@app.route('/fetch-bases', methods=['GET'])
def fetch_bases():
    api_key = request.headers.get("Gt-Api-Key")
    bases_data = lib.load_bases_data(api_key=api_key)
    return jsonify(sorted([(base_data["name"], base_data["id"]) for base_data in bases_data.values()])) 


@app.route('/compute-plan')
def compute_plan():
    api_key = request.headers.get("Gt-Api-Key")
    company_data, bases_data = lib.load_company_and_bases_data(api_key)
    exchange_data = lib.load_exchange_data(api_key)
    exchange_orders_data = lib.load_exchange_orders(api_key)
    warehouses_data = lib.load_warehouses_data(api_key)

    base_ids = [int(x) for x in request.args.getlist("base_ids")]
    budget = request.args["budget"]
    budget = float(budget) if budget else None
    duration = float(request.args["duration"]) / 24
    consumables_duration = request.args["consumables_duration"]
    consumables_duration = float(consumables_duration) / 24 if consumables_duration else None
    max_weight = request.args["max_weight"]
    max_weight = int(max_weight) if max_weight else None
    repair_threshold = request.args["repair_threshold"]
    repair_threshold = float(repair_threshold) if repair_threshold else None
    repair_delay = request.args["repair_delay"]
    repair_delay = float(repair_delay) / 24 if repair_delay else 0.0
    limit_to_prod_orders = (
        request.args.get("limit_to_prod_orders", "false").lower() == "true"
    )
    exceed_duration = (
        request.args.get("exceed_duration", "false").lower() == "true"
    )

    only_outputs_sellable = True if request.args.get("only_outputs_sellable") == "true" else False

    plan_orders = optimization.plan_production2(
        base_ids,
        company_data,
        bases_data,
        warehouses_data,
        budget,
        duration,
        exchange_data,
        exchange_orders_data,
        consumables_duration=consumables_duration,
        max_weight=max_weight,
        limit_to_prod_orders=limit_to_prod_orders,
        exceed_duration=exceed_duration,
        only_outputs_sellable=only_outputs_sellable,
        repair_threshold=repair_threshold,
        repair_delay=repair_delay
    )

    return optimization.prepare_report(
        base_ids,
        plan_orders,
        consumables_duration or duration,
        repair_threshold,
        repair_delay,
        company_data,
        bases_data,
        warehouses_data)


@app.post('/wishlist-add')
def wishlist_add():
    api_key = request.headers.get("Gt-Api-Key")
    headers = {
        'accept': 'text/plain',
        'Content-Type': 'application/json'
    }

    base_ids = [x["wishlistId"] for x in request.json]
    print("deleting...")
    r1 = requests.post(f"{API_BASE_URL}/wishlists/deletemany?apikey={api_key}", json=base_ids)
    lib.handle_gt_api_response(r1)
    print("deletemany:", r1.status_code, r1.text)

    print("uploading...")
    r2 = requests.post(f"{API_BASE_URL}/wishlists/additems?apikey={api_key}", json=request.json)
    lib.handle_gt_api_response(r2)

    print("done")

    return {"status": "ok"}


@app.route('/fetch-supplies', methods=['GET'])
def compute_supplies():
    api_key = request.headers.get("Gt-Api-Key")
    # lib.fetch_api_data_if_needed(f"{API_BASE_URL}/company?apikey={api_key}", "data/company_data.json", 180)
    company_data, bases_data = lib.load_company_and_bases_data(api_key=api_key)
    warehouses_data = lib.load_warehouses_data(api_key=api_key)

    rows = []
    for base_id, base_data in bases_data.items():
        if base_data["vacation"]:
            continue
        base_data = bases_data[base_id]
        warehouse_data = warehouses_data[lib.get_base_warehouse_id(base_data)]
        # warehouse_data = lib.load_warehouse_data(lib.get_base_warehouse_id(base_data))
        consum_vec = lib.get_total_base_consumption(base_data)
        storage_vec = lib.get_warehouse_contents_vec(warehouse_data)
        consum_mats = np.where(consum_vec > 0)

        min_consum_time = (storage_vec[consum_mats] / consum_vec[consum_mats]).min()

        prod_time_max = optimization.get_full_production_time(base_id, bases_data, company_data, warehouses_data, limit_to_prod_orders=False)
        prod_time_actual = optimization.get_full_production_time(base_id, bases_data, company_data, warehouses_data, limit_to_prod_orders=True)

        rows.append({
            "name": base_data["name"],
            "base_id": base_data["id"],
            "hrs_until_slowdown": lib.get_time_string(min(min_consum_time, prod_time_actual)),
            "consumables_hrs": lib.get_time_string(min_consum_time),
            "prod_hrs_max": lib.get_time_string(prod_time_max),
            "prod_hrs_actual": lib.get_time_string(prod_time_actual),
            "key": min(min_consum_time, prod_time_actual)
        })

    rows = sorted(rows, key=lambda x: x["key"])

    return jsonify(rows)