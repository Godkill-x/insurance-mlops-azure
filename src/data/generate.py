"""Kalponik motor insurance company-r data banay. Kono asol manush ba company nei.

  data/history/*.csv            2022-01 theke 2024-12: model ekhan theke shikhbe
  data/incoming/2025-MM/*.csv   proti mash-er notun data: pore ek ek kore "ashbe"

Seed fixed, tai jotobar chalabe ek-i data asbe.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS, N_AGENTS, N_GARAGES = 150_000, 3_000, 2_500
START, CUT, END = (np.datetime64(d) for d in ("2022-01-01", "2025-01-01", "2026-01-01"))
OUT = Path(__file__).resolve().parents[2] / "data"
rng = np.random.default_rng(SEED)

CITIES = ["Kolkata", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
          "Patna", "Bhopal", "Indore", "Surat", "Nagpur", "Guwahati", "Ranchi", "Siliguri", "Durgapur", "Asansol"]
CITY_P = np.array([9, 12, 12, 10, 8, 8, 7, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1]) / 100


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def pick(values, size, p=None):
    return rng.choice(np.array(values, dtype=object), size=size, p=p)


def days(n):
    return np.asarray(n).astype("timedelta64[D]")


def codes(prefix, numbers, width=6):
    return np.array([f"{prefix}{i:0{width}d}" for i in numbers], dtype=object)


def blank(series, share):
    """Kichu ghor faka kore dey (missing value)."""
    s = pd.Series(series).copy()
    s[rng.random(len(s)) < share] = None
    return s


def messy_city(city):
    """Alada system-e ek-i shohor alada banan-e lekha thake."""
    city, r = city.copy(), rng.random(len(city))
    city[r < 0.03] = [c.upper() for c in city[r < 0.03]]
    m = (r > 0.03) & (r < 0.05)
    city[m] = [c + " " for c in city[m]]
    city[(city == "Kolkata") & (r > 0.95)] = "Calcutta"
    city[(city == "Bengaluru") & (r > 0.90)] = "Bangalore"
    return city


# ---------------------------------------------------------------- master table
def make_agents():
    risk = rng.gamma(0.35, 1.0, N_AGENTS).clip(0, 4)          # lukano: koto ta sondehojonok
    return pd.DataFrame({
        "agent_id": codes("AG", range(N_AGENTS), 5),
        "agent_city": pick(CITIES, N_AGENTS, CITY_P),
        "agent_join_date": np.datetime64("2012-01-01") + days(rng.integers(0, 3600, N_AGENTS)),
        "agent_type": pick(["Individual", "Corporate", "Broker"], N_AGENTS, [0.7, 0.2, 0.1]),
        "agent_rating": blank(rng.integers(1, 6, N_AGENTS), 0.15),
    }), risk


def make_garages():
    risk = rng.gamma(0.35, 1.1, N_GARAGES).clip(0, 4)
    return pd.DataFrame({
        "garage_id": codes("GR", range(N_GARAGES), 5),
        "garage_city": pick(CITIES, N_GARAGES, CITY_P),
        "is_network_garage": (rng.random(N_GARAGES) < 0.6 - 0.1 * risk.clip(0, 2)).astype(int),
        "garage_open_year": rng.integers(1990, 2022, N_GARAGES),
        "garage_capacity": rng.integers(5, 80, N_GARAGES),
    }), risk


def make_customers():
    n = N_CUSTOMERS
    first = START + days(np.where(rng.random(n) < 0.45, rng.integers(0, 365, n), rng.integers(365, 1461, n)))
    age = rng.normal(40, 11, n).clip(18, 80).astype(int)
    dob = first - days(age * 365 + rng.integers(0, 365, n))
    income = np.exp(rng.normal(13.3, 0.6, n)).round(-3)
    city = pick(CITIES, n, CITY_P)
    df = pd.DataFrame({
        "customer_id": codes("CU", range(n)),
        "customer_name": codes("Customer ", range(n)),
        "mobile": codes("00000", rng.integers(0, 99999, n), 5),
        "email": [f"customer{i}@example.com" for i in range(n)],
        "date_of_birth": dob,
        "gender": pick(["M", "F", "O"], n, [0.68, 0.315, 0.005]),
        "marital_status": blank(pick(["Married", "Single", "Other"], n, [0.66, 0.3, 0.04]), 0.06),
        "occupation": blank(pick(["Salaried", "Business", "Self-employed", "Retired", "Student"], n,
                                 [0.5, 0.22, 0.18, 0.06, 0.04]), 0.12),
        "annual_income": blank(income, 0.18),
        "city": messy_city(city),
        "pincode": 100_000 + pd.Series(city).map({c: i for i, c in enumerate(CITIES)}).to_numpy() * 1000
                   + rng.integers(0, 250, n),
        "alternate_address": blank(np.full(n, "Address on file", dtype=object), 0.87),
        "country": "India",
        "kyc_status": pick(["Verified", "Pending"], n, [0.96, 0.04]),
        "customer_since": first,
    })
    df.loc[rng.random(n) < 0.004, "date_of_birth"] = np.datetime64("1900-01-01")   # bhul entry
    return df, first, age, income


# --------------------------------------------------- bochor bochor policy cholbe
def simulate(customers, first, age, income, agents, a_risk, garages, g_risk):
    n = N_CUSTOMERS
    make = pick(["Maruti", "Hyundai", "Tata", "Mahindra", "Honda", "Toyota", "Kia", "BMW"], n,
                [0.38, 0.19, 0.13, 0.09, 0.08, 0.07, 0.04, 0.02])
    base_price = pd.Series(make).map({"Maruti": 7, "Hyundai": 9, "Tata": 9, "Mahindra": 13, "Honda": 11,
                                      "Toyota": 16, "Kia": 13, "BMW": 55}).to_numpy() * 1e5
    veh = pd.DataFrame({
        "vehicle_id": codes("VH", range(n)), "vehicle_make": make,
        "vehicle_model": [f"{m}-{k}" for m, k in zip(make, rng.integers(1, 40, n))],
        "fuel_type": pick(["Petrol", "Diesel", "CNG", "Electric"], n, [0.6, 0.27, 0.1, 0.03]),
        "engine_cc": rng.choice([998, 1197, 1497, 1995], n, p=[0.25, 0.4, 0.28, 0.07]),
    })
    late = first >= np.datetime64("2025-03-01")               # DATA DRIFT: electric gari bare
    veh.loc[late & (rng.random(n) < 0.40), "fuel_type"] = "Electric"
    veh_age0 = rng.integers(0, 10, n)
    price = base_price * np.exp(rng.normal(0, 0.2, n))
    agent = rng.integers(0, N_AGENTS, n)
    channel = pick(["Agent", "Bank", "Online", "Dealer"], n, [0.52, 0.16, 0.14, 0.18])
    channel[late & (rng.random(n) < 0.75)] = "AggregatorApp"  # DATA DRIFT: notun channel

    who, start = np.arange(n), first.copy()
    ncb, prev_no, prev_prem = np.zeros(n), np.full(n, None, dtype=object), np.full(n, np.nan)
    claims12 = np.zeros(n)
    out = {k: [] for k in ("policies", "claims", "payments", "interactions")}
    made, term = 0, 1
    while len(who):
        m = len(who)
        pno = codes("PL", range(made, made + m), 7); made += m
        vage = veh_age0[who] + term - 1
        idv = (price[who] * 0.88 ** vage).clip(80_000).round(-3)
        hike = rng.normal(1.06, 0.09, m).clip(0.85, 1.45)
        prem = np.where(np.isnan(prev_prem[who]), idv * 0.031 * np.exp(rng.normal(0, 0.12, m)), prev_prem[who] * hike)
        prem = prem.clip(2500).round()
        end = start + days(364)
        mode = pick(["Annual", "Half-yearly", "Quarterly"], m, [0.62, 0.2, 0.18])

        # ---- claim
        k = rng.poisson(0.30 * np.exp(0.35 * (claims12[who] > 0)) + 0.012 * a_risk[agent[who]] * (channel[who] == "Agent"))
        idx = np.repeat(np.arange(m), k)
        c = len(idx)
        early = rng.random(c) < 0.06
        gap = np.where(early, rng.integers(1, 30, c), rng.integers(1, 364, c))
        c_date = start[idx] + days(gap)
        delay = rng.exponential(3.5, c).astype(int).clip(0, 60)
        ctype = pick(["Own damage", "Third party", "Theft"], c, [0.82, 0.12, 0.06])
        sev = pick(["Minor", "Moderate", "Severe"], c, [0.6, 0.3, 0.1])
        ratio = pd.Series(sev).map({"Minor": 0.04, "Moderate": 0.14, "Severe": 0.42}).to_numpy() * np.exp(rng.normal(0, 0.5, c))
        ratio = np.where(ctype == "Theft", rng.uniform(0.75, 1.0, c), ratio).clip(0.005, 1.0)
        garage = rng.integers(0, N_GARAGES, c)
        hour = np.where(rng.random(c) < 0.2, rng.integers(0, 6, c), rng.integers(6, 24, c))
        fir = (rng.random(c) < np.where(ctype == "Theft", 0.9, np.where(sev == "Severe", 0.6, 0.12))).astype(int)
        photos = rng.poisson(5, c)
        w, prior = who[idx], claims12[who][idx]
        is_agent = channel[w] == "Agent"
        night, big = hour < 6, ratio > 0.35

        old = (-7.0 + 2.2 * (gap < 30) + 0.9 * (gap < 75) + 2.6 * ratio + 1.15 * g_risk[garage]
               + 0.8 * a_risk[agent[w]] * is_agent + 0.75 * prior.clip(0, 3) + 0.9 * night + 0.05 * delay
               + 1.4 * (big & (fir == 0)) + 1.3 * (night & big) - 0.10 * photos)
        new = (-5.9 + 1.0 * g_risk[garage] + 0.5 * prior.clip(0, 3) + 1.9 * np.isin(channel[w], ["Online", "AggregatorApp"])
               + 1.5 * ((ratio > 0.02) & (ratio < 0.08)) + 1.1 * (delay == 0) + 0.8 * (photos <= 3))
        # CONCEPT DRIFT: Jul 2025 theke choto online claim-e notun dhoroner fraud
        fraud = rng.random(c) < sigmoid(np.where(c_date >= np.datetime64("2025-07-01"), new, old))
        ratio = np.where(fraud, ratio * rng.uniform(1.0, 1.25, c), ratio).clip(0.005, 1.0)
        amount = (ratio * idv[idx]).round(-1).clip(1500)
        reported = c_date + days(delay)
        looked = fraud | (rng.random(c) < 0.09)               # kon claim investigate hoyeche
        opened = reported + days(rng.integers(2, 12, c))
        closed = np.where(looked, opened + days(rng.integers(14, 70, c)), reported + days(rng.integers(5, 40, c)))
        bad = fraud | (rng.random(c) < 0.05)
        out["claims"].append(pd.DataFrame({
            "policy_no": pno[idx], "accident_date": c_date, "accident_hour": hour, "reported_date": reported,
            "claim_type": ctype, "damage_severity": sev, "claim_amount": amount,
            "claim_amount_with_gst": (amount * 1.18).round(2), "garage_id": garages["garage_id"].to_numpy()[garage],
            "accident_city": messy_city(pick(CITIES, c, CITY_P)), "fir_filed": fir, "photos_uploaded": photos,
            "injury_count": rng.poisson(0.08, c), "driver_age": (age[w] + rng.integers(-12, 12, c)).clip(18, 85),
            "driver_licence_years": blank(rng.integers(0, 35, c), 0.22),
            "road_type": blank(pick(["City", "Highway", "Rural"], c, [0.6, 0.28, 0.12]), 0.09),
            "weather": pick(["Clear", "Rain", "Fog"], c, [0.75, 0.2, 0.05]),
            "towing_used": (rng.random(c) < 0.25).astype(int), "claim_currency": "INR",
            "claim_status": np.where(bad, "REJECTED", "SETTLED"),
            "approved_amount": np.where(bad, 0, amount * rng.uniform(0.75, 1, c)).round(),
            "rejection_reason": np.where(fraud, "Misrepresentation", np.where(bad, "Policy condition", None)),
            "_closed": closed, "_looked": looked, "_opened": opened, "_fraud": fraud}))
        rejected = np.bincount(idx[bad], minlength=m)

        # ---- payment
        parts = pd.Series(mode).map({"Annual": 1, "Half-yearly": 2, "Quarterly": 4}).to_numpy()
        pi = np.repeat(np.arange(m), parts)
        inst = np.arange(len(pi)) - np.repeat(np.cumsum(parts) - parts, parts)
        careless = rng.beta(1, 9, m)
        dly = np.where(rng.random(len(pi)) < careless[pi] * 2.5, rng.integers(1, 45, len(pi)), 0)
        bounce = rng.random(len(pi)) < careless[pi] * 0.5
        due = start[pi] + days(inst * (364 // parts[pi]))
        out["payments"].append(pd.DataFrame({
            "policy_no": pno[pi], "installment_no": inst + 1, "due_date": due, "paid_date": due + days(dly),
            "amount": (prem[pi] / parts[pi]).round(2), "payment_mode": pick(["UPI", "Card", "NetBanking", "Cheque"], len(pi), [0.5, 0.2, 0.2, 0.1]),
            "bounced": bounce.astype(int), "days_late": dly}))
        late_days, bounces = np.bincount(pi, dly, m), np.bincount(pi, bounce, m)

        # ---- call / complaint
        ni = rng.poisson(0.9 + 1.2 * rejected.clip(0, 2))
        ii = np.repeat(np.arange(m), ni)
        kind = pick(["Query", "Complaint", "Renewal info", "Claim follow-up"], len(ii), [0.5, 0.16, 0.14, 0.2])
        out["interactions"].append(pd.DataFrame({
            "customer_id": customers["customer_id"].to_numpy()[who[ii]], "policy_no": pno[ii],
            "contact_date": start[ii] + days(rng.integers(0, 364, len(ii))), "contact_channel": pick(["Phone", "Email", "App", "Branch"], len(ii), [0.5, 0.2, 0.22, 0.08]),
            "contact_reason": kind, "duration_min": blank(rng.exponential(6, len(ii)).round(1), 0.1),
            "satisfaction_score": blank(rng.integers(1, 6, len(ii)), 0.55)}))
        complaints = np.bincount(ii, kind == "Complaint", m)

        # ---- renew korbe kina
        up = np.where(np.isnan(prev_prem[who]), 0, hike - 1.06)
        logit = (1.15 + 0.28 * min(term, 4) + 0.012 * ncb[who] - 5.5 * up - 0.030 * late_days - 0.8 * bounces
                 - 0.75 * complaints - 1.4 * rejected - 0.07 * vage - 0.5 * np.isin(channel[who], ["Online", "AggregatorApp"])
                 + 0.35 * (channel[who] == "Bank"))
        renewed = rng.random(m) < sigmoid(logit)
        out["policies"].append(pd.DataFrame({
            "policy_no": pno, "customer_id": customers["customer_id"].to_numpy()[who], "previous_policy_no": prev_no[who],
            "agent_id": np.where(channel[who] == "Agent", agents["agent_id"].to_numpy()[agent[who]], None),
            "sales_channel": channel[who], "start_date": start, "end_date": end, "policy_term_no": term,
            "product_line": "Motor", **{col: veh[col].to_numpy()[who] for col in veh}, "vehicle_age": vage,
            "idv": blank(idv, 0.02), "sum_insured": idv, "annual_premium": prem, "premium_with_tax": (prem * 1.18).round(2),
            "ncb_percent": ncb[who], "payment_frequency": mode,
            "addon_zero_dep": (rng.random(m) < 0.35).astype(int), "addon_engine_cover": (rng.random(m) < 0.2).astype(int),
            "addon_roadside": (rng.random(m) < 0.45).astype(int), "voluntary_deductible": rng.choice([0, 2500, 5000], m, p=[0.75, 0.15, 0.1]),
            "nominee_declared": (rng.random(m) < 0.9).astype(int), "_renewed": renewed}))

        claims12[who] = k
        ncb[who] = np.where(k > 0, 0, np.minimum(ncb[who] + 10, 50))
        prev_no[who], prev_prem[who] = pno, prem
        keep = renewed & (end + days(1) < END)
        who, start, term = who[keep], end[keep] + days(1), term + 1
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


# --------------------------------------------------------------- file-e lekha
def claims_as_on(df, as_on, closed_known):
    """Oi tarikh porjonto je tottho jana chilo. Notun claim-er result faka thake."""
    df = df.copy()
    pending = df["_closed"] >= as_on if closed_known else pd.Series(True, index=df.index)
    df["settlement_date"] = df["_closed"].where(~pending)
    df.loc[pending, "claim_status"] = "OPEN"
    df.loc[pending, ["approved_amount", "rejection_reason"]] = None
    for col in ("accident_date", "reported_date", "settlement_date"):   # claim system-er date format alada
        df[col] = df[col].dt.strftime("%d/%m/%Y")
    return df.drop(columns=[c for c in df if c.startswith("_")])


def main():
    agents, a_risk = make_agents()
    garages, g_risk = make_garages()
    customers, first, age, income = make_customers()
    t = simulate(customers, first, age, income, agents, a_risk, garages, g_risk)

    claims = t["claims"]
    claims = claims[claims["reported_date"] < END].sort_values("reported_date", kind="stable").reset_index(drop=True)
    claims.insert(0, "claim_id", codes("CL", range(len(claims)), 7))
    bad = rng.random(len(claims)) < 0.003
    claims.loc[bad, "claim_amount"] *= -1                      # bhul entry
    inv = claims[claims["_looked"]]
    inv = pd.DataFrame({
        "claim_id": inv["claim_id"], "investigation_open_date": inv["_opened"], "investigation_close_date": inv["_closed"],
        "investigator_id": codes("IN", rng.integers(0, 60, len(inv)), 3),
        "investigation_status": np.where(inv["_fraud"], "FRAUD_CONFIRMED", "CLEARED"),
        "investigator_remarks": np.where(inv["_fraud"], "Evidence of misrepresentation", "No issue found")})
    pol = t["policies"]

    def save(df, folder, name):
        folder.mkdir(parents=True, exist_ok=True)
        df.to_csv(folder / f"{name}.csv", index=False)

    def window(df, col, lo, hi):
        return df[(df[col] >= lo) & (df[col] < hi)]

    months = np.arange("2025-01", "2026-01", dtype="datetime64[M]")
    spans = [(OUT / "history", START - days(1), CUT, True)] + [
        (OUT / "incoming" / str(mm), mm.astype("datetime64[D]"), (mm + np.timedelta64(1, "M")).astype("datetime64[D]"), False) for mm in months]
    for folder, lo, hi, is_history in spans:
        p = window(pol, "start_date", lo, hi).copy()
        ended = p["end_date"] < hi
        p["policy_status"] = np.where(~ended, "ACTIVE", np.where(p["_renewed"], "RENEWED", "LAPSED"))
        c = claims_as_on(window(claims, "reported_date", lo, hi), hi, is_history)
        c = pd.concat([c, c.sample(frac=0.005, random_state=SEED)])   # duplicate row
        save(window(customers, "customer_since", lo, hi), folder, "customers")
        save(p.drop(columns="_renewed"), folder, "policies")
        save(c, folder, "claims")
        save(window(inv, "investigation_close_date", lo, hi), folder, "investigations")
        save(window(t["payments"], "due_date", lo, hi), folder, "payments")
        save(window(t["interactions"], "contact_date", lo, hi), folder, "interactions")
        if is_history:
            save(agents, folder, "agents")
            save(garages, folder, "garages")

    print(f"{'table':<16}{'row':>10}{'column':>8}")
    for f in sorted((OUT / "history").glob("*.csv")):
        d = pd.read_csv(f, low_memory=False)
        print(f"{f.stem:<16}{len(d):>10,}{d.shape[1]:>8}")
    print(f"\nhistory  : {OUT / 'history'}\nincoming : {len(months)} mash, 2025-01 theke 2025-12")


if __name__ == "__main__":
    main()
