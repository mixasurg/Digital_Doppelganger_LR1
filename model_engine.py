import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass
# Одна купленная партия с поступлением выручки в заданный месяц.
class Batch:
    revenue_month: int
    revenue: float


ROUNDING_MODE_TITLES = {
    "ceil": "вверх (по умолчанию)",
    "round": "до ближайшего",
    "floor": "вниз",
}


def _m2_to_int_months(m2: float, rounding: str) -> int:
    if rounding == "ceil":
        return int(math.ceil(m2))
    if rounding == "floor":
        return int(math.floor(m2))
    return int(round(m2))


def _rounding_mode_title(mode: str) -> str:
    return ROUNDING_MODE_TITLES.get(mode, mode)


def _prepare_scenario(
    label: str,
    params: Dict[str, float],
    duty_rate: float,
    m2_rounding: str,
    warnings: List[str],
) -> Dict[str, float]:
    # Нормализуем входные параметры и считаем значения, которые нужны каждый месяц.
    m2_int = _m2_to_int_months(float(params["M2"]), m2_rounding)
    if abs(float(params["M2"]) - m2_int) > 1e-9:
        warnings.append(
            f"{label}: M2 = {params['M2']} мес. округлено до {m2_int} "
            f"(режим: {_rounding_mode_title(m2_rounding)})."
        )

    units = float(params["O"]) * 1000.0
    batch_cost = units * float(params["C1"]) * (1.0 + duty_rate)
    batch_revenue = units * float(params["C2"])

    return {
        "K_limit": float(params["K"]) * 1000.0,
        "C1": float(params["C1"]),
        "C2": float(params["C2"]),
        "P": float(params["P"]),
        "O": float(params["O"]),
        "M1": int(params["M1"]),
        "M2": float(params["M2"]),
        "M2_int": float(m2_int),
        "batch_cost": float(batch_cost),
        "batch_revenue": float(batch_revenue),
        "monthly_rate": float(float(params["P"]) / 100.0 / 12.0),
    }


def _simulate_core(
    plan_params: Dict[str, float],
    fact_params: Dict[str, float],
    sim_params: Dict[str, float],
    change_month: int,
    fact_mode: bool,
) -> Tuple[pd.DataFrame, Dict[str, float], List[str]]:
    warnings: List[str] = []
    duty_rate = float(sim_params["duty_rate"])
    months = int(sim_params["months"])
    m2_rounding = str(sim_params["m2_rounding"])
    cash_buffer = float(sim_params["cash_buffer"])
    repay_share = float(sim_params["repay_share"])
    max_orders_per_month = int(sim_params["max_orders_per_month"])

    prepared_plan = _prepare_scenario("План", plan_params, duty_rate, m2_rounding, warnings)
    prepared_fact = _prepare_scenario("Факт", fact_params, duty_rate, m2_rounding, warnings)

    cash = 0.0
    debt = 0.0
    active: List[Batch] = []
    current_k_limit = prepared_plan["K_limit"]

    def scenario_for_month(month: int) -> Dict[str, float]:
        # В режиме факта с месяца `change_month` переходим на фактические параметры.
        if fact_mode and month >= change_month:
            return prepared_fact
        return prepared_plan

    def available_credit() -> float:
        return max(0.0, current_k_limit - debt)

    def borrow(amount: float) -> float:
        nonlocal cash, debt
        if amount <= 0:
            return 0.0
        if debt + amount > current_k_limit + 1e-9:
            return -1.0
        debt += amount
        cash += amount
        return amount

    def try_buy_batch(t: int, scenario: Dict[str, float]) -> bool:
        nonlocal cash, debt, active
        batch_cost = scenario["batch_cost"]

        need = batch_cost - cash
        if need > 0 and need > available_credit() + 1e-9:
            return False

        # Проверяем буфер с учетом того, что недостающую сумму можно добрать кредитом.
        expected_cash_after_purchase = cash - batch_cost + max(0.0, need)
        if expected_cash_after_purchase < cash_buffer - 1e-9:
            return False

        if need > 0:
            got = borrow(need)
            if got < 0:
                return False

        cash -= batch_cost
        revenue_month = t + int(scenario["M1"]) + int(scenario["M2_int"])
        active.append(Batch(revenue_month=revenue_month, revenue=scenario["batch_revenue"]))
        return True

    rows = []
    peak_debt = 0.0
    min_cash = float("inf")
    bankrupt_month: Optional[int] = None
    bought_first = False

    # Порядок расчёта за месяц: поступления -> проценты -> обязательный платёж -> закупки -> досрочное погашение.
    for t in range(1, months + 1):
        events = []
        scenario = scenario_for_month(t)
        current_k_limit = float(scenario["K_limit"])
        r_m = float(scenario["monthly_rate"])

        if fact_mode and t == change_month:
            events.append("С 4-го месяца применяются фактические условия.")

        inflow = 0.0
        remaining = []
        for b in active:
            if b.revenue_month == t:
                inflow += b.revenue
            else:
                remaining.append(b)
        active = remaining
        if inflow > 0:
            cash += inflow
            events.append(f"Поступление: +{inflow:,.0f}")

        interest = debt * r_m
        debt += interest
        if interest > 0:
            events.append(f"Проценты: +{interest:,.0f}")

        min_payment = interest
        if min_payment > 0:
            if cash + 1e-9 < min_payment:
                need = min_payment - cash
                got = borrow(need)
                if got < 0:
                    bankrupt_month = t
                else:
                    events.append(f"Добор на платёж: +{got:,.0f}")
            if bankrupt_month is None:
                cash -= min_payment
                debt -= min_payment
                events.append(f"Мин. платёж: -{min_payment:,.0f}")

        if t == 1 and not bought_first and bankrupt_month is None:
            need = scenario["batch_cost"] - cash
            if need > 0:
                got = borrow(need)
                if got < 0:
                    bankrupt_month = t
                else:
                    events.append(f"Кредит на 1-ю закупку: +{got:,.0f}")
            if bankrupt_month is None:
                cash -= scenario["batch_cost"]
                revenue_month = t + int(scenario["M1"]) + int(scenario["M2_int"])
                active.append(Batch(revenue_month=revenue_month, revenue=scenario["batch_revenue"]))
                bought_first = True
                events.append(
                    f"Закупка: -{scenario['batch_cost']:,.0f} "
                    f"(выручка в мес. {revenue_month})"
                )

        if bankrupt_month is None and bought_first:
            bought = 0
            while bought < max_orders_per_month:
                ok = try_buy_batch(t, scenario)
                if not ok:
                    break
                bought += 1
                events.append(
                    f"Закупка: -{scenario['batch_cost']:,.0f} "
                    f"(выручка в мес. {t + int(scenario['M1']) + int(scenario['M2_int'])})"
                )
            if bought > 0:
                events.append(f"Закупок: {bought}")

        extra_payment = 0.0
        if bankrupt_month is None and debt > 0:
            surplus = max(0.0, cash - cash_buffer)
            extra_payment = min(debt, surplus * repay_share)
            if extra_payment > 0:
                cash -= extra_payment
                debt -= extra_payment
                events.append(f"Досрочно: -{extra_payment:,.0f}")

        peak_debt = max(peak_debt, debt)
        min_cash = min(min_cash, cash)

        rows.append(
            dict(
                month=t,
                mode="Факт" if (fact_mode and t >= change_month) else "План",
                cash=cash,
                debt=debt,
                net_worth=cash - debt,
                inflow=inflow,
                interest=interest,
                min_payment=min_payment,
                extra_payment=extra_payment,
                active_batches=len(active),
                events="; ".join(events) if events else "",
            )
        )

        if bankrupt_month is not None:
            break

    df = pd.DataFrame(rows)

    payback_month = None
    if not df.empty:
        # Окупаемость: первый месяц, после которого долг больше не становится существенным.
        debt_series = df["debt"].to_list()
        for i in range(len(debt_series)):
            if debt_series[i] <= 1.0 and max(debt_series[i:]) <= 1.0:
                payback_month = int(df.iloc[i]["month"])
                break

    summary = {
        "peak_debt": float(peak_debt),
        "min_cash": float(min_cash if min_cash != float("inf") else 0.0),
        "payback_month": float(payback_month) if payback_month is not None else float("nan"),
        "bankrupt_month": float(bankrupt_month) if bankrupt_month is not None else float("nan"),
        "plan_batch_cost": float(prepared_plan["batch_cost"]),
        "plan_batch_revenue": float(prepared_plan["batch_revenue"]),
        "fact_batch_cost": float(prepared_fact["batch_cost"]),
        "fact_batch_revenue": float(prepared_fact["batch_revenue"]),
    }
    return df, summary, warnings


def simulate_plan(
    plan_params: Dict[str, float],
    sim_params: Dict[str, float],
) -> Tuple[pd.DataFrame, Dict[str, float], List[str]]:
    return _simulate_core(
        plan_params=plan_params,
        fact_params=dict(plan_params),
        sim_params=sim_params,
        change_month=int(sim_params.get("months", 120)) + 1,
        fact_mode=False,
    )


def simulate_fact(
    plan_params: Dict[str, float],
    fact_params: Dict[str, float],
    sim_params: Dict[str, float],
    change_month: int = 4,
) -> Tuple[pd.DataFrame, Dict[str, float], List[str]]:
    return _simulate_core(
        plan_params=plan_params,
        fact_params=fact_params,
        sim_params=sim_params,
        change_month=change_month,
        fact_mode=True,
    )
