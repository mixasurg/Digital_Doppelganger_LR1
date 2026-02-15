import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from model_engine import simulate_fact, simulate_plan
from recommendation_engine import (
    run_quick_recommendations,
    run_stabilization_recommendations,
)


DEFAULT_PARAMS: Dict[str, float] = dict(K=7000, C1=170, P=13, O=12, M1=2, C2=260, M2=2)
DEFAULT_FACT_PARAMS: Dict[str, float] = dict(K=7000, C1=170, P=13, O=12, M1=2, C2=220, M2=3)
DEFAULT_M2_PROBABILITIES: Dict[int, float] = {0: 0.5, 1: 0.2, 2: 0.2, 3: 0.1}
TAB2_STATE_KEY = "tab2_results"
TAB3_STATE_KEY = "tab3_results"
ROUNDING_MODE_TITLES = {
    "ceil": "вверх",
    "round": "до ближайшего",
    "floor": "вниз",
}


@dataclass
# Одна закупка со случайной задержкой оплаты, фиксируемой в момент заказа.
class StochasticBatch:
    revenue_month: int
    revenue: float
    delta_m2: int
    effective_m2: float
    effective_m2_int: int
    order_month: int


def _make_sim_params(
    duty_rate: float,
    months: int,
    m2_rounding: str,
    cash_buffer: float,
    repay_share: float,
    max_orders_per_month: int,
) -> Dict[str, float]:
    return dict(
        duty_rate=float(duty_rate),
        months=int(months),
        m2_rounding=str(m2_rounding),
        cash_buffer=float(cash_buffer),
        repay_share=float(repay_share),
        max_orders_per_month=int(max_orders_per_month),
    )


def _m2_to_int_months(m2: float, rounding: str) -> int:
    if rounding == "ceil":
        return int(math.ceil(m2))
    if rounding == "floor":
        return int(math.floor(m2))
    return int(round(m2))


def _normalize_m2_probabilities(probabilities: Dict[int, float]) -> Dict[int, float]:
    # Отсекаем отрицательные значения и всегда возвращаем корректное распределение.
    cleaned = {k: max(0.0, float(probabilities.get(k, 0.0))) for k in [0, 1, 2, 3]}
    total = sum(cleaned.values())
    if total <= 0:
        return dict(DEFAULT_M2_PROBABILITIES)
    return {k: cleaned[k] / total for k in [0, 1, 2, 3]}


def _sample_delta_m2(rng: random.Random, probabilities: Dict[int, float]) -> int:
    # Ручная выборка из дискретного распределения сдвигов +0..+3 месяца.
    x = rng.random()
    acc = 0.0
    for delta in [0, 1, 2, 3]:
        acc += probabilities.get(delta, 0.0)
        if x <= acc + 1e-12:
            return delta
    return 3


def _compute_payback_month(month_values: List[int], debt_values: List[float]) -> float:
    if not month_values:
        return float("nan")
    n = len(debt_values)
    suffix_max = [0.0] * n
    cur = -1e18
    for i in range(n - 1, -1, -1):
        cur = max(cur, debt_values[i])
        suffix_max[i] = cur
    # Первый месяц, после которого долг близок к нулю и больше не растёт.
    for i, d in enumerate(debt_values):
        if d <= 1.0 and suffix_max[i] <= 1.0:
            return float(month_values[i])
    return float("nan")


def simulate_plan_stochastic(
    plan_params: Dict[str, float],
    sim_params: Dict[str, float],
    *,
    random_m2_enabled: bool = True,
    m2_probabilities: Optional[Dict[int, float]] = None,
    run_seed: Optional[int] = None,
    collect_monthly: bool = True,
    collect_events: bool = True,
    capture_batch_details: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float], List[str], Optional[pd.DataFrame]]:
    # Один полный прогон помесячной модели с опциональной случайной задержкой в M2.
    warnings: List[str] = []
    rng = random.Random(run_seed)

    duty_rate = float(sim_params["duty_rate"])
    months = int(sim_params["months"])
    m2_rounding = str(sim_params["m2_rounding"])
    cash_buffer = float(sim_params["cash_buffer"])
    repay_share = float(sim_params["repay_share"])
    max_orders_per_month = int(sim_params["max_orders_per_month"])

    k_limit = float(plan_params["K"]) * 1000.0
    m1 = int(plan_params["M1"])
    base_m2 = float(plan_params["M2"])
    monthly_rate = float(plan_params["P"]) / 100.0 / 12.0
    units = float(plan_params["O"]) * 1000.0
    batch_cost = units * float(plan_params["C1"]) * (1.0 + duty_rate)
    batch_revenue = units * float(plan_params["C2"])

    probs = _normalize_m2_probabilities(m2_probabilities or DEFAULT_M2_PROBABILITIES)
    if abs(base_m2 - _m2_to_int_months(base_m2, m2_rounding)) > 1e-9:
        warnings.append(
            f"Базовый M2={base_m2} округляется по правилу '{m2_rounding}' после добавления случайной составляющей."
        )

    cash = 0.0
    debt = 0.0
    active: List[StochasticBatch] = []
    rows: List[Dict[str, float]] = []
    debt_values: List[float] = []
    month_values: List[int] = []

    peak_debt = 0.0
    min_cash = float("inf")
    bankrupt_month: Optional[int] = None
    bought_first = False

    delta_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    batch_details: List[Dict[str, float]] = []
    next_batch_id = 1

    def available_credit() -> float:
        return max(0.0, k_limit - debt)

    def borrow(amount: float) -> float:
        nonlocal cash, debt
        if amount <= 0:
            return 0.0
        if debt + amount > k_limit + 1e-9:
            return -1.0
        debt += amount
        cash += amount
        return amount

    def add_batch(order_month: int) -> StochasticBatch:
        nonlocal next_batch_id
        # Сдвиг M2 выбирается отдельно для каждой партии и дальше не меняется.
        delta = _sample_delta_m2(rng, probs) if random_m2_enabled else 0
        effective_m2 = base_m2 + float(delta)
        effective_m2_int = _m2_to_int_months(effective_m2, m2_rounding)
        revenue_month = order_month + m1 + effective_m2_int
        batch = StochasticBatch(
            revenue_month=revenue_month,
            revenue=batch_revenue,
            delta_m2=delta,
            effective_m2=effective_m2,
            effective_m2_int=effective_m2_int,
            order_month=order_month,
        )
        delta_counts[delta] = delta_counts.get(delta, 0) + 1
        if capture_batch_details:
            batch_details.append(
                dict(
                    batch_id=next_batch_id,
                    order_month=order_month,
                    delta_m2=delta,
                    base_m2=base_m2,
                    effective_m2=effective_m2,
                    effective_m2_int=effective_m2_int,
                    revenue_month=revenue_month,
                    revenue=batch_revenue,
                )
            )
        next_batch_id += 1
        return batch

    def try_buy_batch(t: int) -> Tuple[bool, Optional[StochasticBatch]]:
        nonlocal cash
        need = batch_cost - cash
        if need > 0 and need > available_credit() + 1e-9:
            return False, None

        expected_cash_after_purchase = cash - batch_cost + max(0.0, need)
        if expected_cash_after_purchase < cash_buffer - 1e-9:
            return False, None

        if need > 0:
            got = borrow(need)
            if got < 0:
                return False, None

        cash -= batch_cost
        batch = add_batch(t)
        active.append(batch)
        return True, batch

    # Порядок расчёта за месяц: поступления -> проценты -> обязательный платёж -> закупки -> досрочное погашение.
    for t in range(1, months + 1):
        events: List[str] = []
        inflow = 0.0
        remaining: List[StochasticBatch] = []
        for b in active:
            if b.revenue_month == t:
                inflow += b.revenue
            else:
                remaining.append(b)
        active = remaining
        if inflow > 0:
            cash += inflow
            if collect_events:
                events.append(f"Поступление: +{inflow:,.0f}")

        interest = debt * monthly_rate
        debt += interest
        if interest > 0 and collect_events:
            events.append(f"Проценты: +{interest:,.0f}")

        min_payment = interest
        if min_payment > 0:
            if cash + 1e-9 < min_payment:
                need = min_payment - cash
                got = borrow(need)
                if got < 0:
                    bankrupt_month = t
                elif collect_events:
                    events.append(f"Добор на платёж: +{got:,.0f}")
            if bankrupt_month is None:
                cash -= min_payment
                debt -= min_payment
                if collect_events:
                    events.append(f"Мин. платёж: -{min_payment:,.0f}")

        if t == 1 and not bought_first and bankrupt_month is None:
            need = batch_cost - cash
            if need > 0:
                got = borrow(need)
                if got < 0:
                    bankrupt_month = t
                elif collect_events:
                    events.append(f"Кредит на 1-ю закупку: +{got:,.0f}")
            if bankrupt_month is None:
                cash -= batch_cost
                batch = add_batch(t)
                active.append(batch)
                bought_first = True
                if collect_events:
                    events.append(
                        f"Закупка: -{batch_cost:,.0f} (M2+Δ={batch.effective_m2:.1f}, выручка в мес. {batch.revenue_month})"
                    )

        if bankrupt_month is None and bought_first:
            bought = 0
            while bought < max_orders_per_month:
                ok, batch = try_buy_batch(t)
                if not ok:
                    break
                bought += 1
                if collect_events and batch is not None:
                    events.append(
                        f"Закупка: -{batch_cost:,.0f} (M2+Δ={batch.effective_m2:.1f}, выручка в мес. {batch.revenue_month})"
                    )
            if collect_events and bought > 0:
                events.append(f"Закупок: {bought}")

        extra_payment = 0.0
        if bankrupt_month is None and debt > 0:
            surplus = max(0.0, cash - cash_buffer)
            extra_payment = min(debt, surplus * repay_share)
            if extra_payment > 0:
                cash -= extra_payment
                debt -= extra_payment
                if collect_events:
                    events.append(f"Досрочно: -{extra_payment:,.0f}")

        peak_debt = max(peak_debt, debt)
        min_cash = min(min_cash, cash)
        debt_values.append(debt)
        month_values.append(t)

        if collect_monthly:
            rows.append(
                dict(
                    month=t,
                    mode="План (случайный M2)" if random_m2_enabled else "План",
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

    payback_month = _compute_payback_month(month_values, debt_values)
    summary: Dict[str, float] = {
        "peak_debt": float(peak_debt),
        "min_cash": float(min_cash if min_cash != float("inf") else 0.0),
        "payback_month": float(payback_month),
        "bankrupt_month": float(bankrupt_month) if bankrupt_month is not None else float("nan"),
        "plan_batch_cost": float(batch_cost),
        "plan_batch_revenue": float(batch_revenue),
        "fact_batch_cost": float(batch_cost),
        "fact_batch_revenue": float(batch_revenue),
        "total_batches": float(sum(delta_counts.values())),
        "delta_0_count": float(delta_counts[0]),
        "delta_1_count": float(delta_counts[1]),
        "delta_2_count": float(delta_counts[2]),
        "delta_3_count": float(delta_counts[3]),
    }
    df = pd.DataFrame(rows) if collect_monthly else pd.DataFrame()
    details_df = pd.DataFrame(batch_details) if capture_batch_details else None
    return df, summary, warnings, details_df


def _series_quantile(values: pd.Series, q: float) -> float:
    if values.empty:
        return float("nan")
    return float(values.quantile(q))


def run_monte_carlo(
    plan_params: Dict[str, float],
    sim_params: Dict[str, float],
    *,
    n_runs: int,
    random_m2_enabled: bool,
    m2_probabilities: Dict[int, float],
    fix_seed: bool,
    seed_value: int,
) -> Tuple[pd.DataFrame, Dict[str, float], List[int]]:
    rows: List[Dict[str, float]] = []
    run_seeds: List[int] = []
    # Фиксированный seed делает повторные запуски воспроизводимыми.
    master_rng = random.Random(seed_value) if fix_seed else random.Random()

    for run_id in range(1, n_runs + 1):
        # Для каждого прогона берём свой seed, чтобы траектории не зависели друг от друга.
        run_seed = master_rng.randrange(0, 2_147_483_647)
        run_seeds.append(run_seed)
        _, summary, _, _ = simulate_plan_stochastic(
            plan_params=plan_params,
            sim_params=sim_params,
            random_m2_enabled=random_m2_enabled,
            m2_probabilities=m2_probabilities,
            run_seed=run_seed,
            collect_monthly=False,
            collect_events=False,
            capture_batch_details=False,
        )
        rows.append(
            dict(
                run_id=run_id,
                payback_month=summary["payback_month"],
                peak_debt=summary["peak_debt"],
                min_cash=summary["min_cash"],
                bankrupt_month=summary["bankrupt_month"],
            )
        )

    results = pd.DataFrame(rows)
    payback_ok = results["payback_month"].dropna()
    peak = results["peak_debt"].dropna()
    min_cash = results["min_cash"].dropna()
    bankrupt_mask = results["bankrupt_month"].notna()

    summary = {
        "runs": float(len(results)),
        "prob_bankrupt": float(bankrupt_mask.mean()) if len(results) else 0.0,
        "payback_mean": float(payback_ok.mean()) if not payback_ok.empty else float("nan"),
        "payback_median": float(payback_ok.median()) if not payback_ok.empty else float("nan"),
        "payback_p10": _series_quantile(payback_ok, 0.10),
        "payback_p50": _series_quantile(payback_ok, 0.50),
        "payback_p90": _series_quantile(payback_ok, 0.90),
        "peak_mean": float(peak.mean()) if not peak.empty else float("nan"),
        "peak_median": float(peak.median()) if not peak.empty else float("nan"),
        "peak_p90": _series_quantile(peak, 0.90),
        "peak_p95": _series_quantile(peak, 0.95),
        "min_cash_mean": float(min_cash.mean()) if not min_cash.empty else float("nan"),
        "min_cash_p10": _series_quantile(min_cash, 0.10),
    }
    return results, summary, run_seeds


def run_risk_recommendations(
    plan_params: Dict[str, float],
    sim_params: Dict[str, float],
    *,
    random_m2_enabled: bool,
    m2_probabilities: Dict[int, float],
    fix_seed: bool,
    seed_value: int,
    n_runs: int = 200,
) -> pd.DataFrame:
    # Сравниваем небольшой набор мер снижения риска по метрикам Монте-Карло.
    variants: List[Tuple[str, Dict[str, float], Dict[str, float]]] = [
        ("Базовый", {}, {}),
        ("Увеличить лимит K на 10%", dict(K=plan_params["K"] * 1.10), {}),
        ("Увеличить лимит K на 20%", dict(K=plan_params["K"] * 1.20), {}),
        ("Снизить макс. закупок в месяц на 1", {}, dict(max_orders_per_month=max(0, int(sim_params["max_orders_per_month"]) - 1))),
        ("Увеличить денежный резерв на 100 000 руб.", {}, dict(cash_buffer=float(sim_params["cash_buffer"]) + 100_000.0)),
    ]
    out_rows: List[Dict[str, float]] = []
    for name, plan_upd, sim_upd in variants:
        test_plan = dict(plan_params)
        test_sim = dict(sim_params)
        test_plan.update(plan_upd)
        test_sim.update(sim_upd)
        results, stats, _ = run_monte_carlo(
            plan_params=test_plan,
            sim_params=test_sim,
            n_runs=n_runs,
            random_m2_enabled=random_m2_enabled,
            m2_probabilities=m2_probabilities,
            fix_seed=fix_seed,
            seed_value=seed_value,
        )
        out_rows.append(
            dict(
                variant=name,
                prob_bankrupt=stats["prob_bankrupt"],
                p90_peak_debt=stats["peak_p90"],
                median_payback=stats["payback_median"],
                successful_payback_runs=int(results["payback_month"].notna().sum()),
            )
        )
    out = pd.DataFrame(out_rows)
    out = out.sort_values(["prob_bankrupt", "p90_peak_debt", "median_payback"], na_position="last").reset_index(drop=True)
    return out


def _render_common_outputs(
    df: pd.DataFrame,
    summary: Dict[str, float],
    warnings: list[str],
    *,
    mode_title: str,
    logic_text: str,
    show_plan_fact_batches: bool,
) -> None:
    for w in warnings:
        st.warning(w)

    with st.expander(f"Логика модели и сценария {mode_title}", expanded=False):
        st.markdown(logic_text)

    a, b, c, d = st.columns(4)
    a.metric("Пик долга", f"{summary['peak_debt']:,.0f} руб.")
    b.metric("Минимальный остаток денег", f"{summary['min_cash']:,.0f} руб.")
    if math.isnan(summary["payback_month"]):
        c.metric("Окупаемость", "не достигнута")
    else:
        c.metric("Окупаемость", f"{int(summary['payback_month'])} мес.")
    if math.isnan(summary["bankrupt_month"]):
        d.metric("Банкротство", "нет")
    else:
        d.metric("Банкротство", f"месяц {int(summary['bankrupt_month'])}")

    if show_plan_fact_batches:
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("План: стоимость партии", f"{summary['plan_batch_cost']:,.0f} руб.")
        p2.metric("Факт: стоимость партии", f"{summary['fact_batch_cost']:,.0f} руб.")
        p3.metric("План: выручка партии", f"{summary['plan_batch_revenue']:,.0f} руб.")
        p4.metric("Факт: выручка партии", f"{summary['fact_batch_revenue']:,.0f} руб.")
    else:
        p1, p2 = st.columns(2)
        p1.metric("Стоимость партии", f"{summary['plan_batch_cost']:,.0f} руб.")
        p2.metric("Выручка с партии", f"{summary['plan_batch_revenue']:,.0f} руб.")

    if not math.isnan(summary["bankrupt_month"]):
        st.error(f"Лимит кредита исчерпан: банкротство на месяце {int(summary['bankrupt_month'])}.")

    st.markdown("### Графики")
    chart = df.set_index("month")[["cash", "debt", "net_worth"]].rename(
        columns={
            "cash": "Денежные средства",
            "debt": "Долг",
            "net_worth": "Чистая позиция",
        }
    )
    st.line_chart(chart)

    st.markdown("### Помесячная таблица")
    df_show = df.copy()
    for col in ["cash", "debt", "net_worth", "inflow", "interest", "min_payment", "extra_payment"]:
        if col in df_show.columns:
            df_show[col] = df_show[col].round(2)
    df_show = df_show.rename(
        columns={
            "month": "Месяц",
            "mode": "Режим",
            "cash": "Денежные средства",
            "debt": "Долг",
            "net_worth": "Чистая позиция",
            "inflow": "Поступления",
            "interest": "Начисленные проценты",
            "min_payment": "Минимальный платёж",
            "extra_payment": "Досрочное погашение",
            "active_batches": "Активные партии",
            "events": "События",
        }
    )
    st.dataframe(df_show, use_container_width=True, height=420)

    with st.expander("Подробный журнал действий", expanded=False):
        st.caption("Подробное описание операций за каждый месяц.")
        lines = []
        for _, row in df.iterrows():
            events = str(row.get("events", "")).strip() or "-"
            lines.append(
                f"Месяц {int(row['month'])} ({row.get('mode', 'План')}): "
                f"деньги={row['cash']:,.0f}, долг={row['debt']:,.0f}, "
                f"чистая_позиция={row['net_worth']:,.0f} | {events}"
            )
        log_text = "\n".join(lines)
        st.text(log_text)
        st.download_button(
            "Скачать журнал (txt)",
            data=log_text.encode("utf-8"),
            file_name="lab_log.txt",
            mime="text/plain",
        )


def _render_stabilization_table(rec: pd.DataFrame) -> pd.DataFrame:
    st.markdown("### Рекомендации для стабилизации")
    hide_bankrupt = st.checkbox(
        "Скрыть сценарии, ведущие к банкротству",
        value=False,
        key="t2_hide_bankrupt",
    )

    rec_table = rec.copy()
    rec_table["Месяц окупаемости"] = rec_table["Месяц окупаемости"].apply(
        lambda x: "—" if pd.isna(x) else int(x)
    )
    rec_table["Месяц банкротства"] = rec_table["Месяц банкротства"].apply(
        lambda x: "—" if pd.isna(x) else int(x)
    )

    bankrupt_mask = rec["Месяц банкротства"].notna()
    rec_view = rec_table.loc[~bankrupt_mask].reset_index(drop=True) if hide_bankrupt else rec_table

    def _bankrupt_row_style(row: pd.Series) -> list[str]:
        is_bankrupt = row["Месяц банкротства"] != "—"
        style = "background-color: #fff5f5; color: #7a1f1f;" if is_bankrupt else ""
        return [style] * len(row)

    if rec_view.empty:
        st.warning("После фильтрации не осталось сценариев без банкротства.")
    else:
        st.dataframe(
            rec_view.style.apply(_bankrupt_row_style, axis=1),
            use_container_width=True,
            height=420,
        )

    bankrupt_count = int(bankrupt_mask.sum())
    if bankrupt_count > 0:
        st.warning(
            f"{bankrupt_count} сценариев из {len(rec)} ведут к банкротству. "
            "Такие варианты не стоит использовать для стабилизации."
        )

    rec_non_bankrupt = rec.loc[~bankrupt_mask].reset_index(drop=True)
    return rec_non_bankrupt if not rec_non_bankrupt.empty else rec


def _format_month_value(value: float) -> str:
    if pd.isna(value):
        return "не достигнута"
    return f"{int(value)} мес."


def _payback_distribution_df(results: pd.DataFrame) -> pd.DataFrame:
    payback_ok = results["payback_month"].dropna()
    if payback_ok.empty:
        return pd.DataFrame({"count": [len(results)]}, index=["не достигнута"])

    counts = payback_ok.astype(int).value_counts().sort_index()
    dist = counts.rename_axis("payback").reset_index(name="count")
    dist["bucket"] = dist["payback"].astype(str)
    missed = int(results["payback_month"].isna().sum())
    if missed > 0:
        dist = pd.concat(
            [
                dist[["bucket", "count"]],
                pd.DataFrame([{"bucket": "не достигнута", "count": missed}]),
            ],
            ignore_index=True,
        )
    else:
        dist = dist[["bucket", "count"]]
    return dist.set_index("bucket")


def _peak_distribution_df(results: pd.DataFrame) -> pd.DataFrame:
    peak = results["peak_debt"].dropna()
    if peak.empty:
        return pd.DataFrame(columns=["count"])
    step = 100_000.0 if float(peak.max()) <= 5_000_000 else 500_000.0
    starts = (peak // step) * step
    counts = starts.value_counts().sort_index()
    labels = [
        f"{int(s):,}..{int(s + step - 1):,}".replace(",", " ")
        for s in counts.index
    ]
    return pd.DataFrame({"count": counts.values}, index=labels)


def _render_tab3_summary(stats: Dict[str, float]) -> None:
    a, b, c, d = st.columns(4)
    a.metric("Вероятность банкротства", f"{stats['prob_bankrupt'] * 100:.1f}%")
    b.metric("Медиана окупаемости", _format_month_value(stats["payback_median"]))
    c.metric("Пик долга p90", f"{stats['peak_p90']:,.0f} руб.")
    d.metric("Мин. остаток p10", f"{stats['min_cash_p10']:,.0f} руб.")

    st.markdown(
        f"""
**Как читать p10, p50, p90:**
- p10: ниже этого значения находится 10% прогонов.
- p50: медиана (половина прогонов ниже, половина выше).
- p90: ниже этого значения находится 90% прогонов.

Для окупаемости и пика долга меньше — лучше.  
Для минимального остатка денег больше — лучше, поэтому p10 показывает «напряжённый» уровень ликвидности.

**Окупаемость (для прогонов, где достигнута):**
среднее = {stats['payback_mean']:.2f}, медиана = {stats['payback_median']:.2f},
p10 = {stats['payback_p10']:.2f}, p50 = {stats['payback_p50']:.2f}, p90 = {stats['payback_p90']:.2f}

**Пик долга:**
среднее = {stats['peak_mean']:,.0f} руб., медиана = {stats['peak_median']:,.0f} руб.,
p90 = {stats['peak_p90']:,.0f} руб., p95 = {stats['peak_p95']:,.0f} руб.

**Минимальный остаток денежных средств:**
среднее = {stats['min_cash_mean']:,.0f} руб., p10 = {stats['min_cash_p10']:,.0f} руб.
"""
    )


st.set_page_config(page_title="ЛР1 — план, факт и случайный M2", layout="wide")
st.title("Лабораторная работа 1 — помесячная финансовая модель")

tabs = st.tabs(
    [
        "1) План (без изменений)",
        "2) Факт (изменения с 4-го месяца)",
        "3) Случайная составляющая срока реализации/оплаты (M2)",
    ]
)


with tabs[0]:
    st.subheader("Вкладка 1: плановые условия")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Параметры (вариант 2 по умолчанию)")
        K = st.number_input("K (тыс. руб.)", value=float(DEFAULT_PARAMS["K"]), min_value=0.0, step=100.0, key="t1_k")
        C1 = st.number_input("C1 (руб./шт.)", value=float(DEFAULT_PARAMS["C1"]), min_value=0.0, step=1.0, key="t1_c1")
        P = st.number_input("P (% годовых)", value=float(DEFAULT_PARAMS["P"]), min_value=0.0, step=0.5, key="t1_p")
        O = st.number_input("O (тыс. шт.)", value=float(DEFAULT_PARAMS["O"]), min_value=0.0, step=0.5, key="t1_o")
        M1 = st.number_input("M1 (мес.)", value=int(DEFAULT_PARAMS["M1"]), min_value=0, step=1, key="t1_m1")
        C2 = st.number_input("C2 (руб./шт.)", value=float(DEFAULT_PARAMS["C2"]), min_value=0.0, step=1.0, key="t1_c2")
        M2 = st.number_input("M2 (мес.)", value=float(DEFAULT_PARAMS["M2"]), min_value=0.0, step=0.5, key="t1_m2")

        st.markdown("### Общие настройки")
        duty_rate = st.slider("Пошлина (доля)", min_value=0.0, max_value=1.0, value=0.30, step=0.01, key="t1_duty")
        months = st.slider("Горизонт моделирования (мес.)", min_value=12, max_value=240, value=120, step=12, key="t1_months")
        m2_rounding = st.selectbox(
            "Округление M2",
            options=[("ceil", "вверх (по умолчанию)"), ("round", "до ближайшего"), ("floor", "вниз")],
            format_func=lambda x: x[1],
            index=0,
            key="t1_rounding",
        )[0]

    with right:
        st.markdown("### Стратегия")
        cash_buffer = st.number_input(
            "Минимальный денежный резерв, руб.",
            value=0.0,
            min_value=0.0,
            step=10000.0,
            key="t1_cash_buffer",
        )
        repay_share = st.slider("Доля излишка на досрочное погашение", 0.0, 1.0, 0.70, 0.05, key="t1_repay")
        max_orders_per_month = st.slider("Макс. закупок в месяц", 0, 3, 1, 1, key="t1_max_orders")
        run_plan = st.button("Рассчитать (План)", type="primary", key="t1_run")
        do_reco = st.checkbox("Показать быстрые рекомендации", value=True, key="t1_reco")

    if run_plan:
        plan_params = dict(K=K, C1=C1, C2=C2, P=P, O=O, M1=M1, M2=M2)
        sim_params = _make_sim_params(
            duty_rate=duty_rate,
            months=months,
            m2_rounding=m2_rounding,
            cash_buffer=cash_buffer,
            repay_share=repay_share,
            max_orders_per_month=max_orders_per_month,
        )

        df, summary, warnings = simulate_plan(plan_params, sim_params)
        _render_common_outputs(
            df=df,
            summary=summary,
            warnings=warnings,
            mode_title="План",
            logic_text="""
- Месяцы моделируются по плановым условиям на всём горизонте.
- Первая закупка делается в 1-й месяц (при необходимости за счёт кредита).
- До поступлений от ритейлера можно добирать кредит на обязательные платежи.
- После поступлений выполняются повторные закупки (до лимита в месяц) при соблюдении денежного резерва.
- Часть свободного остатка направляется на досрочное погашение долга.
""",
            show_plan_fact_batches=False,
        )

        if do_reco:
            st.markdown("### Рекомендации (быстрые тесты)")
            reco = run_quick_recommendations(plan_params, sim_params)
            st.dataframe(reco, use_container_width=True)
            best = reco.iloc[0]
            if best["Сценарий"] != "Базовый":
                extra = ""
                if str(best["Что изменить"]) != "—":
                    extra = f", установить {best['Что изменить']}: {best['Новое значение']}"
                st.success(
                    f"Лучшее из быстрых изменений: **{best['Сценарий']}** -> "
                    f"окупаемость: {('не достигнута' if math.isnan(best['Месяц окупаемости']) else int(best['Месяц окупаемости']))}, "
                    f"пик долга: {best['Пик долга, руб.']:,.0f} руб.{extra}"
                )
            else:
                st.info("Базовый сценарий уже лучший в текущем наборе быстрых изменений.")


with tabs[1]:
    st.subheader("Вкладка 2: фактические условия с 4-го месяца")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Плановые условия (1–3 месяцы)")
        plan_k = st.number_input("K (тыс. руб.)", value=float(DEFAULT_PARAMS["K"]), min_value=0.0, step=100.0, key="t2_plan_k")
        plan_c1 = st.number_input("C1 (руб./шт.)", value=float(DEFAULT_PARAMS["C1"]), min_value=0.0, step=1.0, key="t2_plan_c1")
        plan_p = st.number_input("P (% годовых)", value=float(DEFAULT_PARAMS["P"]), min_value=0.0, step=0.5, key="t2_plan_p")
        plan_o = st.number_input("O (тыс. шт.)", value=float(DEFAULT_PARAMS["O"]), min_value=0.0, step=0.5, key="t2_plan_o")
        plan_m1 = st.number_input("M1 (мес.)", value=int(DEFAULT_PARAMS["M1"]), min_value=0, step=1, key="t2_plan_m1")
        plan_c2 = st.number_input("C2 (руб./шт.)", value=float(DEFAULT_PARAMS["C2"]), min_value=0.0, step=1.0, key="t2_plan_c2")
        plan_m2 = st.number_input("M2 (мес.)", value=float(DEFAULT_PARAMS["M2"]), min_value=0.0, step=0.5, key="t2_plan_m2")

        st.markdown("### Фактические условия с 4-го месяца")
        fact_k = st.number_input("K' (тыс. руб.)", value=float(DEFAULT_FACT_PARAMS["K"]), min_value=0.0, step=100.0, key="t2_fact_k")
        fact_c1 = st.number_input("C1' (руб./шт.)", value=float(DEFAULT_FACT_PARAMS["C1"]), min_value=0.0, step=1.0, key="t2_fact_c1")
        fact_p = st.number_input("P' (% годовых)", value=float(DEFAULT_FACT_PARAMS["P"]), min_value=0.0, step=0.5, key="t2_fact_p")
        fact_o = st.number_input("O' (тыс. шт.)", value=float(DEFAULT_FACT_PARAMS["O"]), min_value=0.0, step=0.5, key="t2_fact_o")
        fact_m1 = st.number_input("M1' (мес.)", value=int(DEFAULT_FACT_PARAMS["M1"]), min_value=0, step=1, key="t2_fact_m1")
        fact_c2 = st.number_input("C2' (руб./шт.)", value=float(DEFAULT_FACT_PARAMS["C2"]), min_value=0.0, step=1.0, key="t2_fact_c2")
        fact_m2 = st.number_input("M2' (мес.)", value=float(DEFAULT_FACT_PARAMS["M2"]), min_value=0.0, step=0.5, key="t2_fact_m2")

    with right:
        st.markdown("### Общие настройки и стратегия")
        duty_rate_f = st.slider("Пошлина (доля)", min_value=0.0, max_value=1.0, value=0.30, step=0.01, key="t2_duty")
        months_f = st.slider("Горизонт моделирования (мес.)", min_value=12, max_value=240, value=120, step=12, key="t2_months")
        m2_rounding_f = st.selectbox(
            "Округление M2",
            options=[("ceil", "вверх (по умолчанию)"), ("round", "до ближайшего"), ("floor", "вниз")],
            format_func=lambda x: x[1],
            index=0,
            key="t2_rounding",
        )[0]

        cash_buffer_f = st.number_input(
            "Минимальный денежный резерв, руб.",
            value=0.0,
            min_value=0.0,
            step=10000.0,
            key="t2_cash_buffer",
        )
        repay_share_f = st.slider("Доля излишка на досрочное погашение", 0.0, 1.0, 0.70, 0.05, key="t2_repay")
        max_orders_f = st.slider("Макс. закупок в месяц", 0, 3, 1, 1, key="t2_max_orders")
        run_fact_btn = st.button("Рассчитать (Факт)", type="primary", key="t2_run")

    if run_fact_btn:
        plan_params = dict(K=plan_k, C1=plan_c1, C2=plan_c2, P=plan_p, O=plan_o, M1=plan_m1, M2=plan_m2)
        fact_params = dict(K=fact_k, C1=fact_c1, C2=fact_c2, P=fact_p, O=fact_o, M1=fact_m1, M2=fact_m2)
        sim_params = _make_sim_params(
            duty_rate=duty_rate_f,
            months=months_f,
            m2_rounding=m2_rounding_f,
            cash_buffer=cash_buffer_f,
            repay_share=repay_share_f,
            max_orders_per_month=max_orders_f,
        )
        df, summary, warnings = simulate_fact(
            plan_params=plan_params,
            fact_params=fact_params,
            sim_params=sim_params,
            change_month=4,
        )
        rec = run_stabilization_recommendations(plan_params, fact_params, sim_params, change_month=4)
        st.session_state[TAB2_STATE_KEY] = dict(df=df, summary=summary, warnings=warnings, rec=rec)

    if TAB2_STATE_KEY in st.session_state:
        tab2_data = st.session_state[TAB2_STATE_KEY]
        df = tab2_data["df"]
        summary = tab2_data["summary"]
        warnings = tab2_data["warnings"]
        rec = tab2_data["rec"]

        _render_common_outputs(
            df=df,
            summary=summary,
            warnings=warnings,
            mode_title="Факт",
            logic_text="""
- В месяцах 1–3 используются плановые параметры.
- Начиная с 4-го месяца, новые закупки и проценты рассчитываются по фактическим параметрам.
- Партии, закупленные до 4-го месяца, сохраняют исходные сроки M1/M2 и выручку, зафиксированные в момент покупки.
- Стратегия закупок и погашения долга применяется помесячно на всём горизонте.
""",
            show_plan_fact_batches=True,
        )

        rec_for_choice = _render_stabilization_table(rec)
        best = rec_for_choice.iloc[0]

        if best["Изменение"] != "Базовый сценарий":
            details_text = str(best["Что именно меняется (было -> стало)"]).rstrip(". ")
            st.success(
                f"Лучшее изменение: **{best['Изменение']}**. "
                f"Окупаемость: {('не достигнута' if math.isnan(best['Месяц окупаемости']) else int(best['Месяц окупаемости']))}, "
                f"пик долга: {best['Пик долга, руб.']:,.0f} руб., "
                f"мин. остаток: {best['Минимальный остаток, руб.']:,.0f} руб. "
                f"Изменения: {details_text}."
            )
        else:
            st.info("Базовый сценарий уже лучший по критериям стабилизации в текущем наборе кандидатов.")
    else:
        st.info("Нажмите «Рассчитать (Факт)», чтобы получить результаты и рекомендации.")


with tabs[2]:
    st.subheader("Вкладка 3: случайная составляющая срока реализации/оплаты (M2)")
    st.markdown(
        """
Для каждой партии случайно выбирается добавка к M2:
- 50%: +0 месяцев
- 20%: +1 месяц
- 20%: +2 месяца
- 10%: +3 месяца
"""
    )

    left, right = st.columns([1, 1])

    with left:
        st.markdown("""### Параметры сценария (значения варианта 2 по умолчанию)""")
        K3 = st.number_input(
            "Лимит кредитной линии K (тыс. руб.)",
            value=float(DEFAULT_PARAMS["K"]),
            min_value=0.0,
            step=100.0,
            key="t3_k",
        )
        C13 = st.number_input(
            "Закупочная цена C1 (руб./шт.)",
            value=float(DEFAULT_PARAMS["C1"]),
            min_value=0.0,
            step=1.0,
            key="t3_c1",
        )
        P3 = st.number_input(
            "Ставка по кредиту P (% годовых)",
            value=float(DEFAULT_PARAMS["P"]),
            min_value=0.0,
            step=0.5,
            key="t3_p",
        )
        O3 = st.number_input(
            "Объем партии O (тыс. шт.)",
            value=float(DEFAULT_PARAMS["O"]),
            min_value=0.0,
            step=0.5,
            key="t3_o",
        )
        M13 = st.number_input(
            "Срок поставки M1 (мес.)",
            value=int(DEFAULT_PARAMS["M1"]),
            min_value=0,
            step=1,
            key="t3_m1",
        )
        C23 = st.number_input(
            "Цена реализации C2 (руб./шт.)",
            value=float(DEFAULT_PARAMS["C2"]),
            min_value=0.0,
            step=1.0,
            key="t3_c2",
        )
        M23 = st.number_input(
            "Базовый срок оплаты M2 (мес.)",
            value=float(DEFAULT_PARAMS["M2"]),
            min_value=0.0,
            step=0.5,
            key="t3_m2",
        )

    with right:
        st.markdown("""### Общие настройки и стратегия""")
        duty_rate3 = st.slider("Пошлина (доля)", min_value=0.0, max_value=1.0, value=0.30, step=0.01, key="t3_duty")
        months3 = st.slider("Горизонт моделирования (мес.)", min_value=12, max_value=240, value=120, step=12, key="t3_months")
        m2_rounding3 = st.selectbox(
            "Округление M2",
            options=[("ceil", "вверх (по умолчанию)"), ("round", "до ближайшего"), ("floor", "вниз")],
            format_func=lambda x: x[1],
            index=0,
            key="t3_rounding",
        )[0]
        cash_buffer3 = st.number_input(
            "Минимальный денежный резерв, руб.",
            value=0.0,
            min_value=0.0,
            step=10000.0,
            key="t3_cash_buffer",
        )
        repay_share3 = st.slider("Доля излишка на досрочное погашение", 0.0, 1.0, 0.70, 0.05, key="t3_repay")
        max_orders3 = st.slider("Макс. закупок в месяц", 0, 3, 1, 1, key="t3_max_orders")

    st.markdown("""### Настройки случайного M2""")
    p0_col, p1_col, p2_col, p3_col = st.columns(4)
    p0_pct = p0_col.slider("P(Δ=0), %", min_value=0, max_value=100, value=50, step=1, key="t3_p0")
    p1_pct = p1_col.slider("P(Δ=1), %", min_value=0, max_value=100, value=20, step=1, key="t3_p1")
    p2_pct = p2_col.slider("P(Δ=2), %", min_value=0, max_value=100, value=20, step=1, key="t3_p2")
    p3_pct = p3_col.slider("P(Δ=3), %", min_value=0, max_value=100, value=10, step=1, key="t3_p3")

    probs_total = p0_pct + p1_pct + p2_pct + p3_pct
    if probs_total != 100:
        st.warning(f"Сумма вероятностей = {probs_total}%. В расчёте они будут нормализованы.")

    mc1, mc2, mc3, mc4 = st.columns([1, 1, 1, 1.2])
    n_runs = mc1.number_input("Число прогонов N", min_value=50, max_value=5000, value=200, step=50, key="t3_runs")
    random_m2_enabled = mc2.checkbox("Включить случайный M2", value=True, key="t3_enabled")
    fix_seed = mc3.checkbox("Фиксировать seed", value=True, key="t3_fix_seed")
    seed_value = mc4.number_input("Seed", min_value=0, max_value=2_147_483_647, value=42, step=1, key="t3_seed")
    show_example = st.checkbox("Показывать пример одного прогона", value=True, key="t3_show_example")
    run_mc = st.button("Запустить Монте-Карло", type="primary", key="t3_run")

    if run_mc:
        plan_params3 = dict(K=K3, C1=C13, C2=C23, P=P3, O=O3, M1=M13, M2=M23)
        sim_params3 = _make_sim_params(
            duty_rate=duty_rate3,
            months=months3,
            m2_rounding=m2_rounding3,
            cash_buffer=cash_buffer3,
            repay_share=repay_share3,
            max_orders_per_month=max_orders3,
        )
        probabilities_raw = {
            0: p0_pct / 100.0,
            1: p1_pct / 100.0,
            2: p2_pct / 100.0,
            3: p3_pct / 100.0,
        }
        probabilities = _normalize_m2_probabilities(probabilities_raw)
        results, stats, run_seeds = run_monte_carlo(
            plan_params=plan_params3,
            sim_params=sim_params3,
            n_runs=int(n_runs),
            random_m2_enabled=random_m2_enabled,
            m2_probabilities=probabilities,
            fix_seed=fix_seed,
            seed_value=int(seed_value),
        )
        st.session_state[TAB3_STATE_KEY] = {
            "results": results,
            "stats": stats,
            "run_seeds": run_seeds,
            "plan_params": plan_params3,
            "sim_params": sim_params3,
            "m2_probabilities": probabilities,
            "random_m2_enabled": random_m2_enabled,
            "fix_seed": fix_seed,
            "seed_value": int(seed_value),
            "show_example": show_example,
        }

    if TAB3_STATE_KEY in st.session_state:
        tab3 = st.session_state[TAB3_STATE_KEY]
        results = tab3["results"]
        stats = tab3["stats"]
        st.markdown("""### Сводка моделирования Монте-Карло""")
        _render_tab3_summary(stats)

        st.markdown("""### Результаты прогонов (первые 50 строк)""")
        results_view = results.rename(
            columns={
                "run_id": "Номер прогона",
                "payback_month": "Месяц окупаемости",
                "peak_debt": "Пик долга, руб.",
                "min_cash": "Минимальный остаток, руб.",
                "bankrupt_month": "Месяц банкротства",
            }
        )
        st.dataframe(results_view.head(50), use_container_width=True, height=320)

        st.markdown("""### Распределения""")
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Распределение месяца окупаемости")
            st.bar_chart(_payback_distribution_df(results))
        with c2:
            st.caption("Распределение пика долга по интервалам")
            st.bar_chart(_peak_distribution_df(results))

        csv_data = results.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Скачать результаты Монте-Карло (CSV)",
            data=csv_data,
            file_name="monte_carlo_results.csv",
            mime="text/csv",
            key="t3_download_csv",
        )

        if tab3.get("show_example", True):
            with st.expander("Пример одного сценария (1 прогон)", expanded=False):
                run_ids = results["run_id"].astype(int).tolist()
                selected_run_id = st.selectbox("Номер прогона", options=run_ids, index=0, key="t3_example_run_id")
                run_seed = tab3["run_seeds"][int(selected_run_id) - 1]
                df_run, summary_run, warnings_run, batch_details = simulate_plan_stochastic(
                    plan_params=tab3["plan_params"],
                    sim_params=tab3["sim_params"],
                    random_m2_enabled=bool(tab3["random_m2_enabled"]),
                    m2_probabilities=tab3["m2_probabilities"],
                    run_seed=run_seed,
                    collect_monthly=True,
                    collect_events=True,
                    capture_batch_details=True,
                )
                for warning in warnings_run:
                    st.warning(warning)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Пик долга", f"{summary_run['peak_debt']:,.0f} руб.")
                m2.metric("Мин. остаток", f"{summary_run['min_cash']:,.0f} руб.")
                m3.metric("Окупаемость", _format_month_value(summary_run["payback_month"]))
                if math.isnan(summary_run["bankrupt_month"]):
                    m4.metric("Банкротство", "нет")
                else:
                    m4.metric("Банкротство", f"месяц {int(summary_run['bankrupt_month'])}")

                delta_dist = pd.DataFrame(
                    {
                        "delta": [0, 1, 2, 3],
                        "count": [
                            int(summary_run["delta_0_count"]),
                            int(summary_run["delta_1_count"]),
                            int(summary_run["delta_2_count"]),
                            int(summary_run["delta_3_count"]),
                        ],
                    }
                ).set_index("delta")
                st.caption("Распределение сдвига ΔM2 в выбранном прогоне")
                st.bar_chart(delta_dist)

                if batch_details is not None and not batch_details.empty:
                    st.caption("Статистика партий")
                    st.dataframe(batch_details, use_container_width=True, height=220)

                st.caption("Помесячная таблица")
                st.dataframe(df_run, use_container_width=True, height=340)

                with st.expander("Журнал событий прогона", expanded=False):
                    lines = []
                    for _, row in df_run.iterrows():
                        events = str(row.get("events", "")).strip() or "-"
                        lines.append(
                            f"Месяц {int(row['month'])}: деньги={row['cash']:,.0f}, долг={row['debt']:,.0f}, "
                            f"чистая_позиция={row['net_worth']:,.0f} | {events}"
                        )
                    st.text("\n".join(lines))

        st.markdown("""### Как снизить риск""")
        if stats["prob_bankrupt"] > 0:
            st.info(
                """
Обнаружен риск банкротства. Для быстрого сравнения можно проверить:
- увеличение лимита K на +10% и +20%;
- снижение максимального числа закупок в месяц;
- увеличение денежного резерва.
"""
            )
            quick_n = st.number_input(
                "Число прогонов N для быстрых сравнений",
                min_value=50,
                max_value=1000,
                value=200,
                step=50,
                key="t3_quick_n",
            )
            if st.button("Оценить варианты снижения риска", key="t3_run_risk"):
                risk_df = run_risk_recommendations(
                    plan_params=tab3["plan_params"],
                    sim_params=tab3["sim_params"],
                    random_m2_enabled=bool(tab3["random_m2_enabled"]),
                    m2_probabilities=tab3["m2_probabilities"],
                    fix_seed=bool(tab3["fix_seed"]),
                    seed_value=int(tab3["seed_value"]),
                    n_runs=int(quick_n),
                )
                st.dataframe(
                    risk_df.rename(
                        columns={
                            "variant": "Вариант",
                            "prob_bankrupt": "Вероятность банкротства",
                            "p90_peak_debt": "Пик долга p90, руб.",
                            "median_payback": "Медиана окупаемости, мес.",
                            "successful_payback_runs": "Прогонов с окупаемостью",
                        }
                    ),
                    use_container_width=True,
                    height=240,
                )
        else:
            st.success("По текущим результатам Монте-Карло риск банкротства не выявлен (0%).")
    else:
        st.info("Настройте параметры и нажмите «Запустить Монте-Карло».")
