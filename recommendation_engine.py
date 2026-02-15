import math
from typing import Dict, List, Tuple

import pandas as pd

from model_engine import simulate_fact, simulate_plan


def run_quick_recommendations(base_params: Dict[str, float], sim_params: Dict[str, float]) -> pd.DataFrame:
    # Небольшие изменения по одному фактору для быстрого "что если" анализа.
    candidates = [
        ("Цена реализации +5%", dict(C2=base_params["C2"] * 1.05)),
        ("Цена реализации +10%", dict(C2=base_params["C2"] * 1.10)),
        ("Сократить M2 на 1 мес.", dict(M2=max(0.0, base_params["M2"] - 1.0))),
        ("Сократить M1 на 1 мес.", dict(M1=max(0, int(base_params["M1"]) - 1))),
        ("Увеличить K на 20%", dict(K=base_params["K"] * 1.20)),
    ]

    def describe_update(upd: Dict[str, float]) -> Tuple[str, str]:
        if not upd:
            return "—", "—"
        key, value = next(iter(upd.items()))
        if key == "C2":
            return "Цена реализации (Ц2)", f"{value:,.0f} руб./шт."
        if key == "M2":
            return "Задержка оплаты (M2)", f"{value:,.1f} мес."
        if key == "M1":
            return "Срок поставки (M1)", f"{int(value)} мес."
        if key == "K":
            return "Лимит кредитной линии (K)", f"{value:,.0f} тыс. руб."
        return key, str(value)

    def run(params: Dict[str, float]) -> Dict[str, float]:
        _, summary, _ = simulate_plan(params, sim_params)
        return summary

    base_summary = run(base_params)
    rows = [dict(change="Базовый", changed_param="—", changed_value="—", **base_summary)]

    for name, upd in candidates:
        params = dict(base_params)
        params.update(upd)
        changed_param, changed_value = describe_update(upd)
        rows.append(dict(change=name, changed_param=changed_param, changed_value=changed_value, **run(params)))

    out = pd.DataFrame(rows)

    def rank_row(row: pd.Series) -> Tuple[bool, float, float, float]:
        # Приоритет сортировки: без банкротства, затем более ранняя окупаемость, ниже пик долга и выше мин. остаток.
        bankrupt = not math.isnan(row["bankrupt_month"])
        payback = row["payback_month"]
        payback = 10_000 if math.isnan(payback) else payback
        return bankrupt, payback, row["peak_debt"], -row["min_cash"]

    out["rank_key"] = out.apply(rank_row, axis=1)
    out = out.sort_values("rank_key").drop(columns=["rank_key"]).reset_index(drop=True)

    out = out[
        [
            "change",
            "changed_param",
            "changed_value",
            "payback_month",
            "peak_debt",
            "min_cash",
            "bankrupt_month",
        ]
    ]
    return out.rename(
        columns={
            "change": "Сценарий",
            "changed_param": "Что изменить",
            "changed_value": "Новое значение",
            "payback_month": "Месяц окупаемости",
            "peak_debt": "Пик долга, руб.",
            "min_cash": "Минимальный остаток, руб.",
            "bankrupt_month": "Месяц банкротства",
        }
    )


def run_stabilization_recommendations(
    plan_params: Dict[str, float],
    fact_params: Dict[str, float],
    sim_params: Dict[str, float],
    change_month: int = 4,
) -> pd.DataFrame:
    # Комбинированные меры стабилизации, когда фактические условия ухудшают план.
    candidates: List[Tuple[str, Dict[str, float], Dict[str, float]]] = [
        ("Базовый сценарий", {}, {}),
        ("Ускорить оплату: M2' - 1", dict(M2=max(0.0, fact_params["M2"] - 1.0)), {}),
        ("Ускорить оплату: M2' - 2", dict(M2=max(0.0, fact_params["M2"] - 2.0)), {}),
        ("Ускорить поставку: M1' - 1", dict(M1=max(0, int(fact_params["M1"]) - 1)), {}),
        ("Повысить цену: C2' +5%", dict(C2=fact_params["C2"] * 1.05), {}),
        ("Повысить цену: C2' +10%", dict(C2=fact_params["C2"] * 1.10), {}),
        ("Снизить закупочную цену: C1' -5%", dict(C1=fact_params["C1"] * 0.95), {}),
        ("Увеличить лимит: K' +10%", dict(K=fact_params["K"] * 1.10), {}),
        ("Увеличить лимит: K' +20%", dict(K=fact_params["K"] * 1.20), {}),
        ("Ускорить погашение: repay_share -> 0.90", {}, dict(repay_share=max(float(sim_params["repay_share"]), 0.90))),
        ("Поднять буфер: +100 000 руб", {}, dict(cash_buffer=float(sim_params["cash_buffer"]) + 100_000.0)),
        ("Поднять буфер: +300 000 руб", {}, dict(cash_buffer=float(sim_params["cash_buffer"]) + 300_000.0)),
    ]

    # Нереалистичные рекомендации с полной остановкой закупок исключаем.
    current_max_orders = int(sim_params["max_orders_per_month"])
    if current_max_orders > 1:
        reduced_orders = current_max_orders - 1
        candidates.append(
            (
                f"Снизить закупки: max_orders_per_month {current_max_orders} -> {reduced_orders}",
                {},
                dict(max_orders_per_month=reduced_orders),
            )
        )
        candidates.append(
            (
                "Осторожный режим: буфер +100k и -1 закупка/мес",
                {},
                dict(
                    cash_buffer=float(sim_params["cash_buffer"]) + 100_000.0,
                    max_orders_per_month=reduced_orders,
                ),
            )
        )
    else:
        candidates.append(
            (
                "Осторожный режим: буфер +100k (без сокращения закупок)",
                {},
                dict(cash_buffer=float(sim_params["cash_buffer"]) + 100_000.0),
            )
        )

    def _format_diff(old_value: float, new_value: float, suffix: str, digits: int = 2) -> str:
        if abs(float(old_value) - float(new_value)) < 1e-9:
            return ""
        if digits == 0:
            return f"{old_value:,.0f} -> {new_value:,.0f} {suffix}".strip()
        return f"{old_value:,.{digits}f} -> {new_value:,.{digits}f} {suffix}".strip()

    def describe_changes(
        fact_before: Dict[str, float],
        fact_after: Dict[str, float],
        sim_before: Dict[str, float],
        sim_after: Dict[str, float],
    ) -> str:
        changes = []
        mapping = [
            ("K", "K' (тыс. руб.)", "тыс. руб.", 0),
            ("C1", "C1' (руб./шт.)", "руб./шт.", 0),
            ("C2", "C2' (руб./шт.)", "руб./шт.", 0),
            ("P", "P' (% годовых)", "%", 2),
            ("O", "O' (тыс. шт.)", "тыс. шт.", 2),
            ("M1", "M1' (мес.)", "мес.", 0),
            ("M2", "M2' (мес.)", "мес.", 1),
        ]
        for key, title, suffix, digits in mapping:
            text = _format_diff(float(fact_before[key]), float(fact_after[key]), suffix, digits)
            if text:
                changes.append(f"{title}: {text}")

        sim_mapping = [
            ("cash_buffer", "Минимальный денежный резерв, руб.", "руб.", 0),
            ("repay_share", "Доля излишка на досрочное погашение", "", 2),
            ("max_orders_per_month", "Макс. закупок в месяц", "", 0),
        ]
        for key, title, suffix, digits in sim_mapping:
            text = _format_diff(float(sim_before[key]), float(sim_after[key]), suffix, digits)
            if text:
                changes.append(f"{title}: {text}")

        return "; ".join(changes) if changes else "без изменений"

    rows = []
    for name, fact_upd, sim_upd in candidates:
        test_fact = dict(fact_params)
        test_fact.update(fact_upd)
        test_sim = dict(sim_params)
        test_sim.update(sim_upd)

        _, summary, _ = simulate_fact(
            plan_params=plan_params,
            fact_params=test_fact,
            sim_params=test_sim,
            change_month=change_month,
        )
        rows.append(
            dict(
                change=name,
                details=describe_changes(fact_params, test_fact, sim_params, test_sim),
                payback_month=summary["payback_month"],
                peak_debt=summary["peak_debt"],
                min_cash=summary["min_cash"],
                bankrupt_month=summary["bankrupt_month"],
            )
        )

    out = pd.DataFrame(rows)

    def rank_row(row: pd.Series) -> Tuple[bool, float, float, float]:
        # Та же логика ранжирования, чтобы сравнение с быстрыми рекомендациями было корректным.
        bankrupt = not math.isnan(row["bankrupt_month"])
        payback = row["payback_month"]
        payback = 10_000 if math.isnan(payback) else payback
        return bankrupt, payback, row["peak_debt"], -row["min_cash"]

    out["rank_key"] = out.apply(rank_row, axis=1)
    out = out.sort_values("rank_key").drop(columns=["rank_key"]).reset_index(drop=True)

    out = out[["change", "details", "payback_month", "peak_debt", "min_cash", "bankrupt_month"]]
    return out.rename(
        columns={
            "change": "Изменение",
            "details": "Что именно меняется (было -> стало)",
            "payback_month": "Месяц окупаемости",
            "peak_debt": "Пик долга, руб.",
            "min_cash": "Минимальный остаток, руб.",
            "bankrupt_month": "Месяц банкротства",
        }
    )
