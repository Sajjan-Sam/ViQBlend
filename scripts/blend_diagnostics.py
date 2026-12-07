"""Reproduce retrospective blend and mechanism checks on the two frozen snapshots."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.special import softmax
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_metrics import coverage_metrics, pinball
from run_viqblend import ALPHAS, RESULTS, load_market
from viqblend import component_forecasts, empirical_forecast, implied_scale, realized_loss_mix
from viqblend_experts import LEARNING_RATES, WINDOWS, expert_bank

COMPONENTS = ("QR", "GJR", "implied_tail", "adaptive")
RATE_COUNT = len(LEARNING_RATES)
FAMILIES = {
    "static": slice(0, 1),
    "standardized": slice(1, 1 + RATE_COUNT),
    "pulse": slice(1 + RATE_COUNT, 1 + 2 * RATE_COUNT),
    "loss_units": slice(1 + 2 * RATE_COUNT, 1 + 3 * RATE_COUNT),
    "rolling_quantile": slice(1 + 3 * RATE_COUNT, 1 + 3 * RATE_COUNT + len(WINDOWS)),
}
DAILY_MODELS = ("full", "equal_weight", "validation_pooled", "validation_market")


@dataclass
class Market:
    snapshot: str
    name: str
    raw: pd.DataFrame
    eligible: pd.DataFrame
    indices: np.ndarray
    settings: dict
    components: dict

    @property
    def info(self):
        return {"snapshot": self.snapshot, "market": self.name}

    @property
    def constants(self):
        return self.settings["warm_up"][self.name]

    @property
    def loss(self):
        return self.eligible.Loss.to_numpy()

    def weights(self, alpha):
        return np.asarray(self.settings["weights"][str(alpha)])

    def split(self, name):
        return self.eligible.Split.eq(name).to_numpy()

    def blend(self, alpha, parts=None):
        if parts is None:
            parts = self.components[alpha]
        return parts @ self.weights(alpha)


def load_snapshot(snapshot, reference):
    settings = json.loads((reference / "settings.json").read_text())
    for path, expected in settings["inputs_sha256"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {path}")
    inputs = reference / "inputs"
    regression = pd.read_csv(inputs / "R4.csv", float_precision="round_trip")
    processed = ROOT / settings.get("processed_dir", "data/processed")
    archived = pd.read_csv(reference / "daily_forecasts.csv", float_precision="round_trip")
    panels = {}
    for name, constants in settings["warm_up"].items():
        raw, eligible, indices = load_market(name, regression, processed, inputs)
        components = {
            alpha: component_forecasts(raw, eligible, indices, alpha, **constants,
                                       rate=settings["adaptive_rate"], share=settings["adaptive_share"])
            for alpha in ALPHAS
        }
        panel = Market(snapshot, name, raw, eligible, indices, settings, components)
        full = rearrange([panel.blend(alpha) for alpha in ALPHAS])
        for j, alpha in enumerate(ALPHAS):
            rows = archived.loc[archived.market.eq(name) & archived.alpha.eq(alpha)]
            np.testing.assert_array_equal(rows.date, panel.eligible.Date)
            np.testing.assert_allclose(full[j], rows.predicted_var, atol=1e-12, rtol=0)
        panels[name] = panel
    return panels


def rearrange(paths):
    return np.sort(np.asarray(paths), axis=0)


def simplex_pinball(panels, alpha):
    """Exact validation LP, giving each market the same total objective weight."""
    forecasts = np.concatenate([x for x, _ in panels])
    loss = np.concatenate([y for _, y in panels])
    row_weight = np.concatenate([np.full(len(y), 1 / (len(panels) * len(y))) for _, y in panels])
    n, p = forecasts.shape
    identity = eye(n, format="csr")
    model = hstack([csr_matrix(forecasts), identity, -identity], format="csr")
    simplex = csr_matrix(np.r_[np.ones(p), np.zeros(2 * n)])
    result = linprog(np.r_[np.zeros(p), (1 - alpha) * row_weight, alpha * row_weight],
                     A_eq=vstack([simplex, model]), b_eq=np.r_[1., loss], method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    weights = result.x[:p]
    np.testing.assert_allclose(weights.sum(), 1.)
    np.testing.assert_allclose(row_weight @ pinball(loss, forecasts @ weights, alpha), result.fun)
    return weights


def score_pair(panel, name, paths, *, test_start=None):
    paths = np.asarray(paths)
    crossed = paths[0] > paths[1]
    issued = rearrange(paths)
    metrics = []
    regimes = []
    for position, alpha in enumerate(ALPHAS):
        info = {**panel.info, "model": name, "alpha": alpha}
        splits = ("Validation", "Test") if test_start is None else ("Test",)
        for split in splits:
            mask = panel.split(split)
            if test_start is not None:
                mask &= panel.eligible.Date.ge(test_start).to_numpy()
            metrics.append({**info, "split": split, "pre_sort_crossings": int(crossed[mask].sum()),
                            "quantile_loss_unordered": pinball(panel.loss[mask], paths[position, mask], alpha).mean(),
                            "violations_unordered": int((panel.loss[mask] > paths[position, mask]).sum()),
                            **coverage_metrics(panel.loss[mask], issued[position, mask], alpha)})
        for regime in ("Calm", "Normal", "Highly uncertain") if test_start is None else ():
            mask = panel.split("Test") & panel.eligible.Forecast_Origin_Regime.eq(regime).to_numpy()
            regimes.append({**info, "origin_regime": regime,
                            **coverage_metrics(panel.loss[mask], issued[position, mask], alpha,
                                               consecutive=False)})
    return metrics, regimes


def score_basics(panels, output):
    validation_cutoffs = {
        name: panel.eligible.Date[panel.split("Validation")].iloc[-1] for name, panel in panels.items()
    }
    pooled_freeze = max(validation_cutoffs.values())
    for alpha in ALPHAS:
        validation = {name: (panel.components[alpha][panel.split("Validation")],
                             panel.loss[panel.split("Validation")]) for name, panel in panels.items()}
        pooled = simplex_pinball(list(validation.values()), alpha)
        for name, panel in panels.items():
            weight = simplex_pinball([validation[name]], alpha)
            for model, values in (("full", panel.weights(alpha)), ("equal_weight", np.full(4, .25)),
                                  ("validation_pooled", pooled), ("validation_market", weight)):
                x, y = validation[name]
                output["weights"].append({**panel.info, "alpha": alpha, "model": model,
                                          **dict(zip(COMPONENTS, values, strict=True)),
                                          "final_validation_date": {
                                              "validation_pooled": pooled_freeze,
                                              "validation_market": validation_cutoffs[name],
                                          }.get(model),
                                          "validation_N": len(y),
                                          "validation_unordered_pinball": pinball(y, x @ values, alpha).mean()})
    for panel in panels.values():
        weights = [row for row in output["weights"]
                   if row["market"] == panel.name and row["snapshot"] == panel.snapshot]
        models = {}
        pooled_active = panel.eligible.Date.gt(pooled_freeze).to_numpy()
        post_freeze_start = panel.eligible.Date[pooled_active].iloc[0]
        for name in ("full", "equal_weight", "validation_market", "validation_pooled"):
            by_alpha = {row["alpha"]: np.array([row[part] for part in COMPONENTS])
                        for row in weights if row["model"] == name}
            models[name] = [panel.components[alpha] @ by_alpha[alpha] for alpha in ALPHAS]
            if name == "validation_pooled":
                models[name] = np.where(pooled_active, models[name], models["validation_market"])
        for col, part in enumerate(COMPONENTS):
            models[part] = [panel.components[alpha][:, col] for alpha in ALPHAS]
            keep = np.arange(len(COMPONENTS)) != col
            models[f"exclude_{part}"] = [
                panel.components[alpha][:, keep] @ (panel.weights(alpha)[keep] / panel.weights(alpha)[keep].sum())
                for alpha in ALPHAS
            ]
        for name, paths in models.items():
            metrics, regimes = score_pair(panel, name, paths)
            output["scores"].extend(metrics)
            output["regimes"].extend(regimes)
            common, _ = score_pair(panel, name, paths, test_start=post_freeze_start)
            output["post_freeze_scores"].extend(
                {**row, "pooled_final_validation_date": pooled_freeze, "first_test_date": post_freeze_start}
                for row in common
            )
            if name in DAILY_MODELS:
                for position, alpha in enumerate(ALPHAS):
                    output["daily"].append(pd.DataFrame({
                        **panel.info, "alpha": alpha, "model": name,
                        "split": panel.eligible.Split, "date": panel.eligible.Date, "loss": panel.loss,
                        "predicted_var": rearrange(paths)[position], "predicted_var_unordered": paths[position],
                        "applied_weight_model": np.where(pooled_active, name, "validation_market")
                        if name == "validation_pooled" else name,
                    }))


def adaptive_mix(experts, loss, alpha, scales, rate, share, prior):
    """As archived, with an optional time-varying predictable scale."""
    weights = prior.copy()
    prediction = np.empty(len(loss))
    for t, expert_row in enumerate(experts):
        prediction[t] = weights @ expert_row
        weights = (1 - share) * softmax(np.log(weights) - rate * pinball(loss[t], expert_row, alpha) / scales[t])
        weights += share * prior
    return prediction


def changed_experts(experts, base, sigma, loss, ranks, alpha, centre, scales, *, damping=.5, memory=0,
                    positive_state=False):
    """Modify only pulse and loss-unit families while keeping their feedback causal."""
    experts = experts.copy()
    rates = np.asarray(LEARNING_RATES)
    pulse_family, raw_family = FAMILIES["pulse"], FAMILIES["loss_units"]
    state = np.zeros(len(rates))
    pulse = np.zeros(len(rates))
    raw_state = np.zeros(len(rates))
    all_pulses = np.empty((len(loss), len(rates)))
    for t in range(len(loss)):
        if positive_state:
            pulse = damping * rates * (ranks[t] - centre[t])
        all_pulses[t] = pulse
        experts[t, pulse_family] = base[t] + sigma[t] * (state + pulse)
        experts[t, raw_family] = base[t] + raw_state
        error = (loss[t] > experts[t, pulse_family]) - alpha
        state += rates * error
        pulse = memory * pulse + damping * rates * (ranks[t] - centre[t]) * error
        raw_state += rates * scales[t] * ((loss[t] > experts[t, raw_family]) - alpha)
    return experts, all_pulses


def expert_inputs(eligible, alpha):
    return (eligible[f"base_var_{alpha}"].to_numpy(), eligible.sigma.to_numpy(),
            eligible.Loss.to_numpy(), eligible.VIX_Percentile_Lag1.to_numpy())


def trailing_mean(values, window, first):
    # Use only preceding eligible dates. The first issuance can use its known origin input.
    return pd.Series(values).shift().rolling(window, min_periods=1).mean().fillna(first).to_numpy()


def variant_bank(eligible, alpha, constants, *, rolling=None, midpoint=False, damping=.5, memory=0,
                 positive_state=False):
    base, sigma, loss, ranks = expert_inputs(eligible, alpha)
    scalar_centre, scalar_s0 = constants["centre"], constants["s0"]
    n = len(loss)
    centre = np.full(n, 253 / 504 if midpoint else scalar_centre)
    scales = np.full(n, scalar_s0)
    if rolling is not None:
        scales = trailing_mean(sigma, rolling, sigma[0])
        if not midpoint:
            centre = trailing_mean(ranks, rolling, ranks[0])
    experts, prior = expert_bank(base, sigma, loss, ranks, alpha, scalar_centre, scalar_s0)
    experts, pulses = changed_experts(experts, base, sigma, loss, ranks, alpha, centre, scales,
                                      damping=damping, memory=memory, positive_state=positive_state)
    return experts, prior, scales, pulses, centre


def eligible_rank_warmup(panel):
    """Keep the 252 most recent observed closes, carrying the origin rank across gaps."""
    observed = panel.raw.VIX.dropna()
    rank = observed.rolling(252).apply(lambda recent: (recent <= recent[-1]).mean(), raw=True)
    rank = rank.reindex(panel.raw.index).ffill().shift()
    usable = np.isfinite(panel.raw[["Loss", "garch_sigma", "RV_21"]]).all(axis=1) & rank.notna()
    expanded = panel.raw.loc[usable, ["Date", "Split", "Loss", "garch_sigma",
                                      *(f"garch_base_var_{a}" for a in ALPHAS)]].copy()
    expanded = expanded.rename(columns={"garch_sigma": "sigma", **{
        f"garch_base_var_{a}": f"base_var_{a}" for a in ALPHAS
    }})
    expanded["VIX_Percentile_Lag1"] = rank[usable]
    return expanded


def variant_mix(eligible, alpha, constants, rate, share, **settings):
    experts, prior, scales, _, _ = variant_bank(eligible, alpha, constants, **settings)
    return adaptive_mix(experts, eligible.Loss.to_numpy(), alpha, scales, rate, share, prior)


def record_pulses(panel, alpha, experts, pulses, centre, output):
    ranks = panel.eligible.VIX_Percentile_Lag1.to_numpy()
    expert_hits = panel.loss[:, None] > experts[:, FAMILIES["pulse"]]
    before = np.arange(1, len(ranks))
    high_next = panel.split("Test")[before] & (ranks[before] > .8)
    for name, mask in (
        ("all_test", panel.split("Test")[before]),
        ("high_rank_at_issuance", high_next),
        ("high_rank_at_issuance_and_previous_rank_above_center", high_next & (ranks[before - 1] > centre[before - 1])),
    ):
        dates = before[mask]
        raw_pulses = pulses[dates] * panel.eligible.sigma.to_numpy()[dates, None]
        hits = expert_hits[dates - 1]
        output.append({**panel.info, "alpha": alpha, "group": name,
                       "sessions": len(dates), "expert_sessions": hits.size,
                       "previous_expert_breaches": int(hits.sum()),
                       "negative_pulses": int((raw_pulses < 0).sum()),
                       "negative_after_previous_no_breach": int(((raw_pulses < 0) & ~hits).sum()),
                       "positive_pulses": int((raw_pulses > 0).sum()),
                       "mean_pulse_loss_units": float(raw_pulses.mean()),
                       "mean_negative_pulse_loss_units": float(raw_pulses[raw_pulses < 0].mean())})


def adaptive_variants(panel, alpha, rank_eligible, output):
    constants = panel.constants
    loss = panel.loss
    rate = panel.settings["adaptive_rate"]
    share = panel.settings["adaptive_share"]
    components = panel.components[alpha]
    experts, prior, scales, pulses, centre = variant_bank(panel.eligible, alpha, constants)
    np.testing.assert_allclose(adaptive_mix(experts, loss, alpha, scales, rate, share, prior),
                               components[:, -1], atol=1e-12, rtol=0)
    variants = {"full": components[:, -1]}
    for family, positions in FAMILIES.items():
        keep = np.ones(len(prior), dtype=bool)
        keep[positions] = False
        variants[f"exclude_family_{family}"] = realized_loss_mix(
            experts[:, keep], loss, alpha, constants["s0"], rate, share, prior[keep] / prior[keep].sum()
        )
        variants[f"only_family_{family}"] = realized_loss_mix(
            experts[:, positions], loss, alpha, constants["s0"], rate, share,
            prior[positions] / prior[positions].sum()
        )
        test = panel.split("Test")
        q = experts[test, positions]
        output["expert_bounds"].append({**panel.info, "alpha": alpha, "family": family,
                                        "test_expert_sessions": q.size, "negative_thresholds": int((q < 0).sum()),
                                        "min_threshold": q.min(), "max_threshold": q.max()})
    record_pulses(panel, alpha, experts, pulses, centre, output["pulse"])

    for name, settings in (
        ("constant_center_midpoint", {"midpoint": True}),
        ("midpoint_rolling_scale_504", {"midpoint": True, "rolling": 504}),
        ("both_rolling_252", {"rolling": 252}),
        ("both_rolling_504", {"rolling": 504}),
        ("both_expanding", {"rolling": len(loss)}),
        ("pulse_memory_0.5", {"memory": .5}),
        ("pulse_memory_1", {"memory": 1.}),
        ("direct_rank_state", {"positive_state": True}),
        ("pulse_damping_0", {"damping": 0.}),
        ("pulse_damping_0.25", {"damping": .25}),
        ("pulse_damping_1", {"damping": 1.}),
    ):
        variants[name] = variant_mix(panel.eligible, alpha, constants, rate, share, **settings)
    extended_train = rank_eligible[rank_eligible.Split.eq("Train")]
    rank_constants = {"centre": extended_train.VIX_Percentile_Lag1.mean(),
                      "s0": extended_train.sigma.mean()}
    locations = pd.Index(rank_eligible.Date).get_indexer(panel.eligible.Date)
    if (locations < 0).any():
        raise ValueError("Rank sensitivity excludes an archived eligible date")
    variants["rank_last_252_available"] = variant_mix(rank_eligible, alpha, rank_constants, rate, share)[locations]
    for value in (.5, 1., 5.):
        variants[f"expert_rate_{value:g}"] = adaptive_mix(experts, loss, alpha, scales, value, share, prior)
    for value in (.001, .005, .05):
        variants[f"expert_share_{value:g}"] = adaptive_mix(experts, loss, alpha, scales, rate, value, prior)
    variants["uniform_expert_prior"] = adaptive_mix(experts, loss, alpha, scales, rate, share,
                                                   np.full(len(prior), 1 / len(prior)))
    return variants


def tail_variants(panel, alpha):
    raw = panel.raw
    available = np.isfinite(raw.VIX_Lag1) & (raw.VIX_Lag1 > 0) & raw.garch_sigma.notna()
    active = raw.loc[available]
    loss = active.Loss.to_numpy()
    location = -active.garch_mu.to_numpy()
    sigma = active.garch_sigma.to_numpy()
    vix = active.VIX_Lag1.to_numpy()
    nu = active.garch_nu.to_numpy()
    local_vix = pd.Series(sigma / vix).shift().rolling(504, min_periods=126).median() * vix
    vix_scale = local_vix.fillna(pd.Series(sigma)).to_numpy()
    fractions = np.linspace(0., 1., 5)
    variances = (1 - fractions) * sigma[:, None] ** 2 + fractions * vix_scale[:, None] ** 2
    standardized_sq = (loss - location)[:, None] ** 2 / variances
    gaussian = .5 * (np.log(variances) + standardized_sq)
    # Constant terms across the five mixes cancel from the softmax.
    student = .5 * (np.log(variances) + (nu[:, None] + 1) * np.log1p(standardized_sq / (nu[:, None] - 2)))
    rolling = pd.DataFrame(gaussian).shift().rolling(504, min_periods=126)
    sum_cost = rolling.sum().fillna(0.).to_numpy()
    mean_cost = rolling.mean().fillna(0.).to_numpy()
    student_cost = pd.DataFrame(student).shift().rolling(504, min_periods=126).sum().fillna(0.).to_numpy()
    scale = implied_scale(loss - location, sigma, vix)
    numerically_equivalent = np.sqrt(np.sum(softmax(-sum_cost / 10, axis=1) * variances, axis=1))
    np.testing.assert_allclose(numerically_equivalent, scale, atol=1e-12, rtol=0)
    sample = available.cumsum().to_numpy()[panel.indices] - 1
    multiplier = student_t.ppf(1 - alpha, nu) * np.sqrt((nu - 2) / nu)
    variants = {}
    for name, cost, temperature in (
        ("full", sum_cost, 10.), ("variance_temp_1", sum_cost, 1.),
        ("variance_temp_5", sum_cost, 5.), ("variance_temp_25", sum_cost, 25.),
        ("variance_temp_50", sum_cost, 50.), ("variance_gaussian_mean_temp_1", mean_cost, 1.),
        ("variance_gaussian_mean_matched", mean_cost, 10. / 504),
        ("variance_student_sum_temp_10", student_cost, 10.),
    ):
        mixed = np.sqrt(np.sum(softmax(-cost / temperature, axis=1) * variances, axis=1))
        fallback = location + mixed * multiplier
        variants[name] = empirical_forecast(loss, location, mixed, fallback, alpha, 1260)[sample]
    np.testing.assert_allclose(variants["full"], panel.components[alpha][:, 2], atol=1e-12, rtol=0)
    return variants


def score_sensitivity(panel, output):
    rank_eligible = eligible_rank_warmup(panel)
    for name, eligible in (("contiguous", panel.eligible), ("last_252_available", rank_eligible)):
        rows = eligible[eligible.Split.eq("Train")]
        output["warmup"].append({**panel.info, "rank_rule": name, "warmup_N": len(rows),
                                 "first_date": rows.Date.iloc[0], "last_date": rows.Date.iloc[-1],
                                 "s0": rows.sigma.mean(), "centre": rows.VIX_Percentile_Lag1.mean()})
    adaptive = {alpha: adaptive_variants(panel, alpha, rank_eligible, output) for alpha in ALPHAS}
    tails = {alpha: tail_variants(panel, alpha) for alpha in ALPHAS}
    alternatives = {alpha: {} for alpha in ALPHAS}
    for alpha in ALPHAS:
        full = panel.blend(alpha)
        for family, column, variants in (("adaptive", 3, adaptive[alpha]), ("tail", 2, tails[alpha])):
            for name, forecast in variants.items():
                if name != "full":
                    alternatives[alpha][name] = full + panel.weights(alpha)[column] * (
                        forecast - panel.components[alpha][:, column]
                    )
            validation = panel.split("Validation")
            # Choose one-factor-at-a-time hyperparameters in each sub-component independently.
            allowed = ((name for name in variants if name.startswith(("expert_rate_", "expert_share_",
                                                                      "uniform_expert_", "pulse_damping_"))
                        or name == "full") if family == "adaptive" else iter(variants))
            ranking = {}
            for name in allowed:
                path = full if name == "full" else alternatives[alpha][name]
                ranking[name] = pinball(panel.loss[validation], path[validation], alpha).mean()
            chosen = min(ranking, key=ranking.get)
            output["sensitivity_choices"].append({**panel.info, "alpha": alpha, "component": family,
                                                  "variant": chosen, "validation_loss": ranking[chosen]})
            alternatives[alpha][f"validation_selected_{family}"] = (
                full if chosen == "full" else alternatives[alpha][chosen]
            )
        alternatives[alpha]["validation_selected_both"] = (
            alternatives[alpha]["validation_selected_adaptive"]
            + alternatives[alpha]["validation_selected_tail"] - full
        )
    for name in ("full", *alternatives[ALPHAS[0]]):
        paths = [panel.blend(alpha) if name == "full" else alternatives[alpha][name] for alpha in ALPHAS]
        metrics, regimes = score_pair(panel, name, paths)
        output["sensitivity"].extend(metrics)
        output["sensitivity_regimes"].extend(regimes)
    for variant_group, prefix in ((adaptive, "adaptive"), (tails, "tail")):
        for name in variant_group[ALPHAS[0]]:
            metrics, regimes = score_pair(panel, prefix + "_" + name, [variant_group[a][name] for a in ALPHAS])
            output["sensitivity"].extend(metrics)
            output["sensitivity_regimes"].extend(regimes)


def india_scores(panel, matrices):
    paths = rearrange([panel.blend(alpha, matrices[alpha]) for alpha in ALPHAS])
    test = panel.split("Test")
    return np.array([pinball(panel.loss[test], path[test], alpha).mean()
                     for alpha, path in zip(ALPHAS, paths, strict=True)])


def recovery_decomposition(discovery, expanded, output):
    test_old = discovery.split("Test")
    test_new = expanded.split("Test")
    np.testing.assert_array_equal(discovery.eligible.Date[test_old], expanded.eligible.Date[test_new])
    np.testing.assert_allclose(discovery.loss[test_old], expanded.loss[test_new])
    old, new = ({a: panel.components[a][test] for a in ALPHAS} for panel, test
                in ((discovery, test_old), (expanded, test_new)))
    component_count = len(COMPONENTS)
    switch = {}
    for n in range(component_count + 1):
        for indices in combinations(range(component_count), n):
            indices = frozenset(indices)
            keep = [index in indices for index in range(component_count)]
            paths = rearrange([expanded.blend(a, np.where(keep, new[a], old[a])) for a in ALPHAS])
            switch[indices] = np.array([pinball(expanded.loss[test_new], path, a).mean()
                                        for a, path in zip(ALPHAS, paths, strict=True)])
    baseline = switch[frozenset()]
    delta = switch[frozenset(range(component_count))] - baseline
    contributions = []
    for index, component in enumerate(COMPONENTS):
        terms = [(switch[indices | {index}] - score) / (component_count * comb(component_count - 1, len(indices)))
                 for indices, score in switch.items() if index not in indices]
        contribution = np.sum(terms, axis=0)
        contributions.append(contribution)
        for j, a in enumerate(ALPHAS):
            y = expanded.loss[test_new]
            old_part, new_part = old[a][:, index], new[a][:, index]
            output["recovery"].append({
                "market": expanded.name, "alpha": a, "component": component,
                "discovery_standalone_unordered_loss": pinball(y, old_part, a).mean(),
                "expanded_standalone_unordered_loss": pinball(y, new_part, a).mean(),
                "mean_threshold_shift": (new_part - old_part).mean(),
                "mean_absolute_threshold_shift": np.abs(new_part - old_part).mean(),
                "switch_first_effect_on_blend": switch[frozenset({index})][j] - baseline[j],
                "shapley_effect_on_blend": contribution[j], "total_blend_shift": delta[j],
            })
    np.testing.assert_allclose(np.sum(contributions, axis=0), delta, atol=1e-14)


def recovery_adaptive(discovery, expanded, output):
    # Keep all other components fixed at the expanded forecasts throughout this diagnostic.
    same_start = expanded.eligible.Date.ge(discovery.eligible.Date.iloc[0]).to_numpy()
    scenarios = (
        ("short", discovery.constants, "discovery", discovery.eligible, same_start),
        ("short", expanded.constants, "expanded", discovery.eligible, same_start),
        ("long", discovery.constants, "discovery", expanded.eligible, np.ones(len(same_start), dtype=bool)),
        ("long", expanded.constants, "expanded", expanded.eligible, np.ones(len(same_start), dtype=bool)),
    )
    for span, constants, from_snapshot, eligible, mask in scenarios:
        matrices = {a: expanded.components[a].copy() for a in ALPHAS}
        for a in ALPHAS:
            experts, prior = expert_bank(*expert_inputs(eligible, a), a, **constants)
            forecast = realized_loss_mix(experts, eligible.Loss.to_numpy(), a, constants["s0"],
                                         expanded.settings["adaptive_rate"], expanded.settings["adaptive_share"],
                                         prior)
            matrices[a][mask, -1] = forecast
        for a, score in zip(ALPHAS, india_scores(expanded, matrices), strict=True):
            test = expanded.split("Test")
            adaptive = matrices[a][test, -1]
            output["recovery_adaptive"].append({**expanded.info, "alpha": a, "warmup": span,
                                                "constants_from": from_snapshot,
                                                "expanded_blend_rearranged_pinball": score,
                                                "adaptive_unordered_pinball": pinball(expanded.loss[test], adaptive, a).mean(),
                                                "adaptive_mean_threshold": adaptive.mean()})


def qr_coefficients(panel, alpha):
    """Recover historical R4 coefficients from each fixed-refit design and frozen forecast rows."""
    raw = panel.raw
    x = np.column_stack([np.ones(len(raw)), np.log(raw.VIX_Lag1), raw.RV_21])
    valid = np.isfinite(x).all(axis=1) & np.isfinite(raw.Loss)
    q = pd.Series(panel.eligible[f"qr_{alpha}"].to_numpy(), index=panel.indices).reindex(raw.index).to_numpy()
    scheduled = []
    last_fit = -21
    for i in range(len(raw)):
        if valid[i] and i - last_fit >= 21 and np.count_nonzero(valid[:i]) >= 504:
            scheduled.append(i)
            last_fit = i
    fits = []
    for start, stop in zip(scheduled, scheduled[1:] + [len(raw)], strict=True):
        use = np.arange(start, stop)[np.isfinite(q[start:stop])]
        if len(use) < x.shape[1] or np.linalg.matrix_rank(x[use]) < x.shape[1]:
            continue
        coeffs = np.linalg.lstsq(x[use], q[use], rcond=None)[0]
        max_error = np.max(np.abs(x[use] @ coeffs - q[use]))
        if max_error > 1e-9:
            raise ValueError(f"R4 coefficients do not reproduce {panel.snapshot} {alpha} at {raw.Date.iloc[start]}")
        fits.append((start, stop, np.count_nonzero(valid[:start]), coeffs, max_error))
    return fits


def recovery_qr(discovery, expanded, output):
    for a in ALPHAS:
        older = qr_coefficients(discovery, a)
        newer = qr_coefficients(expanded, a)
        audit = json.loads((RESULTS / f"backfilled/inputs/India_R4_{a}_audit.json").read_text())
        expanded_audit = {row["date"]: row for row in audit["fits"]}
        for pos, _, count, coeff, _ in newer:
            fit = expanded_audit[expanded.raw.Date.iloc[pos]]
            assert fit["fit_n"] == count
            np.testing.assert_allclose(fit["params"], coeff, atol=1e-10, rtol=0)
        for date in expanded.eligible.Date[expanded.split("Test")]:
            for panel, fits in ((discovery, older), (expanded, newer)):
                target = np.searchsorted(panel.raw.Date, date)
                matching = [fit for fit in fits if fit[0] <= target < fit[1]]
                if len(matching) != 1:
                    raise ValueError(f"Could not recover R4 coefficients for {date}")
                pos, _, count, (intercept, log_vix, rv), max_error = matching[0]
                output["recovery_qr"].append({
                    **panel.info, "alpha": a, "issuance_date": date, "fit_date": panel.raw.Date.iloc[pos],
                    "training_pairs": count, "intercept": intercept, "log_lagged_vix": log_vix,
                    "rv_21": rv, "max_reconstruction_error": max_error,
                })


def run(output_dir, *, fast=False):
    tables = ("weights", "scores", "post_freeze_scores", "regimes", "daily", "warmup", "pulse", "expert_bounds", "sensitivity",
              "sensitivity_regimes", "sensitivity_choices", "recovery", "recovery_adaptive", "recovery_qr")
    output = {name: [] for name in tables}
    original = load_snapshot("discovery", RESULTS)
    expanded = load_snapshot("expanded", RESULTS / "backfilled")
    for panels in (original, expanded):
        score_basics(panels, output)
    recovery_decomposition(original["India"], expanded["India"], output)
    recovery_adaptive(original["India"], expanded["India"], output)
    recovery_qr(original["India"], expanded["India"], output)
    if not fast:
        for panel in (original["India"], *expanded.values()):
            print(f"Running {panel.snapshot} {panel.name} sensitivities", flush=True)
            score_sensitivity(panel, output)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in output.items():
        if rows:
            frame = pd.concat(rows, ignore_index=True) if name == "daily" else pd.DataFrame(rows)
            frame.to_csv(output_dir / f"blend_{name}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--fast", action="store_true", help="Run the primary models and recovery checks only")
    args = parser.parse_args()
    run(args.output, fast=args.fast)
