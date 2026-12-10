"""
=============================================================================
export_bundle.py — writes data.js for the SAL 606 page

Run it in the same kernel as the notebook, after the sections it needs:

    exec(open("export_bundle.py").read())

It reads objects out of the global namespace, writes <OUT_DIR>/data.js, and
stops with a readable message if anything REQUIRED is missing.

Nothing frame-level is exported as rows. game_tracking (22.65M frames) and
combine_tracking (463k frames) ship as pre-computed histogram bins plus a
handful of sampled traces. Everything else is capped at ~25k rows.

Sections whose source objects are not in the session are written as
{"_missing": true} and the page hides that tab rather than breaking. That
lets the page be built before §6 and §7 are reworked.
=============================================================================
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------- settings --
OUT_DIR  = Path(".")        # folder holding index.html
MAX_ROWS = 25_000           # any frame larger than this must be binned, not shipped

META = {
    "project":  "The Combine Measures the Wrong Thing",
    "subtitle": "What the combine measures, and what it misses",
    "authors":  ["Zach Spaulding", "Shaelyn Rix", "Jacob Van Duynhoven", "Zach Foster"],
    "course":   "SAL 606",
    "season":   "2023-2025 draft classes",
    "source":   "NFL Big Data Bowl 2027 · nflverse",
    "repo":     "szfoster/SAL_606_Final_Project",
}

# ------------------------------------------------------------- preflight ----
G = globals()
OUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED = {
    "combine_results": "§2",  "players":    "§2",  "games":        "§2",
    "player_career":   "§2",  "player_play": "§2",
    "xw":              "§3",  "cohort_inj": "§3a", "snaps_c":      "§3a",
    "tl":              "§3b", "episodes":   "§3c", "ep_all":       "§4",
    "outcomes_full":   "§4",  "att_w":      "§3d", "car_w":        "§3d",
    "una_w":           "§3d", "STATES":     "§3e", "TISSUE":       "§3d",
}
OPTIONAL = {"reps": "§6", "trk": "§6", "cb": "§6b",
            "play": "§7", "game": "§7b", "pm": "§7c", "gprof": "§7c",
            "career": "§8", "MKT_TABLE": "§8", "LEDGER_LEAD": "§3d-s", "AV": "§9", "RES10": "§10",
            "TR11": "§11", "WK12": "§12",
            "MOVE13": "§13", "RES14": "§14", "RETURN15": "§15", "PRIMARY16": "§16",
            "SCREEN17": "§17", "INJ18": "§18"}

_absent = [f"{k} ({v})" for k, v in REQUIRED.items() if k not in G]
if _absent:
    raise RuntimeError("Not in the session: " + ", ".join(_absent) +
                       "\nRun the notebook through §4 first, then re-run this file.")

_skipped = sorted(k for k in OPTIONAL if k not in G)
if _skipped:
    print(f"NOTE: {len(_skipped)} optional object(s) absent, those panels stay hidden:")
    print("      " + ", ".join(f"{k} ({OPTIONAL[k]})" for k in _skipped))


# ------------------------------------------------------------------ helpers --
def _clean(v):
    """numpy / pandas scalars -> JSON-safe python."""
    if v is None or v is pd.NA:
        return None
    if isinstance(v, (bool, np.bool_)):          # bool before int: bool subclasses int
        return bool(v)
    if isinstance(v, (int, np.integer)):         # pandas 3 to_dict yields python ints
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, (set, frozenset)):
        return sorted(_clean(x) for x in v)
    return str(v)


def rows(df, cols=None, cap=MAX_ROWS, name="frame"):
    """A dataframe as a list of records, with a hard row cap."""
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    if len(d) > cap:
        raise RuntimeError(f"{name}: {len(d):,} rows exceeds the {cap:,} cap — bin it instead")
    return [{k: _clean(v) for k, v in r.items()} for r in d.to_dict("records")]


def counts(s, order=None, top=None):
    """value_counts as [[label, n], ...]."""
    vc = s.value_counts(dropna=False)
    if order is not None:
        vc = vc.reindex(order).fillna(0)
    if top:
        vc = vc.head(top)
    return [[("null" if pd.isna(k) else str(k)), int(v)] for k, v in vc.items()]


def hist(s, bins=40, lo=None, hi=None):
    """Pre-computed histogram: edges plus counts. Never ships the values."""
    v = pd.to_numeric(pd.Series(s), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if v.empty:
        return {"edges": [], "counts": [], "n": 0}
    lo = float(v.min()) if lo is None else lo
    hi = float(v.max()) if hi is None else hi
    if hi <= lo:
        hi = lo + 1.0
    c, e = np.histogram(v, bins=bins, range=(lo, hi))
    return {"edges": [round(float(x), 4) for x in e],
            "counts": [int(x) for x in c],
            "n": int(v.size),
            "mean": round(float(v.mean()), 4),
            "median": round(float(v.median()), 4)}


def describe(df, cols):
    """Compact five-number summary per column, for table panels."""
    out = []
    for c in cols:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce").astype("float64").dropna()
        if v.empty:
            continue
        out.append({"col": c, "n": int(v.size),
                    "mean": round(float(v.mean()), 3),
                    "sd":   round(float(v.std()), 3),
                    "min":  round(float(v.min()), 3),
                    "p25":  round(float(v.quantile(.25)), 3),
                    "p50":  round(float(v.median()), 3),
                    "p75":  round(float(v.quantile(.75)), 3),
                    "max":  round(float(v.max()), 3)})
    return out


def coverage(df, group_col, value_cols, min_rows=50):
    """Non-null rate of each value column within each group. The 'what is
    measured for whom' matrix."""
    g = df.groupby(group_col, dropna=True)
    sizes = g.size()
    keep = sizes[sizes >= min_rows].index
    cells = []
    for grp in keep:
        sub = df[df[group_col] == grp]
        for c in value_cols:
            if c not in sub.columns:
                continue
            cells.append([str(grp), c, round(float(sub[c].notna().mean()), 4)])
    return {"groups": [str(x) for x in keep],
            "group_n": {str(k): int(v) for k, v in sizes[keep].items()},
            "cols": list(value_cols),
            "cells": cells}


B = {"META": META, "generated": pd.Timestamp.now("UTC").isoformat()}
MISSING = {"_missing": True}


# ======================================================== 1 · SOURCE CENSUS ==
# the top-line "what we were given" table, driving the landing panel
# every file is looked up by name, so a missing one is skipped rather than fatal
_CENSUS = [
    ("combine_results",  "Big Data Bowl", "one row per athlete"),
    ("combine_tracking", "Big Data Bowl", "10 Hz drill frames"),
    ("players",          "Big Data Bowl", "cohort roster"),
    ("player_career",    "Big Data Bowl", "career outcomes"),
    ("games",            "Big Data Bowl", "game index"),
    ("player_play",      "Big Data Bowl", "one row per player per play"),
    ("game_tracking",    "Big Data Bowl", "10 Hz game frames"),
    ("inj",              "nflverse",      "weekly injury report"),
    ("snaps",            "nflverse",      "per player per game"),
    ("sched",            "nflverse",      "game schedule"),
    ("roster_all",       "nflverse",      "weekly roster status"),
]
_LABEL = {"inj": "injuries", "snaps": "snap_counts", "sched": "schedules",
          "roster_all": "rosters_weekly"}
_src = [(_LABEL.get(nm, nm), G[nm], origin, note)
        for nm, origin, note in _CENSUS
        if isinstance(G.get(nm), pd.DataFrame)]

B["sources"] = [{"file": nm,
                 "rows": int(G["GT_RAW"]["rows"]) if (nm == "game_tracking" and "GT_RAW" in G)
                         else int(len(df)),
                 "cols": int(df.shape[1]), "origin": origin, "note": note}
                for nm, df, origin, note in _src]

B["cohort"] = {
    "n_players":   int(len(xw)),
    "n_analysis":  int(len(outcomes_full)),
    "by_type":     counts(outcomes_full["cohort_type"]),
    "by_reason":   counts(outcomes_full["reason"]) if "reason" in outcomes_full else [],
    "by_pos":      counts(outcomes_full["pos_group"]),
    "by_round":    counts(outcomes_full["round_bin"], order=["R1", "R2-3", "R4-7", "UDFA"]),
    "by_class":    counts(outcomes_full["draft_year"]),
    "pos_by_type": [[str(a), str(b), int(n)] for (a, b), n in
                    outcomes_full.groupby(["pos_group", "cohort_type"]).size().items()],
}


# ============================================================ 2 · COMBINE ===
DRILL_COLS = ["combine_height", "combine_weight", "hand_size", "arm_length", "wing_span",
              "ten_yd_split", "forty", "vertical", "broad_jump", "three_cone",
              "short_shuttle", "bench_reps", "ngs_athleticism_score",
              "ngs_college_production_score", "ngs_final_score"]
_cr = combine_results.merge(xw[["nfl_id", "pos_group", "display_name"]],
                            on="nfl_id", how="left")

B["combine"] = {
    "results":   rows(_cr, ["nfl_id", "display_name", "pos_group"] + DRILL_COLS,
                      name="combine_results"),
    "coverage":  coverage(_cr, "pos_group", DRILL_COLS, min_rows=10),
    "reported_n": [[c, int(combine_results[c].notna().sum())] for c in DRILL_COLS],
    "summary":   describe(combine_results, DRILL_COLS),
}

if "reps" in G:
    B["combine"]["reps_by_session"] = [
        {"session": str(k), "drills": int(v["drill_name"].nunique()),
         "athletes": int(v["nfl_id"].nunique()), "reps": int(len(v))}
        for k, v in reps.groupby("drill_type")]
    B["combine"]["reps_by_drill"] = [
        {"drill": str(k), "athletes": int(v["nfl_id"].nunique()), "reps": int(len(v)),
         "mean_span": round(float(v["rep_span_s" if "rep_span_s" in v else "duration"].mean()), 2),
         "mean_dist": round(float(v["total_dis"].mean()), 2),
         "mean_peak_s": round(float(v["max_s"].mean()), 2)}
        for k, v in reps.groupby("drill_name")]
    B["combine"]["rep_hist"] = {m: hist(reps[m]) for m in
                                ["duration", "total_dis", "max_s", "max_a"] if m in reps}
else:
    B["combine"]["reps_by_session"] = MISSING

if "cb" in G:
    _cbp = cb.merge(xw[["nfl_id", "pos_group"]], on="nfl_id", how="left")
    B["combine"]["peaks"] = rows(_cbp, ["nfl_id", "pos_group", "comb_peak_s", "f40_peak_s",
                                        "ran_40", "peak_drill", "comb_peak_accel",
                                        "comb_peak_decel"], name="cb")
    if "peak_drill" in _cbp:
        B["combine"]["peak_source"] = {
            "ran_40":    int(_cbp["ran_40"].sum()) if "ran_40" in _cbp else None,
            "not_40":    counts(_cbp.loc[~_cbp["ran_40"].astype(bool), "peak_drill"], top=8)
                         if "ran_40" in _cbp else []}
else:
    B["combine"]["peaks"] = MISSING

# sampled 40-yard speed traces, a few per position group
if "trk" in G:
    _f40 = trk[trk["drill_name"] == "FORTY_YARD_DASH"]
    if len(_f40):
        _pick = (_f40[["nfl_id"]].drop_duplicates()
                 .merge(xw[["nfl_id", "pos_group", "display_name"]], on="nfl_id", how="left")
                 .dropna(subset=["pos_group"])
                 .groupby("pos_group").head(3))
        tr_out = []
        for _, r in _pick.iterrows():
            d = _f40[(_f40["nfl_id"] == r["nfl_id"])]
            if d.empty:
                continue
            a = d["attempt"].iloc[0]
            d = d[d["attempt"] == a].sort_values("time")
            s = d["s"].to_numpy()[::2]                      # 10 Hz -> 5 Hz
            tr_out.append({"nfl_id": str(r["nfl_id"]), "name": str(r["display_name"]),
                           "pos": str(r["pos_group"]),
                           "s": [round(float(x), 2) for x in s]})
        B["combine"]["traces"] = tr_out
    else:
        B["combine"]["traces"] = []
else:
    B["combine"]["traces"] = MISSING


# ======================================================== 3 · GAME TRACKING ==
if "game_tracking" in G:
    B["game"] = {
        "frames":  int(len(game_tracking)),
        "players": int(game_tracking["nfl_id"].nunique()),
        "games":   int(game_tracking["game_id"].nunique()),
        "by_season": [[int(k), int(v)] for k, v in
                      game_tracking.groupby("season").size().items()],
        "game_types": list(G.get("GAME_TYPES", [])),
    }
    if "GT_RAW" in G:
        B["game"]["as_delivered"] = {
            "frames": int(GT_RAW["rows"]),
            "by_type": GT_RAW["by_type"], "games_by_type": GT_RAW["games_by_type"]}
else:
    B["game"] = {"_missing": True}

if "play" in G:
    B["game"].update({
        "plays": int(len(play)),
        "play_hist": {
            "peak_s":   hist(play["peak_s"], 44, 0, 11),
            "mean_s":   hist(play["mean_s"], 40),
            "dist":     hist(play["dist"], 40, 0, 120),
            "d_accel":  hist(play["d_accel"], 48, -12, 12),
            "d_decel":  hist(play["d_decel"], 48, -12, 12),
            "frames":   hist(play["frames"], 40, 0, 200),
            "max_ddir": hist(play["max_ddir"], 40, 0, 60),
            "cut_rate": hist(play["cut_rate"], 40, 0, 0.6),
        },
        "hi_speed_rate": round(float(play["hi_speed"].mean()), 4),
        "no_gated_rate": round(float((play["gated"] == 0).mean()), 4) if "gated" in play else None,
    })
    if "_kin_g" in G:
        B["game"]["kinematics"] = {k: _clean(v) for k, v in _kin_g.items()}
        B["game"]["settings"] = {k: G[k] for k in
                                 ["SMOOTH", "ACC_BOUND", "DT_MAX", "GATE_S", "GATE_DDIR",
                                  "CUT_DEG"] if k in G}

if isinstance(G.get("game"), pd.DataFrame):
    _gm = G["game"]
    B["game"]["panel"] = {
        "player_games": int(len(_gm)),
        "players": int(_gm["nfl_id"].nunique()),
        "median_plays": float(_gm["plays"].median()),
        "summary": describe(_gm, ["plays", "peak_s", "p75_peak_s", "peak_accel", "peak_decel",
                                  "max_ddir", "cut_rate", "max_v_lat", "min_v_fwd",
                                  "total_dist"]),
        "plays_hist": hist(_gm["plays"], 40, 0, 100),
    }

if "pm" in G:
    B["game"]["pm"] = {
        "rows": int(len(pm)),
        "players": int(pm["nfl_id"].nunique()),
        "by_pos": [{"pos": str(k), "games": int(len(v)),
                    "players": int(v["nfl_id"].nunique()),
                    "plays": round(float(v["plays"].mean()), 1),
                    "peak_s": round(float(v["peak_s"].mean()), 2)}
                   for k, v in pm.dropna(subset=["pos_group"]).groupby("pos_group")],
    }

if "gprof" in G:
    _ok = gprof[gprof["gp_ok"].fillna(False).astype(bool)]
    B["game"]["profile"] = {
        "n_ok": int(len(_ok)), "n_all": int(len(gprof)),
        "min_player_plays": int(G.get("MIN_PLAYER_PLAYS", 0)),
        "by_pos": [{"pos": str(k), "players": int(len(v)),
                    "plays_pg": round(float(v["plays_per_game"].mean()), 1),
                    "game_p75": round(float(v["g_speed_p75"].mean()), 2),
                    "game_max": round(float(v["g_max_mean"].mean()), 2),
                    "accel_p75": round(float(v["g_accel_p75"].mean()), 2),
                    "cut_rate": round(float(v["g_cut_rate"].mean()), 3)}
                   for k, v in _ok.groupby("pos_group")],
        "hist_p75": hist(_ok["g_speed_p75"], 36),
        "hist_max": hist(_ok["g_max_mean"], 36),
        "exposure": rows(G["GAME_EXPOSURE"]) if "GAME_EXPOSURE" in G else [],
        "role": [[str(a), str(b), int(n)] for (a, b), n in
                 gprof.dropna(subset=["pos_group", "primary_align"])
                   .groupby(["pos_group", "primary_align"]).size().items()],
    }

# games index + career outcomes are small enough to ship whole
B["games_index"] = rows(games, ["game_id", "season", "week", "season_type"], name="games")
B["career"] = rows(player_career.merge(xw[["nfl_id", "pos_group", "draft_year"]],
                                       on="nfl_id", how="left"), name="player_career")

# ============================================================ OUTCOME (§8) ==
if "career" in G and "MKT_TABLE" in G:
    _cv = career.dropna(subset=["value_over_draft"])
    B["outcome"] = {
        "through": int(G.get("OUTCOME_THROUGH", 0)),
        "chosen": str(G.get("VOD_CHOSEN", "")),
        "spec_setting": str(G.get("VOD_SPEC", "")),
        "specs": rows(MKT_TABLE),
        "calibration": rows(MKT_CAL) if "MKT_CAL" in G else [],
        "quintiles": rows(VOD_QUINT) if "VOD_QUINT" in G else [],
        "recon": G.get("RECON", {}),
        "by_class": [{"draft_year": int(k), "players": int(len(v)),
                      "seasons": int(v["seasons"].iloc[0]),
                      "per_season": round(float(v["snaps_per_szn"].mean()), 1)}
                     for k, v in career.groupby("draft_year")],
        "n_with_vod": int(len(_cv)),
        "n_udfa": int(career["draft_overall_pick"].isna().sum()),
        "honors": int(career["honor"].sum()),
        "vod_hist": hist(_cv["value_over_draft"], 40),
        "sps_hist": hist(career["snaps_per_szn"], 40, 0, 1100),
        "scatter": rows(_cv[[c for c in ["nfl_id", "display_name", "pos_group", "round_bin",
                                         "draft_round", "draft_year", "draft_overall_pick",
                                         "snaps_per_szn", "value_over_draft", "honor",
                                         "vod_quintile", "seasons", "career_snaps",
                                         "cohort_type", "reason", "games_played_w",
                                         "roster_weeks_w", "pct_time_lost_w", "pct_ir_w",
                                         "pct_scratch_w"]
                             if c in _cv]],
                        name="career scatter"),
        "curve": rows(G["MKT_CURVE"]) if "MKT_CURVE" in G else [],
    }
else:
    B["outcome"] = MISSING


# ======================================================= 9 · AVAILABILITY ===
def _deep(v):
    if isinstance(v, dict):
        return {str(k): _deep(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_deep(x) for x in v]
    return _clean(v)

if "AV" in G:
    B["availability"] = _deep(AV)
    _tlv = np.sort(PL["time_lost"].to_numpy(float))[::-1]
    _cum = np.r_[0, _tlv.cumsum() / max(_tlv.sum(), 1)]
    _ix  = np.linspace(0, len(_tlv), 101).round().astype(int)
    B["availability"]["lorenz"] = [[round(float(i / len(_tlv)), 4), round(float(_cum[i]), 4)]
                                   for i in _ix]
    B["availability"]["spell_hist"] = hist(spells["weeks"], 18, 0, 18)
    B["availability"]["mix_eps"] = [[str(p), str(t), int(n)] for (p, t), n in
                                    EP9.groupby(["pos_group", "tissue"]).size().items()]
    B["availability"]["sites_by_pos"] = [[str(p), str(b), int(n)] for (p, b), n in
                                         EP9.groupby(["pos_group", "body_part"]).size().items()]
    if G.get("LG") is not None:
        B["availability"]["league_mix"] = [[str(p), str(t), int(n)]
                                           for (p, t), n in LG.stack().items()]
else:
    B["availability"] = MISSING


# ========================================================= 10 · PREDICTION ===
if "RES10" in G:
    _cal = []
    for (o, win, pop, fs, mn), c in PRED_CAL.items():
        if c is None or pop != "pooled":
            continue
        _cal.append({"outcome": o, "window": win, "features": fs, "model": mn,
                     "intercept": c["intercept"], "slope": c["slope"], "brier": c["brier"],
                     "bins": c["bins"]})
    B["prediction"] = _deep({
        "primary": PRIMARY,
        "results": RES10[["outcome", "window", "population", "features", "model", "task", "n",
                          "events", "baseline", "baseline_raw", "score", "gain", "lo", "hi",
                          "p_one_sided", "p_holm", "holds", "beats_chance", "primary"]]
                   .to_dict("records"),
        "calibration": _cal,
        "importance": [{"outcome": RES10.at[i, "outcome"], "window": RES10.at[i, "window"],
                        "population": RES10.at[i, "population"], "model": RES10.at[i, "model"],
                        "features": RES10.at[i, "features"],
                        "top": [[k, float(v)] for k, v in s_.head(12).items()]}
                       for i, s_ in PRED_IMP.items()],
        "summary": PRED10_SUMMARY,
        "frame": {"combine_n": len(POP["combine"]), "game_n": len(POP["game"]),
                  "n_reported": len(COMB_REP), "n_tracked": len(COMB_TRK), "n_game": len(GAME1),
                  "min_plays": int(MIN_PLAYER_PLAYS)},
        "settings": {"repeats": N_REPEATS, "boot": N_BOOT, "perm": N_PERM_PRIMARY,
                     "boosting": GB_NAME, "models": {k: list(v) for k, v in MODELS.items()},
                     "tune_cv": G.get("TUNE_CV"), "grids": G.get("GRIDS", {}),
                     "tuning": G.get("TUNE10", [])},
        "skipped": [list(x) for x in SKIPPED],
    })
else:
    B["prediction"] = MISSING


# ====================================================== 11 · TRANSLATION ===
if "TR11" in G:
    _r4 = lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 4)
    _bey = BEYOND11.copy()
    _bey["slope"] = [CAL11[i]["slope"] if i in CAL11 else None for i in _bey.index]
    _bey["quartiles"] = [CAL11[i]["quartiles"] if i in CAL11 else [] for i in _bey.index]
    _bey["row"] = _bey.index
    _prod = []
    for r_, s_ in PROD_SETTINGS.items():
        d_ = PROD11[PROD11["role"] == r_]
        _prod.append({"role": r_, "players": int(len(d_)), "qualified": int(d_["qualified"].sum()),
                      "min": s_["min"], "k": s_["k"], "unit": s_["unit"],
                      "outcomes": [[o, PROD_LABEL[o]] for o in PROD_OUTCOMES[r_]]})
    _scr = SCREEN11.copy()
    if len(_scr):
        _scr = (_scr.sort_values("p").groupby(["role", "outcome"]).head(6))
    B["translation"] = _deep({
        "summary": TR11["summary"], "settings": TR11["settings"], "production": _prod,
        "targets": GAME_TARGETS,
        "translation": TRANS11.to_dict("records"),
        "speed": SPEED11.to_dict("records"),
        "speed_pairs": [[str(r.pos_group), _r4(r.c_z), _r4(r.g_z), str(r.display_name),
                         _r4(r.f40_peak_s), _r4(r.g_speed_p75)] for r in SPEED_PAIRS11.itertuples()],
        "draft": DRAFT11.to_dict("records"),
        "beyond": _bey.drop(columns=[]).to_dict("records"),
        "picks": [[int(r.row), str(r.display_name), str(r.pos_group), int(r.pick),
                   int(r.draft_year), _r4(r.pred), _r4(r.actual)] for r in PICKS11.itertuples()]
                 if len(PICKS11) else [],
        "screen": _scr.to_dict("records") if len(_scr) else [],
        "gap": GAP11.to_dict("records"),
        "lists": LISTS11.to_dict("records"),
    })
else:
    B["translation"] = MISSING


# ===================================================== 12 · NEXT WEEK ====
if "WK12" in G:
    _c12 = RES12[RES12["chosen"]].copy()
    _cols = [c for c in ["outcome", "label", "features", "model", "n_train", "n_test", "events_train",
                         "events_test", "cv_auc", "cv_logloss", "auc", "auc_lo", "auc_hi", "ap",
                         "ap_floor", "brier", "bss", "cal_slope", "cal_int", "step", "step_lo",
                         "step_hi", "step_p", "step_p_holm", "step_holds", "params"] if c in _c12]
    _samp = []
    for s_, d_ in F12.groupby("season"):
        row = {"season": int(s_), "weeks": int(len(d_)), "tracked": float(d_["plays"].notna().mean())}
        for y_ in OUT12:
            k_ = d_[y_].dropna(); row[y_] = [int(k_.sum()), int(len(k_))]
        _samp.append(row)
    B["weekly"] = _deep({
        "summary": WK12["summary"], "settings": WK12["settings"],
        "outcomes": OUT12, "ladder_sets": {k: len(v) for k, v in LADDER12.items()},
        "sample": _samp,
        "ladder": _c12[_cols].to_dict("records"),
        "all": RES12[["outcome", "features", "model", "chosen", "cv_auc", "auc", "ap", "bss",
                      "cal_slope"]].to_dict("records"),
        "strat": STRAT12,
        "deciles": {k: v.to_dict("records") for k, v in DEC12.items()},
        "calibration": {y_: PRED12[(y_, S_["lead"])]["cal"] for y_, S_ in STRAT12.items()},
        "importance": IMP12,
        "fresh": FRESH_RES12,
    })
else:
    B["weekly"] = MISSING


# ============================================== 13-16 · EXTENSIONS (Part IV) ====
_EXT_NEED = ["MOVE13", "RUNSCR13", "RES14", "RETURN15", "PRIMARY16"]
if all(k in G for k in _EXT_NEED):
    _l14 = RES14.copy()
    _l14["top10_capture"] = _l14["top10"].map(lambda d: d["capture"])
    _l14["top10_lift"] = _l14["top10"].map(lambda d: d["lift"])
    _l14 = _l14.drop(columns=["top10"])
    _rd_n = {pg: [int(RUND13.loc[RUND13["pos_group"] == pg, "qualified"].sum()),
                  int((RUND13["pos_group"] == pg).sum())] for pg in RD_POS}
    B["extensions"] = _deep({
        "settings": {"fwer_shuffles": N_FWER13, "min_n": MIN_N13, "run_min_snaps": RD_MIN, "k_games": K15,
                     "acute": ACUTE14, "chronic": CHRONIC14, "force_features": FORCE13},
        "features": FEATS13,
        "move": rows(MOVE13[["pos_group", "target", "label", "feature", "n", "rho", "p", "fwer_p",
                             "agree", "of", "holds", "force_proxy"]], name="MOVE13"),
        "prod": rows(PROD13[["role", "outcome", "label", "feature", "n", "rho", "p", "fwer_p", "holds"]]
                     if len(PROD13) else PROD13, name="PROD13"),
        "run_named": rows(NAMED13), "run_n": _rd_n, "run_labels": RD_LABEL,
        "run_screen": rows(RUNSCR13.sort_values("p").head(60), name="RUNSCR13"),
        "load": rows(_l14), "load_strat": STRAT14, "load_fresh": FRESH14,
        "load_sets": {k: len(v) for k, v in LADDER14.items()},
        "flag": rows(FLAG14.head(25)) if len(FLAG14) else [],
        "flag_week": [int(CUR), int(LAST_WK)],
        "ret": {"effects": rows(RETURN15), "splits": rows(SPLIT15), "curve": rows(CURVE15),
                "labels": MOVE15, "injury_cuts": int(CUTS15["injured"].sum()),
                "control_cuts": int((1 - CUTS15["injured"]).sum()),
                "players": int(CUTS15.loc[CUTS15["injured"] == 1, "gsis_id"].nunique())},
        "power": {"primary": PRIMARY16, "equiv": rows(EQUIV16), "auc": rows(POWER16), "corr": rows(CORR16)},
    })
else:
    B["extensions"] = MISSING


# ===================================================== 17-18 · SCREEN (Part V) ====
_SCR_NEED = ["SCREEN17", "CELLS17", "HINTS17", "META17", "INJ18"]
if all(k in G for k in _SCR_NEED) and len(SCREEN17):
    def _hrows(H):
        return [[str(r.pos_group), str(r.outcome), str(r.feature), int(r.n), round(float(r.rho), 3),
                 float(r.p), float(r.q), float(r.fwer_p), int(r.agree), int(r.of),
                 (None if pd.isna(r.rho_avail) else round(float(r.rho_avail), 3)), str(r.grade)]
                for r in H.itertuples()]
    _hf = lambda H: H[H["grade"] != ""].sort_values(["fwer_p", "p"]).head(150)
    _hm = []
    for _pg, _d in SCREEN17.groupby("pos_group"):
        _top = (_d.assign(a=_d["rho"].abs(), cluster=_d["cluster"].fillna(_d["feature"]))
                .sort_values("a", ascending=False).drop_duplicates("cluster").head(14)["feature"].tolist())
        _use = _d[_d["feature"].isin(_top)]
        _hm += [[_pg, str(r.outcome), str(r.feature), round(float(r.rho), 3), str(r.grade),
                 round(float(r.fwer_p), 3), int(r.agree), int(r.of), int(r.n)]
                for r in _use.itertuples()]
    _cl = lambda C: [[str(r.pos_group), str(r.outcome), int(r.n), int(r.tests), round(float(r.null_max95), 3)
                      if pd.notna(r.null_max95) else None, round(float(r.r_min80), 3), int(r.hits_p05),
                      round(float(r.expected_p05), 1), int(r.hits_q10), int(r.hits_fwer05)]
                     for r in C.itertuples()]
    _gd = SCREEN17[SCREEN17["grade"] != ""]
    B["screen"] = _deep({
        "settings": {"perm": N17_PERM, "min_n": MIN_N17, "min_events": MIN_EVENTS17,
                     "n_feats": len(FEATS17), "n_outcomes": len(OUTC17), "tests": int(len(SCREEN17))},
        "outcomes": [[str(r.outcome), str(r.label), str(r.role), str(r.direction)]
                     for r in META17.itertuples()],
        "mech": [[k, MECH17_LABEL[k]] for k in MECH17 if k in MECH17_LABEL],
        "hint_cols": ["pos", "outcome", "feature", "n", "rho", "p", "q", "fwer_p", "agree", "of",
                      "rho_avail", "grade"],
        "hints": _hrows(_hf(HINTS17)),
        "cells": _cl(CELLS17),
        "heat": _hm,
        "avail": {"graded": int(len(_gd)), "survive": int(_gd["survives_avail"].sum())},
        "inj": {"hints": _hrows(_hf(INJH18)), "cells": _cl(INJCELLS18),
                "outcomes": [[str(r.outcome), str(r.label)] for r in META18.itertuples()],
                "n_feats": len(FEATS18)},
    })
else:
    B["screen"] = MISSING


# ============================================================== 4 · PLAYS ===
PP_BLOCKS = {
    "context":   ["quarter", "down", "yards_to_go", "offense_formation",
                  "receiver_alignment", "play_direction", "in_motion_at_ball_snap"],
    "value":     ["expected_points", "expected_points_added",
                  "pre_snap_home_team_win_probability", "home_team_win_probability_added"],
    "coverage":  ["team_coverage_man_zone", "team_coverage_type",
                  "coverage_assignment", "coverage_assignment_at_snap"],
    "receiving": ["route_ran", "separation_at_pass_forward", "cushion",
                  "rec_yards", "yards_after_catch", "expected_yards_after_catch", "target"],
    "pass_pro":  ["dropback_duration", "pressure_allowed", "sack_allowed",
                  "pass_rushers_encountered", "peak_pressure_probability_allowed",
                  "extended_sack_allowed", "time_to_pressure_allowed"],
    "pass_rush": ["blitzing", "player_get_off", "sack", "unblocked_pressure",
                  "quick_pressure", "time_to_pressure", "time_to_qb_hurry"],
    "tackling":  ["tackle", "assist", "tackle_for_loss", "caused_forced_fumble",
                  "recovered_fumble", "fumble", "fumble_lost"],
}
PP_ALL = [c for b in PP_BLOCKS.values() for c in b if c in player_play.columns]

# same game types as the tracking file, so the Plays and Game tabs describe the same games
_PP_RAW = {"rows": int(len(player_play))}
if "season_type" in player_play.columns and "GAME_TYPES" in G:
    _PP_RAW["by_type"] = {str(k): int(v) for k, v in player_play["season_type"].value_counts().items()}
    _pp = player_play[player_play["season_type"].isin(GAME_TYPES)]
else:
    _pp = player_play
_PP_COLS = [c for c in player_play.columns if c != "season_type"]   # the file's own columns

B["plays"] = {
    "as_delivered": _PP_RAW,
    "game_types": list(G.get("GAME_TYPES", [])) if "season_type" in _pp.columns else [],
    "rows":    int(len(_pp)),
    "cols":    int(len(_PP_COLS)),
    "players": int(_pp["nfl_id"].nunique()),
    "games":   int(_pp["game_id"].nunique()),
    "blocks":  {k: [c for c in v if c in _pp.columns] for k, v in PP_BLOCKS.items()},
    "nonnull": [[c, int(_pp[c].notna().sum()),
                 round(float(_pp[c].notna().mean()), 4),
                 int(_pp[c].nunique())] for c in _PP_COLS],
    # the headline panel: which metrics exist for which alignment
    "coverage": coverage(_pp, "lined_up_position", PP_ALL, min_rows=200),
    "by_position": counts(_pp["lined_up_position"]),
    "dist": {
        "down":        counts(_pp["down"]),
        "quarter":     counts(_pp["quarter"]),
        "formation":   counts(_pp["offense_formation"]),
        "alignment":   counts(_pp["receiver_alignment"], top=10),
        "man_zone":    counts(_pp["team_coverage_man_zone"]),
        "cover_type":  counts(_pp["team_coverage_type"]),
        "route":       counts(_pp["route_ran"].dropna()),      # routes only exist on receiving snaps
        "pass_result": counts(_pp["pass_result"]),
        "assignment":  counts(_pp["coverage_assignment"].dropna(), top=12),   # defenders only
    },
    "hist": {
        "epa":         hist(_pp["expected_points_added"], 48, -8, 8),
        "ep":          hist(_pp["expected_points"], 40),
        "wp":          hist(_pp["pre_snap_home_team_win_probability"], 40, 0, 1),
        "yards":       hist(_pp["yards_gained"], 48, -15, 45),
        "separation":  hist(_pp["separation_at_pass_forward"], 40, 0, 15),
        "cushion":     hist(_pp["cushion"], 40, 0, 15),
        "dropback":    hist(_pp["dropback_duration"], 40, 0, 8),
        "get_off":     hist(_pp["player_get_off"], 40, 0, 2),
        "pass_length": hist(_pp["pass_length"], 40, -10, 60),
    },
    "summary": describe(_pp, [c for c in PP_ALL
                                      if pd.api.types.is_numeric_dtype(_pp[c])]),
}


# ============================================= 5 · INJURY AND AVAILABILITY ==
_ledger = {"attributed": int(len(att_w)), "carry_over": int(len(car_w)),
           "unattributed": int(len(una_w))}
_ledger["total"] = sum(_ledger.values())
_ledger["pct_reported"] = round(_ledger["attributed"] / _ledger["total"], 4)
_ledger["pct_known"] = round((_ledger["attributed"] + _ledger["carry_over"])
                             / _ledger["total"], 4)

_oc_rows = outcomes_full
if "career" in G:
    _oc_rows = _oc_rows.merge(
        career[[c for c in ["nfl_id", "snaps_per_szn", "value_over_draft", "honor",
                            "pct_ir_w", "pct_scratch_w"] if c in career]],
        on="nfl_id", how="left", validate="1:1")
if "gprof" in G:
    _oc_rows = _oc_rows.merge(gprof[["nfl_id", "primary_align", "g_speed_p75"]],
                              on="nfl_id", how="left", validate="1:1")
if "cb" in G:
    _oc_rows = _oc_rows.merge(cb[["nfl_id", "f40_peak_s"]],
                              on="nfl_id", how="left", validate="1:1")

B["injury"] = {
    "ledger": _ledger,
    "states": counts(tl["state"], order=["0_not_active"] + list(STATES)),
    "state_defs": {
        "0_not_active":    "practice squad, cut, or otherwise off the active roster",
        "1_clean_played":  "active, no designation, took a snap",
        "2_clean_scratch": "active, no designation, did not play — a coaching decision",
        "3_report_played": "on the injury report and played anyway",
        "4_report_scratch":"on the injury report for a body part and did not play",
        "5_on_IR":         "injured reserve",
        "6_other_scratch": "illness or personal matter — medical, not coaching",
    },
    "funnel": {
        "report_weeks": int(len(cohort_inj)),
        "with_status":  int(cohort_inj["report_status"].notna().sum()),
        "with_part":    int(cohort_inj["body_part"].notna().sum()),
        "msk":          int(cohort_inj["is_msk"].sum()),
    },
    "body_parts": counts(cohort_inj.loc[cohort_inj["is_msk"], "body_part"]),
    "tissue": [{"tissue": str(k), "episodes": int(len(v)),
                "players": int(v["gsis_id"].nunique()),
                "games_missed": int(v["games_missed_total"].sum()),
                "mean_missed": round(float(v["games_missed_total"].mean()), 2)}
               for k, v in ep_all.groupby("tissue")],
    "episodes": rows(episodes, ["gsis_id", "body_part", "season", "first_week",
                                "report_weeks", "games_missed", "ir_weeks",
                                "games_missed_total", "ever_out",
                                "next_season_ir_weeks"], name="episodes"),
    "episode_hist": {
        "report_weeks": hist(episodes["report_weeks"], 8, 0, 8),
        "missed_total": hist(episodes["games_missed_total"], 18, 0, 18),
    },
    "outcomes": rows(_oc_rows,
                     ["nfl_id", "gsis_id", "display_name", "pos_group", "round_bin",
                      "draft_year", "draft_overall_pick", "cohort_type", "reason",
                      "games_played", "active_weeks", "time_lost", "snaps", "pct_time_lost",
                      "pct_ir", "pct_scratch", "avail_rate", "snaps_per_szn",
                      "value_over_draft", "honor", "pct_ir_w", "pct_scratch_w",
                      "primary_align", "g_speed_p75", "f40_peak_s"] + list(STATES),
                     name="outcomes_full"),
    "weekly_coverage": [[int(s), int(w), int(n)] for (s, w), n in
                        snaps_c.query("game_type == 'REG'")
                        .groupby(["season", "week"]).size().items()],
    "report_by_season": [{"season": int(k),
                          "rows": int(len(v)),
                          "players": int(v["gsis_id"].nunique())}
                         for k, v in cohort_inj.groupby("season")],
}

# per-player attribution, straight from the sets §3d partitioned. the page must
# not re-derive these: att_w / car_w / una_w are the authoritative assignment.
from collections import Counter
_att_by = Counter(g for g, _ in att_w)
_car_by = Counter(g for g, _ in car_w)
_una_by = Counter(g for g, _ in una_w)
_lead_by = G.get("LEAD_BY_PLAYER", {})
B["injury"]["attribution"] = {
    g: {"att": int(_att_by.get(g, 0)),
        "car": int(_car_by.get(g, 0)),
        "una": int(_una_by.get(g, 0)),
        "lead": int(_lead_by.get(g, 0))}
    for g in set(_att_by) | set(_car_by) | set(_una_by)
}
if "LEDGER_LEAD" in G:
    B["injury"]["ledger_ir_lead"] = {k: int(v) for k, v in LEDGER_LEAD.items()}

# the weekly timeline is 19k rows — under the cap, ships whole for the state strip
B["injury"]["timeline"] = rows(
    tl, ["nfl_id", "season", "week", "t", "status", "state", "played", "on_ir"],
    name="tl")


# ================================================================= WRITE ====
_payload = json.dumps(B, ensure_ascii=False, separators=(",", ":"))
_out = OUT_DIR / "data.js"
_out.write_text("window.APP_DATA = " + _payload + ";\n", encoding="utf-8")

_mb = len(_payload) / 1_048_576
print(f"\nwrote {_out.resolve()}  ({_mb:.2f} MB)")
for k in ["sources", "cohort", "combine", "game", "plays", "outcome", "availability",
          "prediction", "translation", "weekly", "injury", "extensions", "screen"]:
    v = B.get(k)
    mark = "MISSING" if isinstance(v, dict) and v.get("_missing") else "ok"
    n = len(json.dumps(v)) / 1_048_576
    print(f"  {k:<10} {mark:<8} {n:5.2f} MB")
if _mb > 12:
    print("\n  WARNING: over 12 MB. Trim a rows() call or raise the binning.")


# ------------------------------------------------- standalone single file --
_src_html = OUT_DIR / "index.html"
if not _src_html.exists():           # next to the notebook, or where the zip usually lands
    import shutil
    _H = Path.home()
    for _c in [Path("index.html"), _H/"Desktop"/"BDB2027_SAL606"/"index.html",
               _H/"Downloads"/"BDB2027_SAL606"/"index.html", _H/"Documents"/"BDB2027_SAL606"/"index.html",
               _H/"Desktop"/"index.html", _H/"Downloads"/"index.html"]:
        if _c.exists():
            shutil.copy(_c, _src_html); print(f"\n  copied index.html from {_c} into {OUT_DIR}"); break
if not _src_html.exists():
    print(f"\n  index.html not found in {OUT_DIR} \u2014 data.js is written, but the")
    print( "  standalone build was skipped. Put index.html there and re-run this cell.")
else:
    _html = _src_html.read_text(encoding="utf-8")
    _tag  = '<script src="data.js"></script>'
    if _html.count(_tag) != 1:
        print("\n  index.html has no <script src=\"data.js\"> tag \u2014 standalone skipped.")
    else:
        _safe = _payload.replace("</script", "<\\/script")
        _solo = _html.replace(_tag, "<script>window.APP_DATA = " + _safe + ";</script>")
        _dest = OUT_DIR / "combine_report.html"
        _dest.write_text(_solo, encoding="utf-8")
        print(f"\nstandalone  {_dest.resolve()}  ({len(_solo)/1_048_576:.1f} MB)")
