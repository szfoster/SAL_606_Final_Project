# The Combine Measures the Wrong Thing — SAL 606 · NFL Big Data Bowl 2027

Zach Spaulding · Shaelyn Rix · Jacob Van Duynhoven · Zach Foster

One notebook builds everything: the data layers, the claims (sections 9–12), the exploratory extensions (13–16) and the screen (17–18), and the
interactive page. Run it top to bottom; the last two cells write the page and open it.

## Page Link: https://szfoster.github.io/SAL_606_Final_Project/

## What's in this folder

| File | What it is |
|---|---|
| `bdb2027_page_build.ipynb` | The master notebook, Parts I–III (sections 1–12) plus the export |
| `index.html` | The page template with no data. It needs a `data.js` next to it, which the notebook writes |
| `export_bundle.py` | The export cell as a standalone script, the same code as the notebook's export |
| `requirements.txt` | Python packages |

To view results without running anything, open `combine_report.html` from the data folder of
someone who has run the notebook. It is one file with the data built in.

The report contains competition data. Share it inside the group only; don't post it or commit it.

## 1 · Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2 · Point it at the data

The notebook needs these files in one folder:

```
players.csv              combine_results.csv      combine_tracking.csv
games.csv                player_play.csv          player_career_successes.csv
game_tracking_2023.csv   game_tracking_2024.csv   game_tracking_2025.csv
```

It looks for them in this order and uses the first folder that holds `players.csv`:

1. the folder in the `BDB_DATA` environment variable
2. `./data` next to the notebook
3. the shared OneDrive folder `NFL Big Data Bowl - 2027` (Mac and Windows default locations)

Easiest options are to set the variable before you start Jupyter, or to copy the files into `./data`:

```bash
export BDB_DATA="/path/to/NFL Big Data Bowl - 2027"        # Mac / Linux
setx BDB_DATA "C:\path\to\NFL Big Data Bowl - 2027"        # Windows (then reopen the terminal)
```

Injury reports, rosters, snap counts and schedules come from nflverse through `nflreadpy`,
so the first run needs internet. They are cached in `~/nflverse_cache` after that.

## 3 · Run

```bash
jupyter lab bdb2027_page_build.ipynb
```

Then **Run → Run All Cells**, all in one kernel. You need about 16 GB of RAM because
the game tracking is about 22M frames.

Rough runtime on a laptop:

| Part | Time |
|---|---|
| Sections 1–8 (load, tracking, outcome) | 5–10 min |
| Section 9 availability | ~1 min |
| Section 10 prediction (tuned, primary test refits 100×) | 30–60 min, longer without XGBoost |
| Section 11 translation (2,000 shuffles per correlation) | 5–10 min |
| Section 12 next week (tuned, 1,000 player resamples) | 5–15 min |
| Sections 13–16 extensions | 10–20 min |
| Sections 17–18 screen | 5–15 min |

To do a quick pass first, lower the budgets: `N_PERM_PRIMARY`, `N_REPEATS` and `GRIDS` (section 10 engine cell),
`N_PERM11`, `N_BOOT11` and `N_FWER11` (sections 11b and 11c), and `N_BOOT12` and `GRIDS12` (section 12b), `N_FWER13` (13a) and `N17_PERM` (17b). The final numbers should
come from the defaults.

## 4 · The page

The export cell writes two files into the data folder:

- `data.js`, the data bundle that `index.html` reads
- `combine_report.html`, a single file with the data inlined, which opens anywhere with no server

The last cell opens `combine_report.html` in your browser. If `index.html` isn't in the
data folder yet, the export copies it from this folder.

Sections:

- **Data:** sources, combine, game, plays, injury, outcomes.
- **Model:** the methods page. Every model step and model family is specified and explained, along with the metrics and tests used to judge them.
- **Findings:** Availability, Prediction, Translation, Next week, Extensions, Screen.
- **Slides:** 30 slides. Use the arrow keys, or press F to present. Every number on a slide is read
  from the bundle, and each slide links to the page section it summarizes.

**Keep it private.** `data.js` and `combine_report.html` contain competition data, so don't
post them publicly or commit them to the repo.

## Notes

- Undrafted players sit at pick 260 in section 11 (Jacob's convention). The section 11 snap minimums and
  shrinkage strengths are his, and are named at the top of 11a.
- Section 12 uses the weekly notebook's chronological split: train on 2023–24, score on 2025.
  2026 has no tracking, so it gets a workload-only check.
- Bust and hit cutoffs are deliberately not defined anywhere in the build.
