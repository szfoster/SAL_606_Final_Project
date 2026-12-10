# The Combine Measures the Wrong Thing — SAL 606 · NFL Big Data Bowl 2027

Zach Spaulding · Shaelyn Rix · Jacob Van Duynhoven · Zach Foster

**Live page:** https://szfoster.github.io/SAL_606_Final_Project/

## Files

| File | What it is |
|---|---|
| `bdb2027_page_build.ipynb` | Master notebook, sections 1–18 plus the export |
| `index.html` | The page |
| `data.js` | Page data, written by the notebook |
| `export_bundle.py` | The export cell as a standalone script |
| `requirements.txt` | Python packages |

## Data

The notebook needs these files in one folder:

```
players.csv              combine_results.csv      combine_tracking.csv
games.csv                player_play.csv          player_career_successes.csv
game_tracking_2023.csv   game_tracking_2024.csv   game_tracking_2025.csv
```

It looks in `BDB_DATA`, then `./data`, then the shared OneDrive folder `NFL Big Data Bowl - 2027`.

```bash
export BDB_DATA="/path/to/NFL Big Data Bowl - 2027"        # Mac / Linux
setx BDB_DATA "C:\path\to\NFL Big Data Bowl - 2027"        # Windows
```

Injury reports, rosters, snap counts and schedules come from nflverse (`nflreadpy`). The first run needs internet.

## Run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab bdb2027_page_build.ipynb
```

Run All Cells in one kernel. About 16 GB of RAM and 1–2.5 hours on a laptop.
The last cells write `data.js` and `combine_report.html` to the data folder and open the report.

## Notebook sections

| Sections | Content |
|---|---|
| 1–8 | Data load, combine and game tracking, plays, injury, career outcome |
| 9 | Availability |
| 10 | Injury prediction |
| 11 | Combine to game translation |
| 12 | Next-week injury risk |
| 13–16 | Extensions: what to measure, load, return from injury, power |
| 17–18 | Screen: every measure against every outcome, injury screen |

## Page

- **Data:** sources, combine, game, plays, injury, outcomes
- **Model:** methods and model specifications
- **Findings:** availability, prediction, translation, next week, extensions, screen
- **Slides:** 30 slides. Arrow keys to move, F to present
