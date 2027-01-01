# Music Tuned

A music recommendation system built on listening data from the Million Song Dataset. It compares several ways of predicting what a listener will want to hear next, and includes a browser demo.

**[Live demo](https://djholloman.github.io/MusicTuned/)** · **[Project report (PDF)](project_report.pdf)** · **[Notebook](music_rec_system.ipynb)**

## The problem

Streaming services keep listeners engaged by surfacing songs they haven’t heard but are likely to enjoy. This project uses play counts as a signal of preference and ranks unplayed songs for each listener.

## Approaches

| Method | How it recommends |
| --- | --- |
| Popularity | Songs with the highest average play count |
| User-user collaborative filtering | Songs played by listeners with similar habits |
| Item-item collaborative filtering | Songs similar to those the listener already plays |
| Matrix factorization (SVD) | Latent factors learned from play counts |
| Co-clustering | Groups listeners and songs together |
| Content-based | TF-IDF similarity of title, album and artist |

## Results

Saved results from the Python notebook:

| Model | RMSE | Precision@30 | Recall@30 | F1@30 |
| --- | --- | --- | --- | --- |
| SVD (tuned) | **1.022** | **0.405** | 0.550 | 0.466 |
| Item-item | 1.090 | 0.402 | 0.556 | 0.467 |
| Co-clustering | 1.091 | n/a | n/a | n/a |
| User-user | 1.185 | 0.395 | **0.621** | **0.483** |

SVD predicts play counts most accurately and has slightly the highest precision. User-user filtering finds more of the relevant songs (recall) and has the best F1. Which to prefer depends on whether accuracy or coverage matters more.

**Caveats:** these runs did not retain the 120-listener song filter, and the tuned similarity settings for the two KNN models were not applied. Co-clustering precision and recall were not saved.

## Browser demo

The demo is a static site with no server. It reimplements the methods in JavaScript and runs them in your browser.

Its data is filtered to listeners with at least 90 songs, then songs with at least 120 of those listeners, then play counts of 5 or less: **3,155 listeners, 563 songs and 117,876 play records**. It applies both filters and the tuned KNN settings, so its predictions differ from the notebook’s. The scores above do not measure the demo.

### Run locally

```bash
git clone https://github.com/djholloman/MusicTuned.git
cd MusicTuned
python -m http.server
```

Then open <http://localhost:8000>.

### Rebuild the data

Place `count_data.csv` and `song_data.csv` (not included) in the project folder, then run:

```bash
pip install pandas
python build_data.py
```

## Repository

| File | Contents |
| --- | --- |
| `music_rec_system.ipynb`, `.html` | Analysis notebook and its HTML export |
| `MusicTunedNotebook_11.24.2026.py` | Script version of the notebook |
| `project_report.pdf`, `.doc` | Written report |
| `music_recommendation_report.png` | Report graphic |
| `index.html`, `style.css`, `app.js` | Demo interface |
| `recommender.js` | Recommendation algorithms |
| `data.json`, `build_data.py` | Demo dataset and the script that builds it |
| `analysis.html` | Web view of the analysis |

## Built with

Python, pandas, scikit-surprise and Jupyter for the analysis; plain HTML, CSS and JavaScript for the demo.

## Author

Daniel Holloman · [GitHub](https://github.com/djholloman)
