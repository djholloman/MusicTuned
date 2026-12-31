# Music Tuned (GitHub Pages)
1. `data.json` is the default dataset, already built from your CSVs. To rebuild it, add `count_data.csv` and `song_data.csv` here and run `python build_data.py`.
2. Upload these files to the root of a repo. Don't upload the CSVs.
3. Settings > Pages > Deploy from a branch > `main`, `/ (root)`.

Test locally with `python -m http.server`, then open http://localhost:8000.

## Differences from the notebook
- Both activity filters (90+ songs per user, 120+ listeners per song) are applied. In the notebook, the `play_count <= 5` cell drops the song filter.
- KNN models use the grid-search settings. The notebook searched for them but did not apply them.
- "Most popular" sorts by average play count; `top_n_songs` did not sort or limit to n.
- Models train on all the data, in JavaScript, so scores will not match Surprise exactly.
- `analysis.html` holds the notebook narrative, code, charts and saved outputs. Metrics and grid search are not re-run in the browser.
