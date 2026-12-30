"""Run once: python build_data.py  (needs count_data.csv and song_data.csv here; pip install pandas)"""
import json
import pandas as pd

df = pd.read_csv("count_data.csv").merge(
    pd.read_csv("song_data.csv").drop_duplicates("song_id"), on="song_id", how="left")
for col in ("user_id", "song_id"):  # same numbering as LabelEncoder
    df[col] = pd.factorize(df[col], sort=True)[0]
df = df[df.groupby("user_id")["song_id"].transform("size") >= 90]
df = df[df.groupby("song_id")["user_id"].transform("size") >= 120]
df = df[df["play_count"] <= 5]

songs = df.drop_duplicates("song_id").sort_values("song_id").fillna({"title": "", "release": "", "artist_name": "", "year": 0})
users = sorted(df["user_id"].unique().tolist())
si = {s: n for n, s in enumerate(songs["song_id"])}
ui = {u: n for n, u in enumerate(users)}
out = {
    "songs": [[int(r.song_id), str(r.title), str(r.release), str(r.artist_name), int(r.year)] for r in songs.itertuples()],
    "users": users,
    "plays": [[ui[u], si[s], int(c)] for u, s, c in zip(df.user_id, df.song_id, df.play_count)],
}
with open("data.json", "w", encoding="utf-8") as f:
    json.dump(out, f, separators=(",", ":"))
print(len(users), "listeners,", len(songs), "songs,", len(df), "plays")
