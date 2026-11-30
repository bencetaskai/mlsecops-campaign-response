# dvc-storage

Read-only public storage of the DVC remote `public` (see `.dvc/config` on `main`). It holds DVC's content-addressed
cache files only, at the paths DVC expects (`files/md5/<first two hex digits>/<rest of the md5>`); nothing here is
read by Git users directly.

On a clean clone of `main`:

```powershell
dvc pull -r public data/raw/marketing_campaign.csv.dvc
```

DVC fetches the file through https://raw.githubusercontent.com and checks it against the md5 recorded in
`data/raw/marketing_campaign.csv.dvc`.

The data is the Kaggle dataset *Customer Personality Analysis* by Akash Patel, licensed CC0 (public domain).
