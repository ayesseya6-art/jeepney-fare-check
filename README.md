# Jeepney Fare Check

The rider app lives in [docs/index.html](docs/index.html). It estimates fares for
air-conditioned modern and electric jeepneys and compares a driver's price
when one is entered. The app runs in the browser without a backend or login.

## Open the app

Open `docs/index.html` in a browser for a quick local run. To test installation
and offline loading, serve the folder from localhost:

```sh
python -m http.server 8000 --directory docs --bind 127.0.0.1
```

Open <http://localhost:8000>. For phones, publish the `docs/` folder with an
HTTPS static host. GitHub Pages supports this folder directly. Android
Chromium browsers can show **Install app** when eligible. On iPhone, use
Safari's **Share → Add to Home Screen**. Once the app has loaded and cached,
the fare checker works offline. The linked fare guide still requires internet.

## Fare and route data

The estimator uses the [LTFRB general fare guide for air-conditioned modern
and electric PUJs](https://drive.google.com/file/d/1xBNN-_KPeCwPeeYd4cAx1UtB2wMbA9NO/view)
effective September 28, 2026. Fares start at ₱17.00 for the first 4 km,
with ₱2.40 per additional kilometer before rounding. Eligible students,
seniors, and PWDs receive 20% off. The app estimates against the nearest
whole-kilometer row and rounds the fare to the nearest ₱0.25. Use the fare
matrix posted in your vehicle to confirm the applicable route fare.

The Bayan–LPU-C option uses simulated stop distances from the repository's
research prototype. Enter a measured road distance for real rides.

## Original research prototype

`app.py` is the original Streamlit demo for **traditional jeepneys**.
The supplied model, metrics, confusion matrix, and test predictions are
included under `research/`. They come from simulated traditional-jeepney
trips. Passenger-facing e-jeepney estimates use the fare guide.

From the project directory, use Python 3.12:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```


## Illustration

`docs/jeepney.webp` was generated with the built-in ImageGen tool.

> Asset for an e-jeepney fare checker, landscape 3:2 editorial transit illustration with a recognizable modern Filipino electric jeepney, a compact low-floor boxy modern public utility minibus (not a vintage jeep), front three-quarter facing left, muted green and cream livery. Single vehicle on a quiet clean streetscape in Cavite, with simplified concrete street and a little tropical greenery. Restrained Philippine contemporary transit-poster aesthetic, clear graphic silhouettes, subtle screenprinted texture, muted forest and sage green, charcoal and warm pale cream. Daytime. Vehicle fills frame but stays clear of all edges. No lettering, no numerals, no watermarks, no people, no signage, no UI.
