# TOPO LAB — neuronale Betti-Maschine

Interaktives Labor für Topologie-Learning: Du definierst Punktwolken aus
parametrischen Formen (Kreise, Kugeln, Tori, n-Tori, Zylinder, Knoten,
Möbiusbänder), kombinierst beliebig viele Instanzen und trainierst live ein
dichtes neuronales Netz auf die analytisch exakten Betti-Zahlen
`(b₀, b₁, b₂)`.

Alles läuft lokal im Browser: 3D-Punktwolke, Loss-Kurve, Betti-Vergleich,
Architektur und Metriken aktualisieren sich während des Trainings.

## Schnellstart

```bash
python3 run.py
```

Beim ersten Start passiert automatisch:

1. `uv` wird gefunden (oder lokal installiert).
2. Eine Python-3.12-Umgebung wird in `.venv/` erstellt.
3. Laufzeit-Abhängigkeiten werden aus `requirements.txt` installiert (kein
   lokales Paket-Build nötig); zusätzlich wird ein CPU-PyTorch-Wheel versucht.
4. Der Prozess re-executed sich unsichtbar in die verwaltete Umgebung und
   startet den Server auf <http://127.0.0.1:8000>.

Falls bereits eine unvollständige `.venv` herumliegt, wird sie automatisch
ersetzt. `uv` läuft mit `--no-project`/`--no-config`, und die App wird aus dem
Quellverzeichnis gestartet; fremde oder kaputte Parent-`pyproject.toml`-Dateien
blockieren den Start dadurch nicht.

Nützliche Flags:

```bash
python3 run.py --port 8123
python3 run.py --host 0.0.0.0 --no-browser
python3 run.py --check
```

## Was die App kann

- **Formen kombinieren**: z. B. `3× Kreis` + `1× Torus`, oder Ranges wie
  `1–3× S¹`, `2× S²`, `5× Zylinder`. Pro Zeile lassen sich Anzahl, Größe und
  Oberfläche/Volumen einstellen.
- **Auto-Mix**: Bei aktivierter Option wird pro Probe zufällig aus den
  gelisteten Kompositionszeilen gezogen; Anzahlen und Größen variieren innerhalb
  der eingestellten Ranges. Mehr Zeilen ⇒ mehr Vielfalt.
- **Analytische Ground Truth**: Jede Instanz trägt ihre exakten Betti-Zahlen
  bei; bei disjunkten Instanzen ist die Union additiv.
  - `S¹`: `(1,1,0)`, `S²`-Oberfläche: `(1,0,1)`, Vollkugel: `(1,0,0)`
  - `T²`-Oberfläche: `(1,2,1)`, Volltorus: `(1,1,0)`
  - `n-Torus`-Oberfläche: `(1,n,C(n,2))`; in 3D sind `n ≤ 2` eingebettet.
  - Zwei disjunkte Tori: `(2,4,2)`.
- **Topologie-erhaltende Augmentierung**: Rotation, Skalierung, Rauschen und
  glatte Diffeomorphismen (Lipschitz-Konstante < 1), die lokale Struktur
  verzerren, ohne die Betti-Zahlen zu ändern.
- **Netz konfigurieren**: Standard ist ein **DeepSets**-Encoder (gemeinsames
  denses Netz pro Punkt, mean+max-Pooling, danach ein konfigurierbarer Dense-
  Head) – permutationsinvariant und deutlich robuster als flaches Ausrollen.
  Alternativ `Flach (MLP)` über alle `N*3` Koordinaten. Layer-Anzahl und Breite
  des Heads als Range (pro Run gezogen) oder manuell; Aktivierungen `relu`,
  `leaky_relu`, `tanh`, `gelu`, `silu`, `sigmoid`, `sin`.
- **Live-Training**: Loss, Validierungs-Loss, MAE, Exact-Match, Steps/s,
  Parameterzahl, Architektur und drehbare 3D-Punktwolke.
- **Backends**: PyTorch CPU, falls verfügbar; sonst ein portables
  NumPy-Autograd-Backend (identische Schnittstelle, z. B. auf Alpine/musl).

## Trainingshinweise

- Exakte Anzahlen (z. B. `2× T²`) lernen sehr schnell und präzise: in lokalen
  Tests nach ~150 Steps bei `N=128–256`, Batch 32 und DeepSets etwa 95–100 %
  Exact-Match auf frischen Proben.
- Ranges und Auto-Mix sind bewusst explorativ. Variierende Anzahlen mehrerer
  Typen sind ein deutlich schwereres Lernziel und brauchen mehr Steps,
  Kapazität und ggf. mehr Punkte pro Wolke.
- NumPy-Fallback ist funktional, aber langsamer als PyTorch CPU. Für lange
  Läufe lohnt sich der glibc-Container.
- Tests: `python3 -m unittest discover -s tests -v` (im venv).

## Topologie-Hinweis

Punktwolken sind endliche Mengen und haben streng genommen immer `b₀ = N`.
Gemeint ist hier die Topologie der **zugrundeliegenden parametrischen Form**,
aus der die Punkte gesampelt werden. Die Betti-Zahlen werden deshalb aus der
Shape-Definition berechnet, nicht aus einer persistenten Homologie der
endlichen Punktmenge.

## PyTorch / Container

Diese Umgebung ist Alpine/musl; dafür existieren keine offiziellen
PyTorch-Wheels. Ein mitgeliefertes `Dockerfile` nutzt deshalb
`python:3.12-slim` (glibc) und installiert PyTorch CPU vor:

```bash
docker build -t topo-lab .
docker run --rm -p 8000:8000 topo-lab
```

Benötigt werden: glibc-Basis (Debian/Ubuntu), Python 3.12, `uv`, ca. 2 GB
Platz, Netzwerkzugriff auf PyPI und `download.pytorch.org`, Port 8000.
Ohne PyTorch startet die App automatisch mit dem NumPy-Backend.

## Projektstruktur

```
run.py              Bootstrap (uv), Self-Re-Exec, Serverstart
requirements.txt    Laufzeit-Abhängigkeiten (uv pip install -r)
app/config.py       Pydantic-Konfiguration & Validierung
app/shapes.py       parametrische Formen, Sampling, exakte Betti-Zahlen
app/nn.py           DeepSets/Flach, PyTorch- und NumPy-Backend, Adam/AdamW/SGD
app/trainer.py      Live-Trainingssession, Snapshots, Validierung
app/main.py         FastAPI-REST + WebSocket-Stream
app/static/         Dark-Neon-UI, Three.js-Viewer, Canvas-Charts
tests/              Topologie-, Sampling- und Backend-Tests
```
