# TOPO LAB — neuronale Betti-Maschine

Interaktives Labor für Topologie-Learning: Du definierst Punktwolken aus
parametrischen Formen (Kreise, Kugeln, Tori, n-Tori, Zylinder, Knoten,
Möbiusbänder, verschlungene Tori, Hosenflächen, Genusflächen, Torusknoten),
kombinierst beliebig viele Instanzen und trainierst live ein
dichtes neuronales Netz auf die analytisch exakten Betti-Zahlen
`(b₀, b₁, b₂)`.

Alles läuft lokal im Browser: fokussierte 3D-Punktwolke, Batch-Galerie mit
allen Beispielen, Loss-Kurve, Betti-Vergleich, Architektur und Metriken
aktualisieren sich während des Trainings. Der Terminal-Startbildschirm wird
mit `rich` gerendert.

## Schnellstart

```bash
python3 run.py
```

Beim ersten Start passiert automatisch:

1. `uv` wird gefunden (oder lokal installiert).
2. Eine persistente uv-Umgebung wird unter
   `~/.cache/topolab/venv-3.12` erstellt (oder `TOPOLAB_VENV`, falls gesetzt).
   Eine funktionierende vorhandene `.venv` wird weiterverwendet.
3. Laufzeit-Abhängigkeiten werden nur beim ersten Start (oder nach einer
   Änderung von `requirements.txt`) aus `requirements.txt` synchronisiert;
   zusätzlich wird ein CPU-PyTorch-Wheel einmalig über den uv-Cache installiert.
   Danach schreibt `run.py` einen kleinen Stamp in die Umgebung
   (`<venv>/.topolab-deps.json`). Solange Requirements, Python-Pfad und
   torch/ripser-Status passen, startet jeder weitere Lauf ohne uv-Sync.
4. Der Prozess re-executed sich unsichtbar in die verwaltete Umgebung und
   startet den Server auf <http://127.0.0.1:8000>.

Erzwungener Neu-Sync: `.topolab-deps.json` in der verwendeten Umgebung
löschen. Der Stamp wird nach dem nächsten erfolgreichen Setup neu erzeugt.

`run.py` nutzt standardmäßig eine **persistente uv-Umgebung außerhalb des
Repos**, damit PyTorch nicht bei jedem Start neu installiert wird:
`~/.cache/topolab/venv-3.12`. Eine vorhandene, funktionierende `.venv` wird
weiterverwendet; nur wenn sie kaputt ist, wird auf die persistente Umgebung
zurückgegriffen. Mit `TOPOLAB_VENV=/pfad/zum/venv` lässt sich der Ort überschreiben.

`uv` läuft mit `--no-project`/`--no-config`, und die App wird aus dem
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
  Oberfläche/Volumen einstellen. Parameterisierte Familien haben eigene
  `n`-Bereiche: n-Torus, Kettenglieder, Löcher, Genus g und Torusknoten-q.
- **Verschlungene & homöomorphe Tori**: Hopf-Link (2 Tori), Torus-Kette mit
  2–5 Gliedern und Borromäische Ringe. Die Komponenten sind als Punktmengen
  disjunkt eingebettet; ihre Betti-Zahlen addieren sich zu `(n, 2n, n)`. Die
  Verschlingung selbst ist eine Einbettungseigenschaft und wird visuell, nicht
  durch zusätzliche Betti-Zahlen codiert.
- **Hosen & Hosenzerlegung**: `pants` ist eine S² mit n Randkreisen
  (`b=(1,n−1,0)`); n=3 ist die klassische Hose. `genus` erzeugt geschlossene
  orientierbare Flächen vom Geschlecht g (`b=(1,2g,1)`); laut Hosenzerlegung
  braucht eine Genus-g-Fläche `2g−2` Hosen.
- **Torusknoten**: `T(2,q)` für q=2…7, topologisch S¹ (`b=(1,1,0)`), visuell
  unterschiedlich stark verschlungen.
- **Replay-Buffer statt starrem Datensatz**: Jeder Batch erzeugt neue Proben
  und mischt sie mit gespeicherten. Default: **max. 200 gespeichert**, **20 %
  neu / 80 % Replay**. Zusätzlich ersetzt ein **1-%-Refresh** pro neuem Batch
  einen kleinen zufälligen Teil der alten Beispiele durch frische Proben.
  Buffer-Max, Neu-Anteil und Refresh sind live einstellbar; auf der Startseite
  gibt es direkte Felder dafür. Die Galerie zeigt den rollierenden Buffer
  (neue und aktive Beispiele markiert).
- **Auto-Mix**: Bei aktivierter Option wird pro Probe zufällig aus den
  gelisteten Kompositionszeilen gezogen; Anzahlen und Größen variieren innerhalb
  der eingestellten Ranges. Mehr Zeilen ⇒ mehr Vielfalt.
- **Analytische Ground Truth**: Jede Instanz trägt ihre exakten Betti-Zahlen
  bei; bei disjunkten Instanzen ist die Union additiv.
  - `S¹`: `(1,1,0)`, `S²`-Oberfläche: `(1,0,1)`, Vollkugel: `(1,0,0)`
  - `T²`-Oberfläche: `(1,2,1)`, Volltorus: `(1,1,0)`
  - `n-Torus`-Oberfläche: `(1,n,C(n,2))`; in 3D sind `n ≤ 2` eingebettet.
  - Zwei disjunkte Tori: `(2,4,2)`.
  - Hopf/Kette/Borromean (n Torusflächen): `(n,2n,n)`, z. B. `(2,4,2)`.
  - Hose mit n Randkreisen: `(1,n−1,0)`; Genus g: `(1,2g,1)`.
  - Torusknoten: `(1,1,0)`.
- **Topologie-erhaltende Augmentierung**: Rotation, Skalierung, anisotrope
  **Streckung** (z. B. langgezogener Torus), Rauschen und glatte
  Diffeomorphismen (Lipschitz-Konstante < 1). Streckung ist eine invertierbare
  lineare Abbildung, die Verzerrung ein globales Vektorfeld – beides erhält die
  Betti-Zahlen.
- **Datensets per Klick**: zehn Presets, u. a. `T² Solo`, `2× T²`,
  `Betti-Mix` (1–5 T² · 1 T²ⁿ · 2–3 Knoten), `Sphären-Mix`, `Volumen-Trio`,
  `Stretch-Tori`, `Noisy Tori`, `Auto-Mix`, `Verschlungene Tori`, `Hosen & Genus`,
  `Genus-Turm`, `Torusknoten` und `Alles gemischt`. Presets laden
  nur die Konfiguration; die Startseite wechselt zum Training, aber startet es
  nicht automatisch.
- **n-Torus-Range**: n-Torus-Zeilen haben `n von–bis` (in 3D 1–2); jede
  Instanz zieht ihr n und trägt `b₁=n`, `b₂=C(n,2)` bei.
- **Farb-Semantik**: Punktwolken, Chips und Miniaturen färben nach
  **Strukturtyp** (S¹ cyan, S² amber, T² pink, Tⁿ violett, Zylinder lime,
  Knoten orange, Möbius blau, Hopf rot, Kette violett-pink, Borromean rose,
  Hose türkis, Genus indigo, Torusknoten amber). Die globale Legende oben zeigt
  die Typen des aktuellen Modells; die Farben bleiben aus jedem 3D-Winkel
  erkennbar.
- **Ansicht einfrieren**: `Einfrieren` stoppt das Durchschalten der Beispiele
  im Viewer/Galerie, während Loss/Steps weiterlaufen; `Drehen` stoppt die
  3D-Autorotation.
- **Datensatz-Galerie**: Während des Trainings werden alle Beispiele des
  Datensatzes auf dem Training-Tab angezeigt (bis 64 Miniaturen; bei größeren
  Datensätzen „x von y“). Jede Karte zeigt links die Struktur, rechts
  Ziel-Betti und die Netz-Vorhersage. Die aktive Batch ist grün markiert;
  Klick pinnt den Fokus, `Live-Batch` löst ihn.
- **Training-Diagnose**: „x von y richtig“, Exact-Match, Fehler pro
  Betti-Dimension, die problematischste Dimension, häufigste Verwechslung
  (z. B. „b₁ 2 → 3“) und eine **Konfusionsmatrix über alle Dimensionen**.
  Achsen: Zeilen = wahrer Betti-Wert, Spalten = vorhergesagter Betti-Wert;
  Werte > 3 sind Betti-Zahlen (z. B. b₁=7 bedeutet 7 Schleifen), keine
  Raumdimensionen.
- **Loss-Hover**: Die Lernkurve zeigt beim Mouseover exakte Werte für Step,
  Train-Loss, Validation-Loss, MAE und Exact-Match.
- **Sofort-Feedback beim Start**: Spinner-Overlay mit echten Phasen
  (`Modell`, `Datensatz`, `Validierung`, `Training`), damit sichtbar ist, was
  während der Initialisierung passiert.
- **Modell speichern/laden**: Portables `.topo.npz` mit Gewichten,
  Architektur, Konfiguration, Trainingsverlauf und dem **exakten Datensatz**.
  Funktioniert auch über Backend-Grenzen hinweg (PyTorch ↔ NumPy), da die
  Arrays in kanonischer NumPy-Orientierung gespeichert werden.
- **Tabs**: `Start`, `Data`, `Model`, `Training`, `Unseen-Test`, `Analyse`,
  `Modelle`. Die Startseite lädt interessante Datensets per Klick und wechselt
  zum Training, **ohne Autostart** – du drückst selbst auf Start. Oben bleiben
  die Trainings-Hyperparameter (Optimizer, LR, Batch, Loss, Steps/s) sichtbar;
  Architektur, Daten und Analyse haben eigene Tabs.
- **Seite statt Mini-Scrollboxen**: Der gesamte Inhalt scrollt natürlich; die
  Datensatz-Galerie, Analyse und Formeln haben keine eigenen vertikalen
  Scroll-Container mehr.
- **Analyse-Tab als Cockpit**: Der obere Block ist der globale Kontext
  (Beispiel, Quelle, Layer, Farbcode, Live). Alle Untertabs hängen davon ab und
  sind vom Allgemeinen zum Speziellen sortiert: **Überblick → Modell → Layer →
  Flug → Sonde → Mechanik → Circuit → Fehler**. Die Untertab-Leiste sitzt
  direkt unter der Haupt-Tab-Leiste; ein Scroll-Spy gibt es nicht mehr.
  Jeder Untertab hat Mouseover-Erklärungen, die genauer sagen, was der Plot
  zeigt, woher er kommt und was die Farben/Achsen bedeuten.
- **Modell-Summary**: Tabelle aller Encoder-/Head-/Output-Layer mit Input/Output,
  Aktivierung, Parametern, Parameteranteil, Weight-/Bias-Norm und max |w|;
  plus Gesamtparameter, Modus, Input/Output, Optimizer und Backend.
- **Layer-Landschaft**: lineare und kNN-Probes über **alle Layer**, Trennschwelle
  MAE ≤ 0,30, „trennbar ab Layer X“, vollständige Tabelle, Layer-Reise und
  Trainings-Timeline. Alle Achsen sind beschriftet. Klick auf eine Reise-Karte
  öffnet eine Vorschau als Modal, ohne die Seite nach oben zu scrollen.
- **Layer-Flug**: sanfte 3D-Animation durch alignment-normalisierte PCA-Frames
  aller Layer, mit Play/Pause, Scrubber, Tempo, aktuellem Layer, Probe-MAE/Exact
  und Markierung, ab welcher Schicht die lineare Probe trennbar wird.
- **Sonde**: große PCA 2D/3D (PC1/PC2/PC3 beschriftet), Hover-Inspektor,
  Farbmodi mit klarer Bedeutung, JSON-/PNG-Export.
- **Mechanik**: echte Methoden-Untertabs für **Linear, kNN, CKA, Dimension,
  TDA, Saliency**. Jede Methode hat einen eigenen Plot und eine optionale
  Erklärung; TDA kann Barcode oder Persistenz-Diagramm, Saliency ist groß und
  3D-drehbar. Dazu Neuron-Atlas und Layer-Timeline.
- **Circuit-Erkennung**: pro Betti-Dimension werden die stärksten Units pro
  Dense-Schicht gewählt und über die echten Gewichte verbunden. Eine
  Reveal-Animation zeigt, wie der Circuit von Schicht zu Schicht sichtbar wird;
  Knotenfarbe = Korrelation, Kantenfarbe/-breite = Gewicht.
- **Fehler-Explorer**: Konfusionsmatrizen; Klick auf eine Zelle filtert die
  konkreten Beispiele, Klick auf ein Beispiel öffnet es in der Sonde.
- **Farben in der Analyse**: Betti b₀/b₁/b₂, Fehler (exakt/±1/größer), Margin
  (Nähe zur Entscheidung), Saliency/Output, Struktur, Komplexität und
  Layer-Tiefe. Standard ist Betti b₁ (Löcher), damit nicht alles gleichfarbig
  wirkt; jede Skala wird in der Legende erklärt.
- **Performance**: Probes live im Schnellmodus (80/3-fold), pausiert im
  Tiefenmodus (200/5-fold); Sonde und Mechanik cachen pro Step, Requests werden
  abgebrochen/ersetzt, Animationen laufen nur im sichtbaren Untertab. Tastatur:
  ←/→ Beispiel, Shift+←/→ Layer, `B` beste Schicht, `R` neu messen, `C` Farbe,
  `T` Barcode/Diagramm.
- **Unseen-Test-Tab**: Neue Kompositionen per Syntax (z. B.
  `1-5 torus, 1 ntorus, 2-3 trefoil`), neuer Seed, default **100 nie gesehene
  Beispiele**, analytische Betti-Zahlen, Vorhersagen, „x von y richtig“,
  Exact/MAE und Konfusionsmatrizen. Die Punktzahl ist durch das trainierte
  Netz fixiert (Input-Dimension).
- **Validation**: separates Val-Set mit fester Seed-Basis; per Toggle kann es
  dieselbe Augmentierung (Rotation, Streckung, Verzerrung, Rauschen) nutzen.
- **Netz konfigurieren**: Standard ist ein **DeepSets**-Encoder (gemeinsames
  denses Netz pro Punkt, mean+max-Pooling, danach ein konfigurierbarer Dense-
  Head) – permutationsinvariant und deutlich robuster als flaches Ausrollen.
  Alternativ `Flach (MLP)` über alle `N*3` Koordinaten. Im `Data`-Tab gibt es
  dafür einen **Layer-Editor**: pro Hidden-Layer eine Karte mit Neuronen-Slider
  und -Zahl, eigener Aktivierung, `+` zum Kopieren und `−` zum Entfernen
  (der letzte Layer bleibt), Architektur-Presets und live geschätzte
  Parameterzahl. Keine Layer-/Breiten-Min-Max-Ranges mehr. Aktivierungen
  `relu`, `leaky_relu`, `tanh`, `gelu`, `silu`, `sigmoid`, `sin`.
- **Live-Training**: Loss, Validierungs-Loss, MAE, Exact-Match, Steps/s,
  Parameterzahl, Architektur, drehbare 3D-Punktwolke und Datensatz-Galerie.
- **TDA**: benötigt `ripser`; auf glibc wird es beim ersten Start automatisch
  über uv nachinstalliert. Auf Alpine/musl bleibt die TDA-Ansicht deaktiviert,
  der Rest der Analyse funktioniert.
- **Mechanik-Labor**: Lineare Ridge-Probes, kNN-Probes, lineare CKA zwischen
  Layern, effektive Dimension/Participation Ratio und Unit-Korrelationen
  (Neuron Atlas). Probes laufen über **alle** Input-/Encoder-/Pool-/Head-Layer,
  inklusive pre/post. Die **Layer-Landschaft** visualisiert b₀/b₁/b₂ und den
  Mittelwert als Kurven; die **Layer-Reise** zeigt PCA-2D-Small-Multiples aller
  Layer (klickbar). Die Layer-Sonde bietet **drehbares PCA-3D** und die
  Saliency ist ebenfalls 3D dreh-/zoombar. Eine Live-Timeline zeigt Probe-MAE
  über Training, Phasenbänder und Meilensteine (50/80/95 % Buffer-Exact).
  Die Origami-Perspektive (Keup & Helias 2022) erklärt die progressiven
  Faltungen in freie Dimensionen. **Schnell** nutzt 80 Beispiele/3-fold für
  Live-Updates, **Tief** 200/5-fold für pausierte Analysen; Ergebnisse werden
  pro Step gecacht. Grundlagen: Alain & Bengio 2017 (Probes), Kornblith et al.
  2019 (CKA), Naitzat et al. 2020 und Rieck et al. 2019 (TDA), Zaheer et al.
  2017 (DeepSets).
- **Sofortiges Pausieren**: Der Pause-Klick setzt die UI sofort auf pausiert;
  der Server stoppt nach dem aktuellen Schritt am nächsten sicheren Punkt.
- **Backends**: PyTorch CPU, falls verfügbar; sonst ein portables
  NumPy-Autograd-Backend (identische Schnittstelle, z. B. auf Alpine/musl).

## Trainingshinweise

- Exakte Anzahlen (z. B. `2× T²`) lernen sehr schnell und präzise: in lokalen
  Tests nach ~150 Steps bei `N=128–256`, Batch 32 und DeepSets etwa 95–100 %
  Exact-Match auf frischen Proben. Der Standard-Datensatz hat 50 Beispiele
  (1 Torus); einfach `Training starten` drücken.
- Ranges und Auto-Mix sind bewusst explorativ. Variierende Anzahlen mehrerer
  Typen sind ein deutlich schwereres Lernziel und brauchen mehr Steps,
  Kapazität und ggf. mehr Punkte pro Wolke.
- NumPy-Fallback ist funktional, aber langsamer als PyTorch CPU. Für lange
  Läufe lohnt sich der glibc-Container.
- Die Datensatz-Galerie zeigt maximal 64 Beispiele pro Snapshot; bei größeren
  Datensätzen wird das im UI als „x von y“ ausgewiesen. Das Training nutzt
  trotzdem den kompletten Datensatz.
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
Im Container wird die persistente Umgebung unter `/opt/topolab-venv`
vorgewärmt, inklusive PyTorch und ripser für die TDA-Ansicht. Ohne PyTorch
startet die App automatisch mit dem NumPy-Backend.

## Projektstruktur

```
run.py              Bootstrap (uv), Self-Re-Exec, Serverstart
requirements.txt    Laufzeit-Abhängigkeiten (uv pip install -r)
app/config.py       Pydantic-Konfiguration & Validierung
app/shapes.py       parametrische Formen, Sampling, exakte Betti-Zahlen
app/nn.py           DeepSets/Flach, PyTorch- und NumPy-Backend, Adam/AdamW/SGD
app/trainer.py      Live-Trainingssession, Batch-Snapshots, Modell-Export/Import
app/main.py         FastAPI-REST + WebSocket-Stream, Modell-Endpunkte
app/static/         Dark-Neon-UI, Presets, Batch-Galerie, Three.js-Viewer
tests/              Topologie-, Sampling- und Backend-Tests
```
