# Analyse-Cockpit — offene Arbeit

Ziel: Die Analyse-Seite wird vom Allgemeinen zum Speziellen umgebaut. Jede spätere Ansicht hängt sichtbar von den Auswahlen im globalen Kontext ab. Alles bekommt präzise Mouseover-Erklärungen. Alle Plots bekommen beschriftete Achsen. Farben und 3D müssen in der Analyse eine klare Bedeutung haben.

## Offene Punkte

- [x] **Informationsarchitektur**: Echte Untertabs unter der Haupt-Tab-Leiste, Reihenfolge allgemein → speziell: Überblick, Layer, Flug, Sonde, Mechanik, Circuit, Fehler. Keine springende Scroll-Leiste.
- [x] **Globaler Analyse-Kontext**: Beispiel, Quelle, Layer, Farbmodus, Live-Status und Layer-Navigation ganz vorne; alle späteren Tabs hängen davon ab.
- [x] **Modell-Summary-Tab**: Layer-Tabelle mit Stage, Input/Output, Aktivierung, Parametern, Weight-/Bias-Norm und Gesamtsumme; live aus dem aktuellen Modell.
- [x] **Mouseover-System**: Jede Karte, jeder Regler, jeder Plot und jede Methode bekommt ein erklärendes Hover-Tooltip (nicht nur `title`).
- [x] **Backend Layer-Flug**: 3D-PCA-Koordinaten pro Layer, rotations-/skalierungsaligned, plus `separable_from` pro Betti-Dimension.
- [ ] **Backend Circuit**: Circuit-Knoten und Kanten aus echten Gewichten für b₀/b₁/b₂; in Mechanik-Antwort, Cache und Tests integrieren.
- [x] **Layer-Tab**: Landschaft mit Trennschwelle, exakte Tabelle aller Layer, Layer-Reise, Trainings-Timeline; Achsen beschriften.
- [x] **Flug-Tab**: Sanfte 3D/2D-Animation durch alle Layer mit Play/Pause, Scrubber, Tempo, aktuellem Layer, Probe-MAE/Exact und „ab Layer X trennbar“.
- [x] **Sonde-Tab**: Große PCA 2D/3D, korrekte 3D-Darstellung, Achsenbeschriftung, Hover-Inspektor, Kontextabhängigkeit sichtbar.
- [x] **Mechanik-Tabs**: Linear, kNN, CKA, Dimension, TDA, Saliency als echte Untertabs mit eigenen Plots/Inhalten statt nur Textänderung.
- [x] **Saliency**: Deutlich größerer Plot, eigene Methode, Achsen beschriften, Farben erklären.
- [x] **Circuit-Tab**: Visualisierung des sich bildenden Circuits, Dimensionswahl, Layer-Reveal-Animation, Gewichte/Korrelationen, Erklärung.
- [x] **Farbbedeutung**: Analyse-Farbmodi mit klarer Semantik (Löcher/Hohlräume/Fehler/Margin/Saliency/Layer); Standard nicht „alles Torus-Farbe“; Legenden pro Plot.
- [x] **Achsen überall**: X/Y/Z bzw. PC1/PC2/PC3, Layer, MAE, ε, Birth/Death, Step und Circuit-Layer beschriften.
- [x] **Klick-Sprung fixen**: Klicks auf Layer-Reise/„Wie rechnet das Netz?“ dürfen nicht nach oben springen; sie öffnen den passenden Untertab an der richtigen Stelle.
- [x] **Workflow/Erklärung**: Jeder Tab sagt kurz, was er zeigt und wovon er abhängt; Details optional per Hover/Details.
- [x] **Performance**: Fast/Deep-Probes, Caching, AbortController, Animation nur bei sichtbarem Tab; keine unnötigen Re-Renders.
- [x] **Tests/Smoke**: Unit-Tests, JS-Syntax, Browser-Smoke (Desktop/Mobile), keine Konsolenfehler, responsive ohne Overflow.
- [x] **README**: Neuen Analyse-Workflow, Untertabs, Flug, Circuit, Farbmodi und Fast/Deep dokumentieren.
- [x] **Abschluss**: `git add`, `git commit` nach erfolgreichen Tests und Browser-Smoke.
- [x] **Batch-Fehlerhitze**: Trainings-Karten komplett nach Fehler einfärben (grün = 0, gelb = mittel, rot = größter Fehler); perfekte Karten grün, schlechteste rot, dazwischen interpolierter Farbwert.

## Nächste offene Tasks

- [x] **Topologische Formen erweitern**: verschlungene Tori (Hopf-Link, Kette, Borromean), homöomorphe verschlungene Tori, Hosen/Pair-of-Pants, Hosenzerlegung/Genus-Flächen, Torusknoten; analytische Betti-Zahlen, UI-Auswahl, Presets, Farben, Test-Parser und Tests.
- [x] **Batch-Virtualisierung**: Auf der Trainingsseite nur die tatsächlich sichtbaren Beispiel-Karten zeichnen; offscreen-Karten überspringen und beim Scrollen nachziehen, damit große Buffer nicht hängen.
- [ ] **Push**: `git push` blockiert, weil in der Umgebung keine GitHub-Credentials, kein `gh` und kein SSH vorhanden sind.

## Aktueller Stand

- Analyse ist auf echte Untertabs umgebaut: Überblick, Modell, Layer, Flug, Sonde, Mechanik, Circuit, Fehler.
- Globaler Kontext sitzt oben; alle späteren Tabs hängen davon ab.
- Backend liefert alignment-normalisierte 3D-Journeys, `separable_from` und Circuit-Daten; alles wird pro Step gecacht.
- Modell-Summary, Layer-Tabelle, Flight-Animation, echte Methoden-Untertabs, große Saliency, Circuit-Reveal und Vorschau-Modal sind umgesetzt.
- Hover-Erklärungen, Farbmodi und Achsenbeschriftungen sind in allen Analyse-Plots ergänzt.
- Tests: 14/14 grün; Desktop-/Mobile-Browser-Smoke ohne JS-Fehler und ohne horizontalen Overflow.
- Commit: `bda0524 feat: rebuild analysis cockpit with model summary, flight, circuit and explanations`; `91b5c6a feat: heat-color training batch cards by prediction error`.
- Neue Topologien: Hopf-Link, Torus-Kette, Borromean, Hosen/Pants, Genus-g-Flächen und Torusknoten T(2,q) mit analytischen Betti-Zahlen und UI/Presets.
- Batch-Karten werden nur noch im sichtbaren Viewport gezeichnet; offscreen bleiben sie stale und werden beim Scrollen nachgezogen.
- Push offen: keine Credentials / kein `gh` / kein SSH in dieser Umgebung.
