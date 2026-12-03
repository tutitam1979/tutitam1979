# Experimente (Stand Dezember 2026)

- **Produktiv:** einfaches Netz (`train.py`, `app_template.html`), 578.702 Parameter, plus Melodie-Prüfer (`critic.py`), beste von 8.
- **Transformer-Versuch** (`train_tf.py`, `app_template_tf.html`, JAX, 825.838 Parameter, lernbare Zeit-Abstands-Gewichtung):
  Testfehler 1,689 gegenüber 1,673 beim einfachen Netz. Beste Stelle nach 1.000 Schritten, danach starke Überanpassung
  (Trainingsfehler 0,7–0,9, Testfehler > 2,0). Erzeugte Melodien schlechter bewertet (Prüfnote fröhlich 0,45 gegenüber 0,76).
  Ergebnis: Mit ca. 100.000 Noten Trainingsdaten bringt ein größeres Modell nichts, die Datenmenge ist der Engpass.
  Die JS-Inferenz (`app_template_tf.html`) ist gegen Python geprüft (Abweichung 7e-8), das Modell ist aber nicht besser.
