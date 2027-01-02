# Movie Translator für ComfyUI

**Version 1.7.0 · Synchronisiert Filme auf Deutsch · Acht Nodes · GPL-3.0-only** · [English](../README.md)

Der Workflow gibt einem Filmausschnitt eine deutsche Tonspur, vollständig auf dem eigenen Rechner. Jeder Satz wird übersetzt, mit der geklonten Stimme der Originalfigur gesprochen und passend zur Mundbewegung eingesetzt. Musik, Geräusche und Bild bleiben unverändert.

![Drei Dialogzeilen auf Englisch und Deutsch. Jede deutsche Zeile hat dieselbe Figur und dieselbe Position wie das Original, die Musik darunter bleibt gleich.](images/overview.webp)

**[Einen vollständig synchronisierten Kurzfilm ansehen](https://github.com/centpede/ComfyUI-Movie-Translator/releases/tag/v1.1.3)** · Download unter *Assets*

<sub>Tears of Steel, (CC) Blender Foundation | mango.blender.org, CC BY 3.0. Geändert: englische Dialoge durch KI-erzeugte deutsche Stimmen ersetzt.</sub>

## Was der Workflow kann

- **Figuren erkennen.** Mehrere Personen in einer Szene behalten jeweils ihre eigene Stimme.
- **Dialoge übersetzen, nicht Wörter.** Ein lokales Sprachmodell kennt die umliegende Szene und schreibt Sätze, die man auf Deutsch so sagen würde.
- **Ohne englischen Akzent sprechen.** Die Stimme stammt aus dem Originalton. Training oder eigene Aufnahmen sind nicht nötig. Bleibt bei einer Person mit sehr wenig Sprache ein Akzent, zeigt eine deutsche Grundstimme die Aussprache.
- **Zum Bild passen.** Sätze beginnen mit der Mundbewegung, werden behutsam im Tempo angepasst und nie abgeschnitten. Zu lange Sätze werden gekürzt und neu gesprochen.
- **Sich selbst prüfen.** Ein zweites Modell hört jede Aufnahme ab. Der Bericht nennt nur Sätze, die man anhören sollte.
- **Weiterarbeiten.** Wird ein Satz geändert, wird nur dieser Satz neu gesprochen.

## Installation

Benötigt werden ComfyUI mit NVIDIA-Grafikkarte, [FFmpeg](https://ffmpeg.org/download.html) mit dem Filter `rubberband` und [Ollama](https://ollama.com/download). Der Download umfasst rund 25 GB.

1. **Nodes.** Im Ordner `custom_nodes`:
   ```sh
   git clone https://github.com/centpede/ComfyUI-Movie-Translator.git
   git clone https://github.com/kijai/ComfyUI-MelBandRoFormer.git
   ```
   Danach mit dem Python, das ComfyUI startet:
   ```sh
   python -m pip install -r ComfyUI-Movie-Translator/requirements.txt
   python -m pip install -r ComfyUI-MelBandRoFormer/requirements.txt
   ```
2. **Spracherkennung.** [audio.cpp](https://github.com/0xShug0/audio.cpp/releases) entpacken und die [Modelle](MODELS.md) laden.
3. **Deutsche Stimme.** Confucius4-TTS läuft in einer eigenen Python-Umgebung und verändert ComfyUI nicht (rund 11 GB):
   ```powershell
   powershell -ExecutionPolicy Bypass -File ComfyUI-Movie-Translator\scripts\Install-Confucius4.ps1 -Target C:\Tools\Confucius4-TTS
   ```
4. **Übersetzung.** `ollama pull gemma4:12b`
5. **Pfade.** `config.example.json` als `config.json` kopieren und die eigenen Pfade eintragen, mit `/` geschrieben. Leere Einträge nutzen die [Standardpfade](INSTALLATION.md#5-the-paths).
6. **Start.** Bei `--disable-all-custom-nodes` beide Ordnernamen hinter `--whitelist-custom-nodes` ergänzen. ComfyUI neu starten und die Oberfläche neu laden.

## Erster Durchlauf

1. [Movie_Translator.json](../workflows/Movie_Translator.json) auf die Arbeitsfläche ziehen.
2. Unter **01** einen Ausschnitt wählen und unter **04** die Sprache des Films auf Englisch eintragen, etwa `English`.
3. Ollama starten und auf **Run** klicken.
4. Schritt **05** hält vor der Übersetzung an, Schritt **07** danach. Stimmen, Zuordnung und Texte prüfen, dann auf *Speichern und weiter*. Beide Halte sind freiwillig: *confirm* aus heißt kein Halt.
5. Das Ergebnis unter **10** ansehen. Die Datei liegt auch in `output/MovieTranslator/<Film>/`.

![Der Workflow mit den nummerierten Schritten von der Filmauswahl bis zum fertigen Video.](images/workflow.webp)

## Stimmen und Texte prüfen

Zwei Halte mit derselben Seite: **05** zeigt den erkannten Originaltext, **07** die Übersetzung. Links steht die Liste der Personen, rechts nur die gewählte Person.

![Der Reiter Stimme. Links die Liste der Personen, rechts die Stimmproben der gewählten Person mit Bild, Text und Abspielknopf.](images/voices.webp)

![Der Reiter Sätze. Jeder Satz zeigt sein Bild, den deutschen Text, den Originaltext, die Zeit und einen Knopf zum Ändern des Textes.](images/lines.webp)

<sub>Film in den Bildern: House on Haunted Hill (Das Haus auf dem Geisterhügel), 1959.</sub>

- *Stimme*: Proben anhören und ankreuzen. Ein Häkchen gilt sofort und bestimmt nur den Klang. Ohne eigene Auswahl bleibt die automatische Probe.
- *Sätze*: Sätze anklicken und einer anderen Person geben, oder den Text ändern. Das ändert keine Stimmprobe.
- *Kurze Passagen*: Hat eine Person weniger als 9 Sekunden saubere Sprache, vergleicht das Programm Stimme und Gesicht mit allen Personen, die es aus längeren Passagen kennt. Passt es eindeutig, gehören die Sätze automatisch zu dieser Person. *Zurücksetzen* macht das rückgängig. Bei Unsicherem steht auf der Seite, wer ähnlich klingt.
- *Art der Stimme*: Ab 9 Sekunden sauberer Originalsprache spricht eine Person mit der Originalstimme. Darunter prüft das Programm, ob die Originalstimme deutsch klingt. Nur bei einem Akzent zeigt eine deutsche Grundstimme Aussprache und Stimmung, der Klang kommt weiter vom Original. Je Person lässt sich beides festlegen.
- *Gruppe*: Sagen mehrere Personen einen Satz gemeinsam, etwa eine Klasse oder ein Publikum, gib den Satz einer eigenen Person und wähle unter *Art der Stimme* eine Gruppe: Männer und Frauen, nur Männer, nur Frauen oder Kinder. Sechs deutsche Grundstimmen sprechen dann zusammen. Der Klang der Originalgruppe wird nicht nachgebildet, und das Sprechen dauert für diese Sätze etwa sechsmal so lange.
- Ist genug Originalsprache da, aber weniger als 6 Sekunden angekreuzt, warnt die Seite vor dem Weitermachen.
- *Zeile teilen*: Stecken zwei Personen in einer Zeile, unter *Text ändern* auf das erste Wort der zweiten Person klicken. Beide Teile werden neu übersetzt.
- Ein geänderter Originaltext wird neu übersetzt, alle anderen Sätze bleiben. Deutsche Texte, die von Hand geändert wurden, werden nie überschrieben. **07** weist dann darauf hin.
- Deutsche Texte haben eine Mindest- und eine Höchstlänge, geschätzt aus der verfügbaren Sprechzeit.
- *Zurücksetzen* gilt nur für die gewählte Person: Proben, Zuordnungen und die Texte dieser Seite.
- **05** hält einmal je Film, **07** nach jeder neuen Übersetzung.

Für die Bilder werden OpenCV und zwei kleine [Modelle](MODELS.md) gebraucht. Ohne sie zeigt die Seite nur Szenenbilder.

## Nachbessern

Alle Eingaben stehen unter **06**. Eine Zeile je Satz, danach erneut **Run**.

| Feld | Beispiel | Wirkung |
| --- | --- | --- |
| style | `Ruhiges Drama. Die Brüder duzen sich.` | Ton und Anrede. Eine Änderung übersetzt alle automatischen Sätze neu. |
| corrections | `5 \| Dürfen wir uns kurz vorstellen?` | Text von Satz 5 ändern |
| corrections | `12 \| - \| S02` | Satz 12 der Figur S02 zuordnen |
| decisions | `4 T2` | Aufnahme 2 für Satz 4 festlegen |
| decisions | `3 redo1` | Satz 3 neu aufnehmen, danach `redo2` |
| decisions | `2 original` | Originalton behalten |
| decisions | `4 open` | Entscheidung zurücknehmen |

Korrekturen werden beim Film gespeichert, das Feld kann danach geleert werden. Für einen anderen Film `style`, `corrections` und `decisions` leeren.

Eine eigene Aufnahme ersetzt einen Satz, wenn sie im Ordner des Films unter `own` liegt und nach der Filmzeit des Satzes heißt, etwa `own/0h40m38s.wav`.

Im Ordner `review` liegt je Satz eine Hördatei: zuerst das Original, dann T1, T2 und so weiter.

## Grenzen

- Filme bis **75 Minuten** sind getestet, MP4 oder MOV, eine Tonspur. Bis 90 Minuten werden angenommen, sind aber ungetestet. Mehrkanalton wird auf Stereo gemischt. Ein Ausschnitt von 45 Minuten mit 613 Sätzen dauerte auf dem unten genannten System rund vier Stunden, bei einer Aufnahme je Satz.
- Lange Ausschnitte brauchen Zeit: auf der unten genannten Grafikkarte rund 10 Sekunden je Aufnahme, bei zwei Aufnahmen je Satz. Ein abgebrochener Lauf macht mit **Run** dort weiter, wo er stand.
- Zielsprache **Deutsch**
- Die Zeit richtet sich nach dem Mund, die Lippen formen aber weiterhin die Originallaute.
- Figuren mit weniger als 0,4 Sekunden sauberer Sprache behalten den Originalton. Gleichzeitiges Sprechen wird nicht getrennt.
- Akzent und Stimmung einer Stimmprobe können sich auf die deutsche Stimme übertragen. Eine andere Probe oder die deutsche Grundstimme unter **05** oder **07** hilft.
- Übersetzung, Figurenerkennung und Gefühl können danebenliegen. Vor der Weitergabe bitte ansehen.

Entwickelt unter Windows 11 mit NVIDIA RTX 4000 Ada Generation Laptop GPU (12 GB) und 64 GB RAM. Andere Systeme sind nicht geprüft.

## Verantwortung, Datenschutz und Lizenz

Dieses Werkzeug klont Stimmen. Bitte nur mit Filmen und Stimmen verwenden, an denen die nötigen Rechte bestehen, und die synthetischen Stimmen kenntlich machen.

Während eines Laufs verlässt nichts den Rechner, solange Ollama lokal läuft. [Was wo gespeichert wird](PRIVACY.md), [Fehlerhilfe](TROUBLESHOOTING.md) und [alle Einstellungen](USAGE.md) stehen auf Englisch bereit.

Der eigene Code steht unter [GPL-3.0-only](../LICENSE). Für Modelle und Programme gelten die jeweiligen [Drittbedingungen](../THIRD_PARTY_NOTICES.md).
