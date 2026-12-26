# Movie Translator für ComfyUI

**Version 1.2.0 · Synchronisiert Filme auf Deutsch · Sechs Nodes · GPL-3.0-only** · [English](../README.md)

Der Workflow gibt einem Filmausschnitt eine deutsche Tonspur, vollständig auf dem eigenen Rechner. Jeder Satz wird übersetzt, mit der geklonten Stimme der Originalfigur gesprochen und passend zur Mundbewegung eingesetzt. Musik, Geräusche und Bild bleiben unverändert.

![Drei Dialogzeilen auf Englisch und Deutsch. Jede deutsche Zeile hat dieselbe Figur und dieselbe Position wie das Original, die Musik darunter bleibt gleich.](images/overview.webp)

**[Einen vollständig synchronisierten Kurzfilm ansehen](https://github.com/centpede/ComfyUI-Movie-Translator/releases/latest)** · Download unter *Assets*

<sub>Tears of Steel, (CC) Blender Foundation | mango.blender.org, CC BY 3.0. Geändert: englische Dialoge durch KI-erzeugte deutsche Stimmen ersetzt.</sub>

## Was der Workflow kann

- **Figuren erkennen.** Mehrere Personen in einer Szene behalten jeweils ihre eigene Stimme.
- **Dialoge übersetzen, nicht Wörter.** Ein lokales Sprachmodell kennt die umliegende Szene und schreibt Sätze, die man auf Deutsch so sagen würde.
- **Ohne englischen Akzent sprechen.** Die Stimme stammt aus dem Originalton. Training oder eigene Aufnahmen sind nicht nötig.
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
4. Das Ergebnis unter **08** ansehen. Die Datei liegt auch in `output/MovieTranslator/<Film>/`.

![Der Workflow mit acht nummerierten Schritten von der Filmauswahl bis zum fertigen Video.](images/workflow.webp)

## Nachbessern

Alle Eingaben stehen unter **05**. Eine Zeile je Satz, danach erneut **Run**.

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

Im Ordner `review` liegt je Satz eine Hördatei: zuerst das Original, dann T1, T2 und so weiter.

## Grenzen

- Ausschnitte bis **15 Minuten** sind getestet, MP4 oder MOV, eine Tonspur. Bis 45 Minuten werden angenommen, sind aber ungetestet. Mehrkanalton wird auf Stereo gemischt. Der längste bisher synchronisierte Film ist der vollständige Kurzfilm [Tears of Steel](https://mango.blender.org/about) mit rund 12 Minuten.
- Lange Ausschnitte brauchen Zeit: auf der unten genannten Grafikkarte rund 10 Sekunden je Aufnahme, bei zwei Aufnahmen je Satz. Ein abgebrochener Lauf macht mit **Run** dort weiter, wo er stand.
- Zielsprache **Deutsch**
- Die Zeit richtet sich nach dem Mund, die Lippen formen aber weiterhin die Originallaute.
- Figuren mit weniger als 0,4 Sekunden sauberer Sprache behalten den Originalton. Gleichzeitiges Sprechen wird nicht getrennt.
- Übersetzung, Figurenerkennung und Gefühl können danebenliegen. Vor der Weitergabe bitte ansehen.

Entwickelt unter Windows 11 mit NVIDIA RTX 4000 Ada Generation Laptop GPU (12 GB) und 64 GB RAM. Andere Systeme sind nicht geprüft.

## Verantwortung, Datenschutz und Lizenz

Dieses Werkzeug klont Stimmen. Bitte nur mit Filmen und Stimmen verwenden, an denen die nötigen Rechte bestehen, und die synthetischen Stimmen kenntlich machen.

Während eines Laufs verlässt nichts den Rechner, solange Ollama lokal läuft. [Was wo gespeichert wird](PRIVACY.md), [Fehlerhilfe](TROUBLESHOOTING.md) und [alle Einstellungen](USAGE.md) stehen auf Englisch bereit.

Der eigene Code steht unter [GPL-3.0-only](../LICENSE). Für Modelle und Programme gelten die jeweiligen [Drittbedingungen](../THIRD_PARTY_NOTICES.md).
