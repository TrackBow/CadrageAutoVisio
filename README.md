# CadrageAutoVisio

Détection du **locuteur actif** dans une vidéo de réunion, à partir du **mouvement des lèvres** : détection et suivi des visages, extraction d'un signal d'ouverture de la bouche par personne, puis traitement du signal pour estimer qui parle.

Objectif à terme : un cadrage automatique sur la personne qui parle, comme en visioconférence, en fusionnant la vidéo et l'audio.

![Score de parole par personne](docs/captures/score.png)

*Score de parole v2 de chaque personne sur 2 min de vidéo. En orange : la personne parle (vérité terrain). En gris : voix hors champ.*

## Résultats

Taux de bonne désignation : pour chaque image, la personne au score le plus élevé est-elle bien celle qui parle ?

| Intervalle (locuteur réel) | v1 : écart-type glissant | v2 : passe-bande 2-8 Hz |
|---|---|---|
| 0-48 s (#3) | 56,7 % | **63,2 %** |
| 48-96 s (#1) | 52,2 % | **57,2 %** |
| 96-98 s (#2) | 30,0 % | **33,3 %** |
| **Total** | 53,9 % | **59,6 %** |

Avec 4 personnes à l'image, une désignation au hasard donnerait 25 %. La v2 améliore la v1 sur chaque intervalle.

**Analyse des erreurs** : la vidéo seule ne distingue pas « bouger les lèvres » de « parler ». La personne #0 ne parle jamais mais a une activité labiale constante, et #3 continue de bouger après avoir fini de parler (réactions, sourires). Sur la voix hors champ (101-120 s), le système désignerait quelqu'un à tort. D'où l'étape suivante : la fusion avec l'audio.

## Fonctionnement

```
vidéo ─→ détection des visages (YuNet)
           │
           ▼
         points du visage sur chaque découpe (MediaPipe Face Landmarker)
           │
           ▼
         suivi des personnes (piste confirmée après 10 images)
           │
           ▼
         signal d'ouverture de la bouche, par personne
           │
           ▼
         score de parole ─→ personne désignée, image par image
```

![Ouverture de la bouche par personne](docs/captures/signaux.png)

### Score de parole v2

1. **Comblement des trous** : interpolation linéaire des pertes de détection de 0,17 s au plus.
2. **Filtre médian** (0,17 s, 5 images) : supprime les pics isolés dus à un point mal détecté, sans lisser les vraies variations.
3. **Passe-bande Butterworth 2-8 Hz**, en phase nulle (`sosfiltfilt`) : garde le rythme syllabique de la parole (environ 4 à 5 syllabes par seconde) et élimine les mouvements lents de la tête comme le bruit rapide de détection. La phase nulle évite tout retard du score sur la vidéo.
4. **Énergie RMS sur 0,5 s** : mesure à quel point la bouche bouge au rythme de la parole.

La v1, conservée pour comparaison, applique seulement le filtre médian puis un écart-type glissant.

## Installation

Prérequis : Python 3.11, ffmpeg.

```powershell
git clone https://github.com/TrackBow/CadrageAutoVisio.git
cd CadrageAutoVisio
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Les dossiers `models/` et `data/` ne sont pas versionnés. Placer dans `models/` :

- `yunet.onnx` : détecteur de visages YuNet (OpenCV Zoo)
- `face_landmarker.task` : MediaPipe Face Landmarker

## Utilisation

Depuis la racine du projet :

```powershell
python src\lire_video.py         # lecture image par image (temps affiché, pause)
python src\detecter_visages.py   # détection, suivi et points des lèvres
python src\extraire_signaux.py   # ouverture de la bouche -> outputs\signaux.csv
python src\tracer_signaux.py     # graphes -> outputs\signaux.png, outputs\score.png
python src\comparer_scores.py    # taux de bonne désignation, v1 contre v2
```

## Données

- Vidéo de test : conférence de presse NASA SpaceX Crew-12 (Wikimedia Commons), extrait de 2 min (16:00-18:00), 4 personnes à l'image.
- Vérité terrain : `annotations/test.csv`, colonnes `debut`, `fin`, `qui` (identifiant, `silence` ou `hors_champ`), annotée à la main.

## Limites

- Évaluation sur une seule vidéo de 2 min : les chiffres donnent une tendance, pas une performance générale.
- L'intervalle de #2 ne dure que 2 s : son score est peu significatif.
- Pas encore de décision « personne à l'écran ne parle » (silence, voix hors champ).

## Feuille de route

- [x] Détection et suivi des visages
- [x] Signal d'ouverture de la bouche par personne
- [x] Score de parole et évaluation (v1 contre v2)
- [ ] Lissage temporel de la décision (éviter de changer de personne à chaque image)
- [ ] Fusion avec l'audio : détection d'activité vocale (VAD)
- [ ] Cadrage virtuel sur le locuteur désigné et export vidéo
