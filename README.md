# Smart Interactive Whiteboard : plateforme + suivi du doigt + calibration

On filme un écran (télé, projection, tableau) avec un téléphone. Le doigt posé sur l'écran devient le
pointeur de la plateforme, comme une souris.

## Qui a fait quoi

| Partie | Rôle | Fichiers |
|---|---|---|
| **Plateforme (UI LAMSA)**, Yuba | ce qui s'affiche sur le tableau : leçons, tableau blanc, réglages... | `plateforme/` (sauf les fichiers ci-dessous) |
| **Suivi du doigt**, Asma | trouve le bout de l'index dans l'image de la caméra (CVZone) | `pointer_tracking/cvzone_version.py` (et `mediapipe_version.py`, `skinsegmentation_version.py`, autres versions) |
| **Calibration** Tes et Djalil | trouve l'écran dans l'image de la caméra, en temps réel, et convertit le doigt *caméra → plateforme* | `pointer_tracking/edge_tracker.py`, `pointer_tracking/board_mapping.py`, réglages dans `plateforme/tracker.py`, ajouts dans `plateforme/main.py` |
| Commun | lecture de la caméra (USB, téléphone) | `pointer_tracking/camera_source.py` |

Le suivi du doigt et la plateforme sont **utilisés tels quels** (identiques à la branche `Yuba`).
Seuls `edge_tracker.py`, `board_mapping.py`, `tracker.py` et `main.py` diffèrent ; le `main.py` d'origine
de Yuba est gardé dans `plateforme/main_origine_yuba.py`.

## Comment ça marche (en 4 étapes)

```
 téléphone (DroidCam) ──image──►  suivi du doigt (CVZone)  ──doigt en pixels caméra──┐
                          │                                                            ▼
                          └─────►  CALIBRATION : trouve les 4 bords de l'écran  ──►  H (matrice 3x3)
                                                                                       │
                       plateforme 1280 x 720  ◄──── pointeur = H × doigt ─────────────┘
```

1. **Trouver l'écran.** L'écran est plus clair que le mur. Le long de 48 petits segments
   perpendiculaires à chaque bord, on cherche où la luminosité chute. La vraie ligne du bord est celle
   qui passe par le plus de ces points (RANSAC). Les reflets, le texte ou la main ne gênent pas.
2. **Les 4 coins.** Chaque coin est le croisement de 2 bords. On vérifie aussi que le cadre trouvé a la
   vraie forme d'un écran 16:9, avec le modèle de caméra « pinhole » du cours 5, qui corrige la vue en biais.
3. **L'homographie H.** Les 4 coins dans la caméra et les 4 coins de la plateforme, (0,0) à (1280,720),
   donnent la matrice H par moindres carrés. Le doigt (x, y) de la caméra devient H × (x, y, 1), soit
   la position du pointeur.
4. **Le temps réel.** À chaque image, on prédit où est passé l'écran avec le flux optique (Lucas-Kanade),
   puis on recale chaque bord juste autour de cette prédiction. Si le téléphone bouge, le cadre suit.
   Ce calcul tourne dans un **processus à part**, pour ne jamais ralentir le pointeur.

**Touche G** (dans la fenêtre de la plateforme) : **geler** la calibration (la caméra est supposée fixe et
H ne bouge plus), puis G encore pour **reprendre** le temps réel.

États affichés dans le terminal :
- `TRACKING` : l'écran est mesuré ;
- `HELD` : une image ratée, on garde le dernier H un instant ;
- `FROZEN` : gelé avec G ;
- `LOST` : écran perdu.

## Lancer

Il y a un seul code, et deux lanceurs. Le téléphone doit avoir **DroidCam**, sur le même Wi-Fi que le PC.
Remplace `IP` par l'adresse que DroidCam affiche.

### Version présentation (projecteur) : `presentation.sh`

```bash
bash presentation.sh IP                  # projecteur en mode « dupliquer » (même image que le PC)
bash presentation.sh IP --etendu 1920    # projecteur en « écran étendu », à droite d'un PC de 1920 px de large
```
- La plateforme s'affiche en plein écran, sans fenêtre caméra : celle-ci serait projetée sur le tableau.
- Overscan à 0 : un projecteur ne coupe pas l'image.
- **G** = geler / reprendre la calibration ; **Échap** = quitter.
- Avant la séance : thème clair (Réglages), téléphone sur un support qui voit tout le tableau, bords
  compris, et lumière de la salle baissée.

### Tests à la maison (télé + PC) : `tests/test_tele.sh`

```bash
bash tests/test_tele.sh IP
```
- Télé en écran étendu à droite du PC, overscan de la télé de test (0,017).
- Fenêtre **« Camera (controle) »** sur le PC : le cadre trouvé (vert = temps réel, orange = gelé) et
  la **vue redressée**. Si elle ressemble exactement à la plateforme, la calibration est bonne.
- Le déroulement complet des tests du 12/12, les logs attendus et les problèmes rencontrés sont dans
  **[`tests/README.md`](tests/README.md)**.

Les deux lanceurs ferment le client DroidCam du PC et activent l'environnement Python `~/test_yuba/.venv`.
Pour en utiliser un autre : `VENV=~/mon_env bash presentation.sh IP`.
Si tu préfères lancer `main.py` à la main :
```
cd plateforme
python main.py --source external --camera http://IP:4747/video --fullscreen --overscan 0
```

Pour que le doigt soit bien vu (analyse des essais du 12/12) :
- le téléphone à 1,5–2 m, décalé de côté, pour qu'il voie la paume ;
- l'écran doit remplir à peu près les deux tiers de l'image, avec un peu de mur autour ;
- touche l'écran main ouverte, index en avant ;
- baisse la luminosité de l'écran et allume la pièce.

## Réglages (`plateforme/tracker.py`)

| Réglage | Valeur | Sens |
|---|---|---|
| `BACKEND` | `"cvzone"` | suivi du doigt utilisé (choix de l'équipe) |
| `AUTO_FREEZE` | `False` | `False` = temps réel permanent, G à la main ; `True` = se gèle seul quand le cadre ne bouge plus |
| `TV_OVERSCAN` | `0.017` | part de l'image que la télé coupe sur chaque bord (1,7 % mesuré sur la télé de test) ; `0` pour un projecteur ou un moniteur. Se règle aussi au lancement avec `--overscan` (les lanceurs le font) |
| `CALIBRATE` | `True` | `False` = ancien mode, où toute l'image caméra est considérée comme le tableau |
| `SMOOTH` | `False` | filtre du pointeur (One Euro), désactivé : le suivi d'Asma est utilisé tel quel |

Options de `main.py` : `--overscan 0`, `--size 1920x1080` si la taille de l'écran n'est pas détectée (elle est lue avec
`xrandr`), `--display-x` pour la position de la fenêtre, `--vue-camera` pour la fenêtre de contrôle.

## Installation

Python 3.10 : `numpy`, `opencv-contrib-python`, `cvzone==2.0.0`, `mediapipe==0.10.21`
(la version 0.10.14 de `requirements.txt` n'est plus téléchargeable). CVZone a besoin du fichier
`hand_landmarker.task` dans le dossier d'où on lance : il est déjà dans `plateforme/`.

## Limites connues

- Validé sur une télé avec un téléphone, pas encore avec le projecteur.
- Le doigt est perdu quand la main est petite dans l'image ou à contre-jour devant l'écran : c'est le
  suivi du doigt, pas la calibration (voir les conseils ci-dessus).
- Le thème sombre de la plateforme est trouvé plus lentement que le thème clair.
