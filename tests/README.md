# Tests à la maison : télé + PC + téléphone (déroulement du 12/12/2026)

Ce dossier retrace comment on a testé la calibration avec la nouvelle plateforme (UI de Yuba) et le
suivi du doigt d'Asma (CVZone), sans projecteur. Le code testé est **le même** que celui de la
présentation : seuls le lanceur et les réglages changent.

| Fichier | Rôle |
|---|---|
| `test_tele.sh` | lance la plateforme sur la télé, avec la fenêtre de contrôle caméra sur le PC |
| `test_main_cvzone.py` | teste **seulement** le suivi du doigt (CVZone) sur le flux du téléphone, et peut enregistrer des images |
| `analyse_enregistrement.py` | analyse hors ligne les images enregistrées : à quel moment la main est perdue, et quelle est sa taille |

Aucun de ces outils ne modifie le code d'Asma ou de Yuba : ils l'utilisent tel quel.

## 1. Montage

```
   PC ──HDMI──► TÉLÉ (le « tableau »)            TÉLÉPHONE (DroidCam) sur un support
   écran 1       écran 2, à droite du PC          face à la télé, à 1,5–2 m, décalé de côté
   (fenêtre caméra)  (plateforme plein écran)     ──Wi-Fi──► PC
```

1. Branche la télé en HDMI. Dans les réglages d'affichage d'Ubuntu, choisis **écrans joints**
   (écran étendu), avec la télé **à droite** du PC.
2. Lance DroidCam sur le téléphone et note son adresse IP (par exemple `192.168.100.6`). Le téléphone et le PC
   doivent être sur **le même Wi-Fi**.
3. **Ferme le client DroidCam du PC**. DroidCam n'accepte qu'un programme à la fois, et `test_tele.sh` le
   ferme de toute façon.
4. Le téléphone doit voir **toute la télé, avec un peu de mur autour**. La télé doit remplir à peu près les deux
   tiers de la largeur de l'image.

## 2. Vérifier que le doigt est vu (CVZone seul)

```bash
source ~/test_yuba/.venv/bin/activate
python tests/test_main_cvzone.py 192.168.100.6 --enregistrer
```
Pendant 30 s : d'abord la main ouverte devant le mur, puis l'index posé sur la télé, puis la main qui bouge
devant la télé. Appuie sur **q** dans la fenêtre pour quitter (pas Ctrl+C).

Le terminal affiche toutes les 2 s une ligne comme :
```
main trouvee : 100 % des 30 dernieres images   |   30 images/s   (57 images enregistrees)
```
Ensuite, l'analyse hors ligne :
```bash
python tests/analyse_enregistrement.py tests/enregistrements/main_<date>_<heure>
```
Elle affiche le pourcentage de détection, une frise (`#` = main trouvée, `.` = ratée) et la taille de la
main en pixels.

## 3. Tester la plateforme complète sur la télé

```bash
bash tests/test_tele.sh 192.168.100.6
```
Logs attendus au démarrage :
```
Ecran detecte par xrandr : 1920 x 1080 (sinon : --size LxH)
Plein ecran : ecran 1920 x 1080, image de la plateforme (0.000, 0.000) - (1.000, 1.000)
Overscan de l'ecran : 0.017
Suivi du pointeur : cvzone_version.py
CVZone : suivi du pointeur démarré.
Calibration : NO CALIBRATION YET (tracked edges)
Calibration : TRACKING (tracked edges): full search: 4 edges (full search), gap 0.16 px
```
- `gap` est l'écart moyen des points du bord à la droite trouvée. **En dessous de 1 px, c'est très bon** :
  on a mesuré 0,13 à 0,39 px sur la télé.
- Dans la fenêtre **« Camera (controle) »** du PC, le cadre vert doit coller aux bords de la télé, et la
  **vue redressée** (à droite) doit ressembler exactement à la plateforme.
- **Bouge le téléphone** : le cadre suit, c'est la calibration en temps réel. Appuie sur **G** : le cadre devient
  orange, on est en `FROZEN` et la caméra est supposée fixe. Appuie de nouveau sur **G** pour revenir en `TRACKING`.
- Pose l'index sur la télé : le pointeur de la plateforme doit être sous ton doigt.
- **Échap** pour quitter.

## 4. Problèmes rencontrés et solutions

| Problème | Cause | Solution |
|---|---|---|
| La plateforme restait en 1280 x 720 au milieu de la télé, et la calibration trouvait les bords de la télé, pas ceux de l'image | sur ce PC, OpenCV (Qt) donne la taille de l'image et non celle de l'écran | `main.py` lit la vraie taille de l'écran avec `xrandr`. Sinon : `--size 1920x1080` |
| Le pointeur était un peu décalé vers les bords | la télé coupe environ 1,7 % de l'image sur chaque bord (overscan) | `--overscan 0.017` pour cette télé (fait par `test_tele.sh`), `--overscan 0` pour un projecteur |
| La calibration se gelait toute seule, alors que le prof va bouger la caméra | gel automatique après 3 mesures concordantes | `AUTO_FREEZE = False` dans `tracker.py` : temps réel permanent, et G à la main |
| Le pointeur n'apparaissait presque jamais | analyse des 300 images enregistrées : avec le **poing fermé et l'index tendu, vu de côté**, la main fait 25 à 35 px et elle est à contre-jour devant l'écran blanc, donc CVZone la perd (0 %). La **main ouverte face au téléphone** est trouvée presque à 100 % | rapprocher le téléphone (1,5–2 m), le décaler de côté pour qu'il voie la paume, toucher l'écran main ouverte avec l'index en avant, baisser la luminosité de la télé et allumer la pièce. Baisser la confiance de CVZone n'aide pas (+2 images sur 300) |
| Plus d'image, « Could not resolve host » ou flux coupé | PC sur un autre réseau que le téléphone, ou Wi-Fi coupé | `ping` le téléphone et vérifie le Wi-Fi. DroidCam : une seule connexion à la fois |
| `core dumped` en quittant | Ctrl+C pendant que MediaPipe tourne | quitter avec **Échap** (plateforme) ou **q** (`test_main_cvzone.py`) |
| `RuntimeError: Unable to open zip archive` | `hand_landmarker.task` incomplet dans le dossier d'où on lance | le fichier est fourni dans `plateforme/` et dans `pointer_tracking/`. Ne pas lancer depuis un autre dossier |

## 5. Différences avec la présentation

| | Tests (télé) | Présentation (projecteur) |
|---|---|---|
| Lanceur | `bash tests/test_tele.sh IP` | `bash presentation.sh IP` (ou `--etendu 1920`) |
| Écran | télé en écran étendu à droite | projecteur, dupliqué ou étendu |
| Overscan | 0,017 | 0 |
| Fenêtre caméra sur le PC | oui | non (elle serait projetée) |
| Calibration | temps réel + G | temps réel + G |
