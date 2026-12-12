#!/usr/bin/env bash
# TEST A LA MAISON (deroulement du 12/12, voir tests/README.md) :
#   tele branchee en HDMI, en ECRAN ETENDU a droite du PC, + telephone avec DroidCam.
#
#   bash tests/test_tele.sh <IP du telephone>            ex. bash tests/test_tele.sh 192.168.100.6
#   options en plus pour main.py :  bash tests/test_tele.sh 192.168.100.6 --size 1920x1080
#
# - ferme le client DroidCam du PC (il garderait le flux du telephone)
# - active l'environnement Python (VENV=..., par defaut ~/test_yuba/.venv)
# - plateforme plein ecran sur la tele (2e ecran a droite : x = DISPLAY_X, 1920 par defaut)
# - overscan de la tele des tests : 0.017 (la tele coupe 1,7 % de l'image sur chaque bord)
# - fenetre "Camera (controle)" sur le PC : cadre detecte + vue redressee
# Touches (fenetre de la plateforme) : G = geler / degeler la calibration, Echap = quitter.
set -e
IP="${1:?usage: bash tests/test_tele.sh <IP du telephone> [options main.py]}"
shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pkill droidcam 2>/dev/null || true
VENV="${VENV:-$HOME/test_yuba/.venv}"
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
cd "$ROOT/plateforme"
exec python main.py --source external --camera "http://$IP:4747/video" \
     --fullscreen --display-x "${DISPLAY_X:-1920}" --overscan "${OVERSCAN:-0.017}" --vue-camera "$@"
