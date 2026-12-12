#!/usr/bin/env bash
# Lance la NOUVELLE plateforme (branche Yuba) avec cette version de la calibration, sur la tele.
#   bash run.sh <IP du telephone>            ex. bash run.sh 192.168.100.6
#   options en plus pour main.py :         bash run.sh 192.168.100.6 --size 1920x1080
# - ferme le client DroidCam du PC (il garderait le flux du telephone)
# - active le venv ~/test_yuba/.venv
# - plateforme plein ecran sur la tele (2e ecran a droite, x = 1920)
#   + fenetre "Camera (controle)" sur le PC
# Touches : G = geler / degeler la calibration, Echap = quitter.
set -e
IP="${1:?usage: bash run.sh <IP du telephone> [options main.py]}"
shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pkill droidcam 2>/dev/null || true
source "$HOME/test_yuba/.venv/bin/activate"
cd "$HERE/plateforme"
echo "== Version : $(basename "$HERE")"
exec python main.py --source external --camera "http://$IP:4747/video" \
     --fullscreen --display-x "${DISPLAY_X:-1920}" --vue-camera "$@"
