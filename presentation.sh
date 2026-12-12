#!/usr/bin/env bash
# VERSION PRESENTATION : projecteur (ou ecran du tableau), telephone avec DroidCam sur un support.
#
#   bash presentation.sh <IP du telephone>                 projecteur en mode "DUPLIQUER" (meme image que le PC)
#   bash presentation.sh <IP du telephone> --etendu 1920   projecteur en "ECRAN ETENDU" a droite d'un PC de 1920 px
#   options en plus pour main.py a la fin, ex. :  --size 1920x1080   --overscan 0.02
#
# Pas de fenetre camera (elle serait projetee sur le tableau et generait la calibration),
# overscan 0 (un projecteur ne coupe pas l'image). Theme clair conseille.
# Touches : G = geler / degeler la calibration, Echap = quitter.
set -e
IP="${1:?usage: bash presentation.sh <IP du telephone> [--etendu X] [options main.py]}"
shift
EXTRA=()
if [ "${1:-}" = "--etendu" ]; then
    EXTRA=(--display-x "${2:?--etendu attend la largeur du PC, ex. 1920}")
    shift 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pkill droidcam 2>/dev/null || true
VENV="${VENV:-$HOME/test_yuba/.venv}"
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
cd "$ROOT/plateforme"
exec python main.py --source external --camera "http://$IP:4747/video" \
     --fullscreen --overscan 0 "${EXTRA[@]}" "$@"
