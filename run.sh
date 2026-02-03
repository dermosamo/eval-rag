#!/usr/bin/env bash
set -euo pipefail

trap 'echo; echo "❌ run.sh failed (line $LINENO). Check run.log"; read -p "Press Enter to exit..."' ERR

source .venv/bin/activate

python -m src.load_wixqa --split train --limit_kb 2000 --limit_qa 200
python -m src.index_qdrant
python -m src.ask "How do I connect a domain on Wix?"
python -m src.eval_ragas --limit 20

echo "✅ Done"
