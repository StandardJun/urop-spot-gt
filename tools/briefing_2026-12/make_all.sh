#!/bin/bash
# regenerate every briefing figure/GIF from the finished runs
cd "$(dirname "$0")" && python3 b5_score.py && python3 b5_common.py && python3 fig3_loop_problem.py && python3 fig4_diagram.py && python3 fig5_results.py && python3 fig7_why.py && python3 fig8_ablation.py && python3 gif_arms.py ${1:-1}
python3 btc_stage.py > /dev/null   # needs data/results/btc_eval/<seq>_K10/dbg_<tag>.txt (btc_offline with BTC_DEBUG=1, paloc container)
python3 fig9_btc_stages.py
