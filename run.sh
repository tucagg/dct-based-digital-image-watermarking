#!/bin/bash
set -e
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

if ! "$PYTHON_BIN" -c "import streamlit, numpy, scipy, PIL, plotly, pandas" 2>/dev/null; then
    if [ -x /opt/anaconda3/bin/python3 ] && /opt/anaconda3/bin/python3 -c "import streamlit, numpy, scipy, PIL, plotly, pandas" 2>/dev/null; then
        PYTHON_BIN=/opt/anaconda3/bin/python3
    else
        echo "Dependencies are missing. Run: python3 -m pip install -r requirements.txt" >&2
        exit 1
    fi
fi

exec "$PYTHON_BIN" -m streamlit run Home.py \
    --browser.gatherUsageStats=false \
    --server.fileWatcherType=poll \
    "$@"
