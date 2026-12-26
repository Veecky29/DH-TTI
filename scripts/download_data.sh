#!/usr/bin/env bash
# Download the benchmark CSV files into ./data and the external datasets into ./data/external:
#   data/ETT-small/{ETTh1,ETTm2}.csv
#   data/{electricity,weather,traffic,exchange_rate}/*.csv
#   data/external/AirQualityUCI.csv
#   data/external/SKAB-master/data/...
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
BASE="https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main"
mkdir -p data/ETT-small data/electricity data/weather data/traffic data/exchange_rate data/external
for f in ETTh1 ETTm2; do
  [ -f "data/ETT-small/$f.csv" ] || curl -fL "$BASE/ETT-small/$f.csv" -o "data/ETT-small/$f.csv"
done
for d in electricity weather traffic exchange_rate; do
  [ -f "data/$d/$d.csv" ] || curl -fL "$BASE/$d/$d.csv" -o "data/$d/$d.csv"
done
if [ ! -f data/external/AirQualityUCI.csv ]; then
  curl -fL "https://archive.ics.uci.edu/static/public/360/air+quality.zip" -o data/external/aq.zip
  unzip -oq data/external/aq.zip -d data/external
  rm -f data/external/aq.zip
fi
if [ ! -d data/external/SKAB-master/data ]; then
  curl -fL "https://github.com/waico/SKAB/archive/refs/heads/master.zip" -o data/external/skab.zip
  unzip -oq data/external/skab.zip -d data/external
  rm -f data/external/skab.zip
fi
echo "Datasets are in ./data and ./data/external"
