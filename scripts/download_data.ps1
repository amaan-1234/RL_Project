# PowerShell script to download Kaggle datasets for EV Fleet RL project

Write-Host "Installing Kaggle API if needed..." -ForegroundColor Green
pip install kaggle --quiet

$env:Path = "$env:USERPROFILE\AppData\Roaming\Python\Python313\Scripts;$env:Path"

Write-Host "`nDownloading Dataset 1/3: Electric Vehicle Charging Patterns..." -ForegroundColor Yellow
kaggle datasets download -d valakhorasani/electric-vehicle-charging-patterns -p data/ev_patterns --unzip

Write-Host "`nDownloading Dataset 2/3: NREL Workplace Charging Data..." -ForegroundColor Yellow
kaggle datasets download -d alameensanusii/nrel-workplace-charging-data -p data/nrel_workplace --unzip

Write-Host "`nDownloading Dataset 3/3: Day-Ahead Electricity Price Forecasting..." -ForegroundColor Yellow
kaggle datasets download -d pythonafroz/day-ahead-electricity-price-forecasting -p data/market --unzip

Write-Host "`nData download complete!" -ForegroundColor Green
Get-ChildItem -Recurse data/ -Filter *.csv | Select-Object FullName, Length | Format-Table

