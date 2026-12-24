# WindGuard

Wind turbine monitoring from SCADA data, and all code for the paper.
Author: Jeewananda Vijayanath Withanage, North China Electric Power University. ORCID: https://orcid.org/0009-0003-4303-1763

## Install

    pip install -r requirements.txt

Only numpy and pandas are needed for monitoring. scikit-learn, matplotlib and tensorflow are for the experiments.

## Data

Download `T1.csv` from Kaggle: "Wind Turbine Scada Dataset" by Berk Erisen. It is not included here.
Your own file needs these columns: date/time, active power (kW) and wind speed (m/s). Wind direction is optional. Rows are 10 minutes apart.

## Monitor a turbine

    python -m windguard.cli T1.csv --train-until 2018-07-01 --cal-until 2018-09-01 --out report

The `report` folder then holds `summary.json`, `states.csv` (every 10 minutes) and `daily_index.csv` (slow-loss alarm).
Use a healthy period for learning, and at least two months for setting the limits.

## Web app

Open `app/index.html` in a browser and choose your CSV. The file stays on your computer. The demo button and Claude's answers work only in the claude.ai version.

## Many turbines (fleet)

`app/index.html` now reads several turbines at once: one CSV per turbine, all with the same columns (date, power in kW, wind speed in m/s, outside temperature, part temperatures).
It compares each turbine with its neighbours, checks whether sensors were mixed up, and looks for heat, power loss and stops. `app/single.html` is the older page for one turbine.

The app also shows the energy lost in stops and low output and its price, the learned and the recent power curve, a data quality check, and a work list with person, due date and result. It saves a report to print and CSV tables (months, days, notices).

An alarm log is optional: one CSV with the columns turbine, start, end and text. Choose it together with the turbine files. A missing end time becomes the start of the next record.

## For a team: one server, everybody uses the web page

Needs Node.js 18 or newer and no other packages. Put the turbine files (and the alarm log) in one folder.

    node app/server.js app/data/fleet --learn 2013-01-01 --price 80 --currency EUR

Then open http://127.0.0.1:8080. The folder is read again every 15 minutes (`--every 5` for 5 minutes). When a file has changed, a new check runs. The work list, the last result and the history of notices are kept in `windguard-data` inside that folder, so back it up.

For other computers in the office, set a password first:

    WINDGUARD_PASSWORD=choose-a-long-one node app/server.js FOLDER --learn 2025-01-01 --host 0.0.0.0

There is one password for everybody. The connection is not encrypted, so use it only inside your own network, or put it behind an HTTPS proxy.

### Messages to a group chat

    --webhook https://the-address-from-your-chat-program --webhook-type wecom

Types: `slack`, `teams`, `wecom`, `dingtalk`, `feishu`, `json`. People get a message only when a notice is new, worse or cleared. If the message cannot be sent, it is tried again at the next check. The message sending was tested with a local test receiver, not with these real services. DingTalk and Feishu robots may need the safety word "WindGuard".

### Check once, without a server

    node app/watch.js app/data/fleet --learn 2013-01-01 --day 2014-06-02 --out report.html --price 80

Exit code 2 means something urgent, 0 nothing urgent, 1 an error. Add `--webhook` and `--state last.json` to send only changes.

## Real data from 2026: Hill of Towie wind farm, Scotland

21 Siemens 2.3 MW turbines, 10-minute data and alarms, January 2016 to April 2026, by RES, licence CC BY 4.0.
Download `2025.zip` and `2026.zip` from https://zenodo.org/records/25017004 (about 2.2 GB together), then:

    python -m windguard.hill_of_towie 2025.zip 2026.zip --out hot_2026
    node app/watch.js hot_2026 --learn 2026-01-01 --out report_2026.html

What was tested: the time and join rules on a small made-up file, and the power table on two real days of 2026 (17 March and 25 April, turbine T01) from the owner's code repository.
The full files were not tested. If a column has another name, the program stops and says which one is missing. Please check the first output by eye.
From 7 January 2026 some turbines were part of a yaw control trial, which can change their power slightly.

## Repeat paper 1 (one turbine)

    python experiments/e1_classifiers.py T1.csv results/e1            # about 35 minutes on 2 CPU cores
    python experiments/e3_attention.py T1.csv results/e1 results/e3
    python experiments/e2_injection.py T1.csv results/e2 results/e1
    python experiments/figures.py T1.csv results figures

The results from the paper are in `results/`. Neural network results can change slightly on another computer.

## Repeat paper 2 (fleet)

    git clone https://github.com/alecuba16/fuhrlander             # five turbines, 2012 to 2014
    git clone https://github.com/tbuhl/DK_Live_windmap            # Danish monthly production to September 2026
    python experiments/f00_convert.py fuhrlander/dataset tables   # raw files to tables; needs much memory
    python experiments/f0_prepare.py tables/Q10.pkl tables/H.pkl
    python experiments/f2_run.py tables results                   # all numbers except the 2026 part
    python experiments/figures2.py results/fig_data.pkl figures
    python experiments/f3_published.py tables results            # Section 3.3, overlap with published studies
    python experiments/g1_denmark_2026.py DK_Live_windmap/data results
    python experiments/figure5_2026.py results fig5.png

## Tests

    python -m pytest tests
    node tests/test_plus.js

## Limits

Lost energy is the learned power curve minus the real power. Planned work, grid orders and low prices are part of it. The alarm text is what the log said when a stop began, not a proven cause.

A notice shows where to look, not which part failed. It cannot separate a fault from planned work, a grid order or a stop for low prices.
The temperature part was tested on one wind farm with five turbines. It gave no valid temperature warning of the gearbox failure there.
The sensor check can take real heat for a sensor fault (1 to 2% of simulated cases), so always check on site. It misses two exchanged sensors.
Monthly data find large losses only. Do not use WindGuard for safety decisions.
The files in `app/data/fleet` are made from the Fuhrländer data (EPL 2.0) by hourly averaging; `alarms.csv` keeps the longest record of each text per hour and leaves out empty and "System OK" records. The Danish data are not included.

## Licence

The code is under the MIT licence (file `LICENSE`). The files in `app/data/fleet` are not: they are made from the Fuhrländer data and stay under the Eclipse Public License 2.0 (`app/data/fleet/LICENSE-farm-data.md`).
The code and the paper were made with the help of Claude (Anthropic).
